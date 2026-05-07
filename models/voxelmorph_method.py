"""VoxelMorph registration method (PyTorch, inference from checkpoint).

Architecture follows the original VoxelMorph paper:
  Balakrishnan et al., "VoxelMorph: A Learning Framework for Deformable
  Medical Image Registration", IEEE TMI 2019.

Usage
-----
1. Train the model on a dataset (see notebooks or a dedicated training script).
2. Save the checkpoint: ``torch.save(model.state_dict(), "voxelmorph.pth")``
3. Set ``training.checkpoint`` in ``configs/voxelmorph.yaml``.
4. Use ``scripts/register.py --method voxelmorph``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.base import RegistrationMethod, RegistrationResult
from models._spatial import warp, integrate_svf

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helper layers
# ---------------------------------------------------------------------------

class _ConvBlock(nn.Module):
    """Conv3d + LeakyReLU."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1)
        self.act = nn.LeakyReLU(0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x))


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------

class _VoxelMorphUNet(nn.Module):
    """3-D U-Net that predicts a dense velocity/displacement field.

    Parameters
    ----------
    enc_nf:
        Number of feature maps per encoder stage (stride-2 downsampling).
    dec_nf:
        Number of feature maps per decoder stage.  The first ``len(enc_nf)``
        stages each perform a 2× upsample; the remaining stages are
        full-resolution convolutions.
    int_steps:
        Scaling-and-squaring integration steps (> 0 → diffeomorphic).
    """

    def __init__(
        self,
        enc_nf: list[int],
        dec_nf: list[int],
        int_steps: int = 7,
    ) -> None:
        super().__init__()
        self.int_steps = int_steps
        n_enc = len(enc_nf)

        # --- Encoder ---
        self.encoders = nn.ModuleList()
        in_ch = 2  # fixed + moving concatenated
        for nf in enc_nf:
            self.encoders.append(_ConvBlock(in_ch, nf, stride=2))
            in_ch = nf

        # --- Decoder ---
        # Skip channels come from encoder outputs (deepest→shallowest, skip bottleneck)
        skip_channels = list(reversed(enc_nf[:-1]))  # e.g. [32, 32, 16]

        self.decoders = nn.ModuleList()
        for i, nf in enumerate(dec_nf):
            if i < n_enc:
                skip_ch = skip_channels[i] if i < len(skip_channels) else 0
            else:
                skip_ch = 0
            self.decoders.append(_ConvBlock(in_ch + skip_ch, nf))
            in_ch = nf

        # --- Flow head ---
        self.flow_head = nn.Conv3d(in_ch, 3, kernel_size=3, padding=1)
        nn.init.normal_(self.flow_head.weight, std=1e-5)
        nn.init.zeros_(self.flow_head.bias)

    def forward(
        self, fixed: torch.Tensor, moving: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(flow, warped_moving)``."""
        x = torch.cat([fixed, moving], dim=1)

        # Encode
        enc_outs: list[torch.Tensor] = []
        for enc in self.encoders:
            x = enc(x)
            enc_outs.append(x)

        # Skip connections: encoder outputs except bottleneck, deepest→shallowest
        skip_conns = list(reversed(enc_outs[:-1]))
        n_enc = len(self.encoders)

        # Decode
        for i, dec in enumerate(self.decoders):
            if i < n_enc:
                x = F.interpolate(x, scale_factor=2, mode="trilinear", align_corners=True)
                if i < len(skip_conns):
                    x = torch.cat([x, skip_conns[i]], dim=1)
            x = dec(x)

        velocity = self.flow_head(x)  # (N, 3, D, H, W) in voxel units

        if self.int_steps > 0:
            flow = integrate_svf(velocity, self.int_steps)
        else:
            flow = velocity

        warped = warp(moving, flow)
        return flow, warped


# ---------------------------------------------------------------------------
# RegistrationMethod wrapper
# ---------------------------------------------------------------------------

def _sitk_to_tensor(image: sitk.Image) -> torch.Tensor:
    arr = sitk.GetArrayFromImage(image).astype(np.float32)
    return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)


def _tensor_to_sitk(tensor: torch.Tensor, reference: sitk.Image) -> sitk.Image:
    arr = tensor.squeeze().detach().cpu().numpy()
    out = sitk.GetImageFromArray(arr)
    out.CopyInformation(reference)
    return out


class VoxelMorphMethod(RegistrationMethod):
    """Learning-based registration using VoxelMorph (inference from checkpoint).

    A trained checkpoint must be available before calling :meth:`register`.
    Set ``training.checkpoint`` in ``configs/voxelmorph.yaml`` to the path of
    the saved ``model.state_dict()``.

    Configuration keys
    ------------------
    model.enc_nf : list[int]       Encoder feature counts.
    model.dec_nf : list[int]       Decoder feature counts.
    model.int_steps : int          Scaling-and-squaring steps (0 = non-diffeomorphic).
    training.checkpoint : str      Path to pretrained weights (required for register).
    """

    def register(
        self,
        fixed: sitk.Image,
        moving: sitk.Image,
    ) -> RegistrationResult:
        model_cfg = self.config.get("model", {})
        train_cfg = self.config.get("training", {})

        enc_nf: list[int] = model_cfg.get("enc_nf", [16, 32, 32, 32])
        dec_nf: list[int] = model_cfg.get("dec_nf", [32, 32, 32, 32, 32, 16, 16])
        int_steps: int = model_cfg.get("int_steps", 7)
        checkpoint: str = train_cfg.get("checkpoint", "")

        if not checkpoint:
            raise ValueError(
                "VoxelMorphMethod requires a trained checkpoint. "
                "Set 'training.checkpoint' in configs/voxelmorph.yaml to the path "
                "of a saved model.state_dict() file, then run this method again."
            )

        ckpt_path = Path(checkpoint)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("VoxelMorph inference on device: %s", device)

        net = _VoxelMorphUNet(enc_nf, dec_nf, int_steps).to(device)
        state = torch.load(ckpt_path, map_location=device)
        net.load_state_dict(state)
        net.eval()

        fixed_t = _sitk_to_tensor(fixed).to(device)
        moving_t = _sitk_to_tensor(moving).to(device)

        with torch.no_grad():
            flow, warped_t = net(fixed_t, moving_t)

        warped_sitk = _tensor_to_sitk(warped_t, fixed)

        disp_np = flow.squeeze(0).permute(1, 2, 3, 0).cpu().numpy()
        disp_sitk = sitk.GetImageFromArray(disp_np, isVector=True)
        disp_sitk.CopyInformation(fixed)

        return RegistrationResult(
            warped_image=warped_sitk,
            displacement_field=disp_sitk,
            metrics={},
        )
