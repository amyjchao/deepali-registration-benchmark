"""CycleMorph registration method (inference from checkpoint).

Two symmetric registration networks (A→B and B→A) trained with a
cycle-consistency constraint.  At inference time only the forward network
(moving → fixed) is used.

Reference
---------
Kim et al., "CycleMorph: Cycle Consistent Unsupervised Deformable Image
Registration", Medical Image Analysis, 2021.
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
from models.voxelmorph_method import _ConvBlock, _sitk_to_tensor, _tensor_to_sitk

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Network (reuses VoxelMorph U-Net architecture)
# ---------------------------------------------------------------------------

class _CycleMorphUNet(nn.Module):
    """U-Net identical in structure to VoxelMorph; used for both directions."""

    def __init__(
        self,
        enc_nf: list[int],
        dec_nf: list[int],
        int_steps: int = 7,
    ) -> None:
        super().__init__()
        self.int_steps = int_steps
        n_enc = len(enc_nf)

        self.encoders = nn.ModuleList()
        in_ch = 2
        for nf in enc_nf:
            self.encoders.append(_ConvBlock(in_ch, nf, stride=2))
            in_ch = nf

        skip_channels = list(reversed(enc_nf[:-1]))
        self.decoders = nn.ModuleList()
        for i, nf in enumerate(dec_nf):
            if i < n_enc:
                skip_ch = skip_channels[i] if i < len(skip_channels) else 0
            else:
                skip_ch = 0
            self.decoders.append(_ConvBlock(in_ch + skip_ch, nf))
            in_ch = nf

        self.flow_head = nn.Conv3d(in_ch, 3, kernel_size=3, padding=1)
        nn.init.normal_(self.flow_head.weight, std=1e-5)
        nn.init.zeros_(self.flow_head.bias)

    def forward(
        self, src: torch.Tensor, tgt: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(flow, warped_src)``."""
        x = torch.cat([src, tgt], dim=1)

        enc_outs: list[torch.Tensor] = []
        for enc in self.encoders:
            x = enc(x)
            enc_outs.append(x)

        skip_conns = list(reversed(enc_outs[:-1]))
        n_enc = len(self.encoders)

        for i, dec in enumerate(self.decoders):
            if i < n_enc:
                x = F.interpolate(x, scale_factor=2, mode="trilinear", align_corners=True)
                if i < len(skip_conns):
                    x = torch.cat([x, skip_conns[i]], dim=1)
            x = dec(x)

        velocity = self.flow_head(x)
        flow = integrate_svf(velocity, self.int_steps) if self.int_steps > 0 else velocity
        warped = warp(src, flow)
        return flow, warped


# ---------------------------------------------------------------------------
# Paired model (both directions) — used during training
# ---------------------------------------------------------------------------

class CycleMorphNet(nn.Module):
    """Paired forward + backward networks for training."""

    def __init__(self, enc_nf: list[int], dec_nf: list[int], int_steps: int = 7) -> None:
        super().__init__()
        self.net_ab = _CycleMorphUNet(enc_nf, dec_nf, int_steps)
        self.net_ba = _CycleMorphUNet(enc_nf, dec_nf, int_steps)

    def forward(
        self,
        moving: torch.Tensor,
        fixed: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Return dict with forward/backward flows and warps for loss computation."""
        phi_ab, warped_ab = self.net_ab(moving, fixed)   # moving → fixed
        phi_ba, warped_ba = self.net_ba(fixed, moving)   # fixed  → moving

        # Cycle reconstructions
        _, cycle_a = self.net_ba(warped_ab, moving)      # warp(moving→fixed) back to moving
        _, cycle_b = self.net_ab(warped_ba, fixed)       # warp(fixed→moving) back to fixed

        return {
            "phi_ab": phi_ab,
            "phi_ba": phi_ba,
            "warped_ab": warped_ab,
            "warped_ba": warped_ba,
            "cycle_a": cycle_a,
            "cycle_b": cycle_b,
        }


# ---------------------------------------------------------------------------
# RegistrationMethod wrapper (inference only — uses net_ab checkpoint)
# ---------------------------------------------------------------------------

class CycleMorphMethod(RegistrationMethod):
    """CycleMorph inference (requires a trained checkpoint).

    At inference time only the forward network (moving → fixed) is used.
    The checkpoint should be the full ``CycleMorphNet`` state dict saved
    during training.

    Configuration keys
    ------------------
    model.enc_nf : list[int]
    model.dec_nf : list[int]
    model.int_steps : int
    training.checkpoint : str    Path to ``CycleMorphNet.state_dict()``.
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
        int_steps: int    = model_cfg.get("int_steps", 7)
        checkpoint: str   = train_cfg.get("checkpoint", "")

        if not checkpoint:
            raise ValueError(
                "CycleMorphMethod requires a trained checkpoint. "
                "Set 'training.checkpoint' in configs/cyclemorph.yaml."
            )
        ckpt_path = Path(checkpoint)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("CycleMorph inference on device: %s", device)

        model = CycleMorphNet(enc_nf, dec_nf, int_steps).to(device)
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state)
        model.eval()

        fixed_t  = _sitk_to_tensor(fixed).to(device)
        moving_t = _sitk_to_tensor(moving).to(device)

        with torch.no_grad():
            flow, warped_t = model.net_ab(moving_t, fixed_t)

        warped_sitk = _tensor_to_sitk(warped_t, fixed)

        disp_np   = flow.squeeze(0).permute(1, 2, 3, 0).cpu().numpy()
        disp_sitk = sitk.GetImageFromArray(disp_np, isVector=True)
        disp_sitk.CopyInformation(fixed)

        return RegistrationResult(
            warped_image=warped_sitk,
            displacement_field=disp_sitk,
            metrics={},
        )
