"""VoxelMorph++ registration method.

Extends VoxelMorph with test-time instance optimisation: after the network
predicts an initial velocity field, a short Adam optimisation loop refines
the prediction for the specific test pair.

Reference
---------
Boehm et al., "Heatmap-based 2D Landmark Detection with a Varying Number of
Landmarks", MICCAI 2022 (VoxelMorph++ follows the same instance-opt paradigm
described in Hoopes et al., 2021).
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
from models.voxelmorph_method import _VoxelMorphUNet, _sitk_to_tensor, _tensor_to_sitk

logger = logging.getLogger(__name__)


def _lcc_loss(x: torch.Tensor, y: torch.Tensor, win: int = 9) -> torch.Tensor:
    """Local cross-correlation loss (mean over voxels)."""
    c = win ** 3
    filt = torch.ones(1, 1, win, win, win, device=x.device) / c
    pad = win // 2

    x2 = x * x
    y2 = y * y
    xy = x * y

    sum_x  = F.conv3d(x,  filt, padding=pad)
    sum_y  = F.conv3d(y,  filt, padding=pad)
    sum_x2 = F.conv3d(x2, filt, padding=pad)
    sum_y2 = F.conv3d(y2, filt, padding=pad)
    sum_xy = F.conv3d(xy, filt, padding=pad)

    cross  = sum_xy - sum_x * sum_y
    var_x  = sum_x2 - sum_x * sum_x
    var_y  = sum_y2 - sum_y * sum_y

    ncc = cross * cross / (var_x * var_y + 1e-5)
    return -ncc.mean()


def _grad_loss(flow: torch.Tensor) -> torch.Tensor:
    """L2 gradient penalty on the displacement / velocity field."""
    dx = flow[..., 1:] - flow[..., :-1]
    dy = flow[:, :, 1:] - flow[:, :, :-1]
    dz = flow[:, :, :, 1:] - flow[:, :, :, :-1]
    return (dx**2).mean() + (dy**2).mean() + (dz**2).mean()


class VoxelMorphPPMethod(RegistrationMethod):
    """VoxelMorph with test-time instance optimisation.

    The pre-trained network provides a warm-start prediction; a short Adam
    loop then refines the velocity field for the specific image pair.

    Configuration keys
    ------------------
    model.enc_nf : list[int]
    model.dec_nf : list[int]
    model.int_steps : int
    training.checkpoint : str          Path to pretrained VoxelMorph weights.
    instance_opt.steps : int           Refinement steps (default 100).
    instance_opt.lr : float            Adam lr for refinement (default 1e-3).
    instance_opt.reg_weight : float    Gradient penalty weight (default 0.01).
    instance_opt.lcc_window : int      LCC window size (default 9).
    """

    def register(
        self,
        fixed: sitk.Image,
        moving: sitk.Image,
    ) -> RegistrationResult:
        model_cfg = self.config.get("model", {})
        train_cfg = self.config.get("training", {})
        opt_cfg   = self.config.get("instance_opt", {})

        enc_nf: list[int] = model_cfg.get("enc_nf", [16, 32, 32, 32])
        dec_nf: list[int] = model_cfg.get("dec_nf", [32, 32, 32, 32, 32, 16, 16])
        int_steps: int    = model_cfg.get("int_steps", 7)
        checkpoint: str   = train_cfg.get("checkpoint", "")

        opt_steps: int   = opt_cfg.get("steps", 100)
        opt_lr: float    = opt_cfg.get("lr", 1e-3)
        reg_w: float     = opt_cfg.get("reg_weight", 0.01)
        lcc_win: int     = opt_cfg.get("lcc_window", 9)

        if not checkpoint:
            raise ValueError(
                "VoxelMorphPPMethod requires a trained checkpoint. "
                "Set 'training.checkpoint' in configs/voxelmorph_pp.yaml."
            )
        ckpt_path = Path(checkpoint)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("VoxelMorph++ inference on device: %s", device)

        net = _VoxelMorphUNet(enc_nf, dec_nf, int_steps).to(device)
        state = torch.load(ckpt_path, map_location=device)
        net.load_state_dict(state)
        net.eval()

        fixed_t  = _sitk_to_tensor(fixed).to(device)
        moving_t = _sitk_to_tensor(moving).to(device)

        # --- Warm-start prediction (no grad) ---
        with torch.no_grad():
            velocity_init, _ = net(fixed_t, moving_t)

        # --- Instance optimisation: refine velocity residual ---
        # We optimise a residual δv on top of the network prediction.
        delta_v = nn.Parameter(torch.zeros_like(velocity_init))
        optimiser = torch.optim.Adam([delta_v], lr=opt_lr)

        for step in range(opt_steps):
            optimiser.zero_grad()
            v = velocity_init.detach() + delta_v
            flow = integrate_svf(v, int_steps) if int_steps > 0 else v
            warped_t = warp(moving_t, flow)
            loss = _lcc_loss(fixed_t, warped_t, lcc_win) + reg_w * _grad_loss(v)
            loss.backward()
            optimiser.step()
            if step % 20 == 0:
                logger.debug("Instance opt step %d  loss=%.4f", step, loss.item())

        with torch.no_grad():
            v_final = velocity_init.detach() + delta_v
            flow    = integrate_svf(v_final, int_steps) if int_steps > 0 else v_final
            warped_t = warp(moving_t, flow)

        warped_sitk = _tensor_to_sitk(warped_t, fixed)

        disp_np   = flow.squeeze(0).permute(1, 2, 3, 0).cpu().numpy()
        disp_sitk = sitk.GetImageFromArray(disp_np, isVector=True)
        disp_sitk.CopyInformation(fixed)

        return RegistrationResult(
            warped_image=warped_sitk,
            displacement_field=disp_sitk,
            metrics={"final_loss": loss.item()},
        )
