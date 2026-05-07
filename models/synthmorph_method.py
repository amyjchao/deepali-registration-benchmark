"""SynthMorph registration method (inference from checkpoint).

SynthMorph uses the same U-Net architecture as VoxelMorph but is trained
exclusively on synthetic label maps — no real images are required during
training.  At inference time it operates on real images like any other
learning-based method.

The distinctive training procedure is implemented in ``scripts/train.py``
when ``training.mode: synthmorph``.

Reference
---------
Hoffmann et al., "SynthMorph: Learning Contrast-Invariant Registration
Without Acquired Images", IEEE TMI, 2022.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

import numpy as np
import SimpleITK as sitk
import torch

from models.base import RegistrationMethod, RegistrationResult
from models.voxelmorph_method import (
    _VoxelMorphUNet,
    _sitk_to_tensor,
    _tensor_to_sitk,
)

logger = logging.getLogger(__name__)


class SynthMorphMethod(RegistrationMethod):
    """SynthMorph inference (requires a checkpoint trained with synthetic labels).

    The architecture is identical to VoxelMorph; only the training paradigm
    differs (synthetic label-map generation during training).

    Configuration keys
    ------------------
    model.enc_nf : list[int]
    model.dec_nf : list[int]
    model.int_steps : int
    training.checkpoint : str    Path to pretrained weights.
    training.mode : str          Should be ``synthmorph`` (used by train.py).
    training.num_labels : int    Number of synthetic label classes (used by train.py).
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
                "SynthMorphMethod requires a trained checkpoint. "
                "Set 'training.checkpoint' in configs/synthmorph.yaml."
            )
        ckpt_path = Path(checkpoint)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("SynthMorph inference on device: %s", device)

        net = _VoxelMorphUNet(enc_nf, dec_nf, int_steps).to(device)
        state = torch.load(ckpt_path, map_location=device)
        net.load_state_dict(state)
        net.eval()

        fixed_t  = _sitk_to_tensor(fixed).to(device)
        moving_t = _sitk_to_tensor(moving).to(device)

        with torch.no_grad():
            flow, warped_t = net(fixed_t, moving_t)

        warped_sitk = _tensor_to_sitk(warped_t, fixed)

        disp_np   = flow.squeeze(0).permute(1, 2, 3, 0).cpu().numpy()
        disp_sitk = sitk.GetImageFromArray(disp_np, isVector=True)
        disp_sitk.CopyInformation(fixed)

        return RegistrationResult(
            warped_image=warped_sitk,
            displacement_field=disp_sitk,
            metrics={},
        )
