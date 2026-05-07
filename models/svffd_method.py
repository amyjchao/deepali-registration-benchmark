"""Stationary Velocity Free-Form Deformation (SV-FFD) registration.

Parameterises the velocity field on a coarse cubic B-spline control point grid,
interpolates to full resolution, then integrates via scaling-and-squaring to obtain
a diffeomorphic displacement.  Compare to SVFMethod (dense velocity field):

- Dense SVF  : optimises D×H×W×3 voxel parameters.
- SV-FFD     : optimises (D/stride)×(H/stride)×(W/stride)×3 control points.
               B-spline basis provides implicit spatial smoothness.

Configuration keys (``configs/svffd.yaml``)
-------------------------------------------
model.stride           : list[int]  Control-point stride (voxels) per pyramid level.
svf.num_steps          : int        Scaling-and-squaring steps (default 7).
optimizer.name         : str        ``adam`` or ``lbfgs``.
optimizer.lr           : float
optimizer.max_iter     : int
loss.image.weight      : float
loss.image.window_size : int
loss.regularization.weight : float  Bending-energy weight.
pyramid.num_levels     : int
pyramid.sigma          : list[float]
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

import numpy as np
import SimpleITK as sitk
import torch

from models.base import RegistrationMethod, RegistrationResult

logger = logging.getLogger(__name__)


def _sitk_to_tensor(image: sitk.Image) -> torch.Tensor:
    arr = sitk.GetArrayFromImage(image).astype(np.float32)
    return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)


def _tensor_to_sitk(tensor: torch.Tensor, reference: sitk.Image) -> sitk.Image:
    arr = tensor.squeeze().detach().cpu().numpy()
    out = sitk.GetImageFromArray(arr)
    out.CopyInformation(reference)
    return out


def _gaussian_smooth(tensor: torch.Tensor, sigma: float, kernel_size: int) -> torch.Tensor:
    import torch.nn.functional as F

    x = torch.arange(kernel_size, dtype=torch.float32, device=tensor.device)
    x = x - kernel_size // 2
    kernel_1d = torch.exp(-0.5 * (x / sigma) ** 2)
    kernel_1d = kernel_1d / kernel_1d.sum()

    out = tensor
    for d in range(3):
        shape = [1, 1, 1, 1, 1]
        shape[d + 2] = kernel_size
        k = kernel_1d.view(shape)
        pad = [0] * 6
        pad[2 * (2 - d)] = kernel_size // 2
        pad[2 * (2 - d) + 1] = kernel_size // 2
        out = F.pad(out, pad, mode="reflect")
        out = F.conv3d(out, k)
    return out


class SVFFDMethod(RegistrationMethod):
    """Classical iterative SV-FFD registration (no training required).

    Uses deepali's StationaryVelocityFreeFormDeformation: a cubic B-spline
    control-point grid parameterises the velocity field, which is integrated
    via scaling-and-squaring to produce a diffeomorphic displacement.
    """

    def register(
        self,
        fixed: sitk.Image,
        moving: sitk.Image,
    ) -> RegistrationResult:
        try:
            from deepali.core import Grid
            from deepali.spatial import StationaryVelocityFreeFormDeformation, ImageTransformer
            from deepali.losses.image import LCC
            from deepali.losses.flow import BendingEnergy
        except ImportError as exc:
            raise ImportError(
                "Deepali is required for SVFFDMethod. "
                "Install with: pip install hf-deepali"
            ) from exc

        model_cfg = self.config.get("model", {})
        opt_cfg = self.config.get("optimizer", {})
        loss_cfg = self.config.get("loss", {})
        svf_cfg = self.config.get("svf", {})
        pyr_cfg = self.config.get("pyramid", {})

        strides: List[int] = model_cfg.get("stride", [8, 4, 2])
        num_steps: int = svf_cfg.get("num_steps", 7)
        num_levels: int = pyr_cfg.get("num_levels", len(strides))
        sigmas: List[float] = pyr_cfg.get("sigma", [4.0, 2.0, 1.0])

        lr: float = opt_cfg.get("lr", 0.01)
        max_iter: int = opt_cfg.get("max_iter", 500)
        opt_name: str = opt_cfg.get("name", "adam").lower()

        img_weight: float = loss_cfg.get("image", {}).get("weight", 1.0)
        reg_weight: float = loss_cfg.get("regularization", {}).get("weight", 0.001)
        window_size: int = loss_cfg.get("image", {}).get("window_size", 9)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("SV-FFD registration on device: %s", device)

        fixed_t = _sitk_to_tensor(fixed).to(device)
        moving_t = _sitk_to_tensor(moving).to(device)

        lcc_loss = LCC(kernel_size=window_size)
        be_loss = BendingEnergy()

        spacing = list(fixed.GetSpacing())   # (x, y, z) in mm
        origin = list(fixed.GetOrigin())
        _, _, D, H, W = fixed_t.shape

        final_metrics: Dict[str, float] = {}

        for level in range(num_levels):
            stride = strides[min(level, len(strides) - 1)]
            sigma = sigmas[min(level, len(sigmas) - 1)]

            if sigma > 0:
                ks = int(6 * sigma + 1) | 1
                fixed_sm = _gaussian_smooth(fixed_t, sigma, ks)
                moving_sm = _gaussian_smooth(moving_t, sigma, ks)
            else:
                fixed_sm = fixed_t
                moving_sm = moving_t

            logger.info(
                "SV-FFD pyramid level %d/%d (sigma=%.1f, stride=%d vox)",
                level + 1, num_levels, sigma, stride,
            )

            grid = Grid(
                size=(D, H, W),
                origin=origin,
                spacing=spacing,
                align_corners=True,
            )
            transform = StationaryVelocityFreeFormDeformation(
                grid, stride=stride, steps=num_steps
            ).to(device)
            transformer = ImageTransformer(transform)

            if opt_name == "lbfgs":
                optimizer = torch.optim.LBFGS(
                    transform.parameters(), lr=lr, max_iter=max_iter,
                    line_search_fn="strong_wolfe",
                )
            else:
                optimizer = torch.optim.Adam(transform.parameters(), lr=lr)

            def closure() -> torch.Tensor:
                optimizer.zero_grad()
                warped = transformer(moving_sm)
                loss_sim = lcc_loss(warped, fixed_sm)
                loss_reg = be_loss(transform.tensor())
                loss = img_weight * loss_sim + reg_weight * loss_reg
                loss.backward()
                return loss

            if opt_name == "lbfgs":
                optimizer.step(closure)
            else:
                for _ in range(max_iter):
                    optimizer.step(closure)

            with torch.no_grad():
                warped_eval = transformer(moving_t)
                loss_val = float(img_weight * lcc_loss(warped_eval, fixed_t))
            final_metrics[f"level_{level + 1}_loss"] = loss_val
            logger.info("Level %d final loss: %.6f", level + 1, loss_val)

        with torch.no_grad():
            warped_out = transformer(moving_t)
            phi_out = transform.disp()  # (1, 3, D, H, W) dense displacement

        warped_sitk = _tensor_to_sitk(warped_out, fixed)

        disp_np = phi_out.squeeze(0).permute(1, 2, 3, 0).cpu().numpy()
        disp_sitk = sitk.GetImageFromArray(disp_np, isVector=True)
        disp_sitk.CopyInformation(fixed)

        return RegistrationResult(
            warped_image=warped_sitk,
            displacement_field=disp_sitk,
            metrics=final_metrics,
        )
