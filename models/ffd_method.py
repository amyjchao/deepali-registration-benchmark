"""Free-form deformation (FFD) registration via the Deepali framework."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import SimpleITK as sitk
import torch

from models.base import RegistrationMethod, RegistrationResult

logger = logging.getLogger(__name__)


def _sitk_to_tensor(image: sitk.Image) -> torch.Tensor:
    """Convert a scalar SimpleITK image to a float32 torch Tensor (1,1,D,H,W)."""
    arr = sitk.GetArrayFromImage(image).astype(np.float32)  # (D, H, W)
    return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)  # (1,1,D,H,W)


def _tensor_to_sitk(tensor: torch.Tensor, reference: sitk.Image) -> sitk.Image:
    """Convert a (1,1,D,H,W) tensor back to a SimpleITK image."""
    arr = tensor.squeeze().detach().cpu().numpy()
    out = sitk.GetImageFromArray(arr)
    out.CopyInformation(reference)
    return out


class FFDMethod(RegistrationMethod):
    """B-spline free-form deformation registration using Deepali.

    Configuration keys (from ``configs/ffd.yaml``):
        model.control_point_spacing : list[int]
            Spacing per pyramid level in mm.
        optimizer.name : str
            Optimiser name (``lbfgs`` or ``adam``).
        optimizer.max_iter : int
        optimizer.lr : float
        loss.image.name : str  (``lcc``)
        loss.image.weight : float
        loss.image.window_size : int  (kernel size for LCC)
        loss.regularization.name : str  (``bending_energy``)
        loss.regularization.weight : float
        pyramid.num_levels : int
        pyramid.sigma : list[float]
    """

    def register(
        self,
        fixed: sitk.Image,
        moving: sitk.Image,
    ) -> RegistrationResult:
        """Run FFD registration of *moving* onto *fixed*.

        The method iterates over coarse-to-fine pyramid levels.  At each
        level a new B-spline transform is created with a finer control grid
        and the optimizer is re-initialized.

        Returns a :class:`~models.base.RegistrationResult` with the warped
        image and the final displacement field.
        """
        try:
            from deepali.core import Grid
            from deepali.spatial import FreeFormDeformation, ImageTransformer
            from deepali.losses.image import LCC
            from deepali.losses.flow import BendingEnergy
        except ImportError as exc:
            raise ImportError(
                "Deepali is required for FFDMethod. "
                "Install it with: pip install hf-deepali"
            ) from exc

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("FFD registration on device: %s", device)

        fixed_tensor = _sitk_to_tensor(fixed).to(device)
        moving_tensor = _sitk_to_tensor(moving).to(device)

        model_cfg = self.config.get("model", {})
        opt_cfg = self.config.get("optimizer", {})
        loss_cfg = self.config.get("loss", {})
        pyr_cfg = self.config.get("pyramid", {})

        cp_spacings: List[int] = model_cfg.get("control_point_spacing", [20, 10, 5])
        num_levels: int = pyr_cfg.get("num_levels", len(cp_spacings))
        sigmas: List[float] = pyr_cfg.get("sigma", [4.0, 2.0, 1.0])

        img_weight: float = loss_cfg.get("image", {}).get("weight", 1.0)
        reg_weight: float = loss_cfg.get("regularization", {}).get("weight", 0.001)
        window_size: int = loss_cfg.get("image", {}).get("window_size", 9)

        # Fix #2: LCC (local cross-correlation) with kernel_size; NCC has no kernel
        lcc_loss = LCC(kernel_size=window_size)
        be_loss = BendingEnergy()

        # Fix #7: Grid uses size= (not shape=), origin, spacing, align_corners=True
        spacing = np.array(fixed.GetSpacing())  # (x, y, z) mm
        origin = fixed.GetOrigin()              # (x, y, z) mm

        final_metrics: Dict[str, float] = {}
        # Accumulated dense displacement from all pyramid levels (D,H,W,3), voxel units
        accum_disp: Optional[torch.Tensor] = None  # (1,3,D,H,W)

        for level in range(num_levels):
            cp_spacing_mm = cp_spacings[min(level, len(cp_spacings) - 1)]

            cp_spacing_mm_per_dim = (
                [cp_spacing_mm] * 3
                if isinstance(cp_spacing_mm, (int, float))
                else cp_spacing_mm
            )
            stride = [max(1, round(cp / sp)) for cp, sp in zip(cp_spacing_mm_per_dim, spacing)]

            logger.info(
                "Pyramid level %d/%d – control point spacing: %s mm, stride: %s vox",
                level + 1,
                num_levels,
                cp_spacing_mm_per_dim,
                stride,
            )

            grid = Grid(
                size=fixed_tensor.shape[2:],   # (D, H, W)
                origin=origin,
                spacing=spacing.tolist(),
                align_corners=True,
            )
            transform = FreeFormDeformation(grid, stride=stride).to(device)

            # Gaussian smoothing for current pyramid level
            sigma = sigmas[min(level, len(sigmas) - 1)]
            if sigma > 0:
                kernel_size = int(6 * sigma + 1) | 1  # ensure odd
                fixed_sm = _gaussian_smooth(fixed_tensor, sigma, kernel_size)
                moving_sm = _gaussian_smooth(moving_tensor, sigma, kernel_size)
            else:
                fixed_sm = fixed_tensor
                moving_sm = moving_tensor

            # Apply accumulated displacement from coarser levels before optimizing residual.
            # Detach so the level-N closure doesn't backprop into previous levels' graphs.
            if accum_disp is not None:
                moving_sm = _apply_disp(moving_sm, accum_disp.detach()).detach()

            lr: float = opt_cfg.get("lr", 1.0)
            max_iter: int = opt_cfg.get("max_iter", 100)

            if opt_cfg.get("name", "lbfgs").lower() == "lbfgs":
                optimizer = torch.optim.LBFGS(
                    transform.parameters(), lr=lr, max_iter=max_iter,
                    line_search_fn="strong_wolfe",
                )
            else:
                optimizer = torch.optim.Adam(transform.parameters(), lr=lr)

            transformer = ImageTransformer(transform)

            def closure() -> torch.Tensor:
                optimizer.zero_grad()
                warped = transformer(moving_sm)
                loss_sim = lcc_loss(warped, fixed_sm)
                loss_reg = be_loss(transform.tensor())
                loss = img_weight * loss_sim + reg_weight * loss_reg
                loss.backward()
                return loss

            if opt_cfg.get("name", "lbfgs").lower() == "lbfgs":
                optimizer.step(closure)
            else:
                for _ in range(max_iter):
                    optimizer.step(closure)

            # Accumulate: compose current level's displacement with previous levels
            with torch.no_grad():
                level_disp = transform.disp()  # (1,3,D,H,W)
                if accum_disp is None:
                    accum_disp = level_disp
                else:
                    accum_disp = accum_disp + _apply_disp(level_disp, accum_disp)

            with torch.no_grad():
                warped_acc = _apply_disp(moving_tensor, accum_disp)
                loss_val = float(img_weight * lcc_loss(warped_acc, fixed_tensor))
            final_metrics[f"level_{level+1}_loss"] = loss_val
            logger.info("Level %d final loss: %.6f", level + 1, loss_val)

        # Build output from accumulated displacement
        with torch.no_grad():
            warped_tensor = _apply_disp(moving_tensor, accum_disp)

        warped_sitk = _tensor_to_sitk(warped_tensor, fixed)

        disp_np = accum_disp.squeeze(0).permute(1, 2, 3, 0).detach().cpu().numpy()  # (D,H,W,3)
        disp_sitk = sitk.GetImageFromArray(disp_np, isVector=True)
        disp_sitk.CopyInformation(fixed)

        return RegistrationResult(
            warped_image=warped_sitk,
            displacement_field=disp_sitk,
            metrics=final_metrics,
        )


def _apply_disp(image: torch.Tensor, disp: torch.Tensor) -> torch.Tensor:
    """Warp *image* (1,1,D,H,W) by *disp* (1,3,D,H,W) using bilinear interpolation.

    *disp* contains voxel-space displacements (dx, dy, dz) in (x,y,z)/(W,H,D) order.
    Converts to torch grid_sample's normalized [-1,1] sampling grid.
    """
    import torch.nn.functional as F

    _D, _H, _W = image.shape[2:]
    # Build identity grid in normalized coords: shape (1, D, H, W, 3), order (x,y,z)
    dz, dy, dx = torch.meshgrid(
        torch.linspace(-1, 1, _D, device=image.device),
        torch.linspace(-1, 1, _H, device=image.device),
        torch.linspace(-1, 1, _W, device=image.device),
        indexing="ij",
    )
    identity = torch.stack([dx, dy, dz], dim=-1).unsqueeze(0)  # (1,D,H,W,3)

    # Convert voxel displacement to normalized [-1,1] displacement
    scale = torch.tensor(
        [2.0 / (_W - 1), 2.0 / (_H - 1), 2.0 / (_D - 1)],
        device=image.device, dtype=image.dtype
    )
    # disp: (1,3,D,H,W) → (1,D,H,W,3)
    disp_norm = disp.permute(0, 2, 3, 4, 1) * scale

    grid = identity + disp_norm  # (1,D,H,W,3)
    return F.grid_sample(image, grid, mode="bilinear", padding_mode="border", align_corners=True)


def _gaussian_smooth(
    tensor: torch.Tensor, sigma: float, kernel_size: int
) -> torch.Tensor:
    """Apply separable Gaussian smoothing along spatial axes."""
    import torch.nn.functional as F

    dim = tensor.ndim - 2  # spatial dims
    x = torch.arange(kernel_size, dtype=torch.float32, device=tensor.device)
    x = x - kernel_size // 2
    kernel_1d = torch.exp(-0.5 * (x / sigma) ** 2)
    kernel_1d = kernel_1d / kernel_1d.sum()

    out = tensor
    for d in range(dim):
        shape = [1, 1] + [1] * dim
        shape[d + 2] = kernel_size
        k = kernel_1d.view(shape)
        pad = [0] * (2 * dim)
        pad[2 * (dim - d - 1)] = kernel_size // 2
        pad[2 * (dim - d - 1) + 1] = kernel_size // 2
        out = F.pad(out, pad, mode="reflect")
        if dim == 3:
            out = F.conv3d(out, k)
        else:
            out = F.conv2d(out, k)
    return out
