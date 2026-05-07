"""ANTs SyN diffeomorphic registration via antspy."""

from __future__ import annotations

import logging

import numpy as np
import SimpleITK as sitk

from models.base import RegistrationMethod, RegistrationResult

logger = logging.getLogger(__name__)


def _sitk_to_ants(img: sitk.Image):
    """Convert a SimpleITK scalar image to an ANTs image.

    sitk returns arrays in (z,y,x) order; ANTs uses (x,y,z) order.
    Spacing is already in (x,y,z) order in both libraries.
    """
    import ants

    arr_zyx = sitk.GetArrayFromImage(img).astype(np.float32)  # (D,H,W)
    arr_xyz = arr_zyx.transpose(2, 1, 0)                      # (W,H,D)
    return ants.from_numpy(
        arr_xyz,
        spacing=list(img.GetSpacing()),
        origin=list(img.GetOrigin()),
    )


def _ants_arr_to_sitk(arr_xyz: np.ndarray, reference: sitk.Image) -> sitk.Image:
    """Convert a scalar ANTs numpy array (x,y,z) back to a sitk image."""
    arr_zyx = arr_xyz.transpose(2, 1, 0)
    out = sitk.GetImageFromArray(arr_zyx)
    out.CopyInformation(reference)
    return out


def _ants_composite_disp(
    fixed_ants,
    fwdtransforms: list,
    reference: sitk.Image,
) -> sitk.Image:
    """Compute the full composite displacement field (affine + SyN) in voxel space.

    Applies the composite transform to three scalar coordinate images (one per
    axis) and computes displaced_coord - original_coord to get the pull
    displacement at each voxel.  This correctly accounts for all transform
    components (affine + SyN warp) unlike reading the SyN file alone.

    Returns a sitk displacement image in (D,H,W,3) layout with voxel-space
    components (dx,dy,dz) matching the (x,y,z) convention expected by
    warp_segmentation() in run_benchmark.py.
    """
    import ants

    W, H, D = fixed_ants.shape  # ANTs (x,y,z)
    spacing = list(fixed_ants.spacing)
    origin = list(fixed_ants.origin)

    disp_components = []
    for axis, size in enumerate([W, H, D]):
        # Coordinate image: voxel value = its index along this axis
        shape = [1, 1, 1]
        shape[axis] = size
        coords = np.zeros((W, H, D), dtype=np.float32)
        coords += np.arange(size, dtype=np.float32).reshape(shape)

        coord_img = ants.from_numpy(coords, spacing=spacing, origin=origin)

        # Apply full composite transform (pull: fixed → moving sampling)
        warped = ants.apply_transforms(
            fixed=fixed_ants,
            moving=coord_img,
            transformlist=fwdtransforms,
            interpolator="linear",
        )
        # Displacement = sampled_coord - original_coord (in physical units = voxels for 1mm)
        disp_components.append(warped.numpy() - coords)

    # Stack: (W,H,D,3) with components (dx_x, dx_y, dx_z) in ANTs (x,y,z) convention
    disp_xyz = np.stack(disp_components, axis=-1)

    # Transpose to sitk (z,y,x) convention → (D,H,W,3)
    disp_zyx = disp_xyz.transpose(2, 1, 0, 3)

    # Components are already in voxel units (spacing = 1mm isotropic)
    # For non-isotropic data, divide by spacing:
    ref_spacing = np.array(reference.GetSpacing(), dtype=np.float32)
    disp_vox = disp_zyx / ref_spacing

    disp_sitk = sitk.GetImageFromArray(disp_vox, isVector=True)
    disp_sitk.CopyInformation(reference)
    return disp_sitk


class ANTsSyNMethod(RegistrationMethod):
    """ANTs SyN diffeomorphic registration.

    Uses antspy (antspyx):  pip install antspyx

    Configuration keys (from configs/ants_syn.yaml):
        syn.grad_step      : float  — gradient step size (default 0.1)
        syn.flow_sigma     : float  — regularization sigma (default 3)
        syn.metric         : str    — similarity metric ("CC", "MI", etc.)
        syn.sampling       : int    — metric sampling (default 4)
        syn.iterations     : list   — iterations per level (default [40,20,10])

    type_of_transform="SyN" includes an affine pre-registration stage.
    The displacement field is computed by composing all transforms (affine +
    SyN) via a coordinate-grid approach, so it correctly captures the full
    composite deformation.
    """

    def register(
        self,
        fixed: sitk.Image,
        moving: sitk.Image,
    ) -> RegistrationResult:
        try:
            import ants
        except ImportError as exc:
            raise ImportError(
                "antspyx is required for ANTsSyNMethod.  "
                "Install it with: pip install antspyx"
            ) from exc

        cfg = self.config.get("syn", {})

        fixed_ants = _sitk_to_ants(fixed)
        moving_ants = _sitk_to_ants(moving)

        logger.info(
            "ANTs SyN: grad_step=%.3f  flow_sigma=%s  metric=%s  iterations=%s",
            cfg.get("grad_step", 0.1),
            cfg.get("flow_sigma", 3),
            cfg.get("metric", "CC"),
            cfg.get("iterations", [40, 20, 10]),
        )

        result = ants.registration(
            fixed=fixed_ants,
            moving=moving_ants,
            type_of_transform="SyN",
            grad_step=cfg.get("grad_step", 0.1),
            flow_sigma=cfg.get("flow_sigma", 3),
            total_sigma=0,
            syn_metric=cfg.get("metric", "CC"),
            syn_sampling=cfg.get("sampling", 4),
            reg_iterations=tuple(cfg.get("iterations", [40, 20, 10])),
            verbose=False,
        )

        # Warped image: uses the full composite transform
        warped_sitk = _ants_arr_to_sitk(result["warpedmovout"].numpy(), fixed)

        # Full composite displacement field (affine + SyN) via coordinate grid
        disp_sitk = _ants_composite_disp(fixed_ants, result["fwdtransforms"], fixed)

        return RegistrationResult(
            warped_image=warped_sitk,
            displacement_field=disp_sitk,
            metrics={},
        )
