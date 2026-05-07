"""Shared spatial transformation utilities for learning-based registration methods."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def warp(image: torch.Tensor, disp: torch.Tensor) -> torch.Tensor:
    """Warp *image* by a displacement field *disp*.

    Parameters
    ----------
    image:
        (N, C, D, H, W) image tensor.
    disp:
        (N, 3, D, H, W) displacement field in **voxel** units.
        Channel order: ``[dx_W, dy_H, dz_D]`` (x→W, y→H, z→D).

    Returns
    -------
    torch.Tensor
        Warped image, same shape as *image*.
    """
    N, _, D, H, W = image.shape

    # Build identity grid in normalised coordinates
    coords_d = torch.linspace(-1.0, 1.0, D, device=image.device)
    coords_h = torch.linspace(-1.0, 1.0, H, device=image.device)
    coords_w = torch.linspace(-1.0, 1.0, W, device=image.device)
    grid_d, grid_h, grid_w = torch.meshgrid(coords_d, coords_h, coords_w, indexing="ij")
    # grid_sample expects last dim = (x, y, z) = (W, H, D)
    identity = torch.stack([grid_w, grid_h, grid_d], dim=-1)  # (D, H, W, 3)
    identity = identity.unsqueeze(0).expand(N, -1, -1, -1, -1)  # (N, D, H, W, 3)

    # Normalise displacement: voxels → [-1, 1]
    scale = torch.tensor(
        [2.0 / max(W - 1, 1), 2.0 / max(H - 1, 1), 2.0 / max(D - 1, 1)],
        device=image.device,
    )
    disp_norm = disp.permute(0, 2, 3, 4, 1) * scale  # (N, D, H, W, 3)

    grid = identity + disp_norm
    return F.grid_sample(
        image, grid, align_corners=True, mode="bilinear", padding_mode="border"
    )


def compose(u1: torch.Tensor, u2: torch.Tensor) -> torch.Tensor:
    """Compose two displacement fields: φ = φ1 ∘ φ2.

    Returns the displacement ``u`` such that ``x + u(x) = φ1(φ2(x))``.

    Parameters
    ----------
    u1, u2:
        (N, 3, D, H, W) displacement fields in voxel units.
    """
    # φ1(φ2(x)) = x + u2(x) + u1(x + u2(x))
    return u2 + warp(u1, u2)


def integrate_svf(v: torch.Tensor, num_steps: int = 7) -> torch.Tensor:
    """Integrate a stationary velocity field via scaling-and-squaring.

    Parameters
    ----------
    v:
        (N, 3, D, H, W) velocity field in voxel units.
    num_steps:
        Number of squaring steps (integration accuracy ∝ 2^num_steps).

    Returns
    -------
    torch.Tensor
        Diffeomorphic displacement field φ = exp(v), same shape as *v*.
    """
    phi = v / (2 ** num_steps)
    for _ in range(num_steps):
        phi = compose(phi, phi)
    return phi
