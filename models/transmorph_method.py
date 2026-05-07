"""TransMorph registration method (inference from checkpoint).

Swin Transformer encoder + CNN decoder for deformable 3-D image registration.
Implements the TransMorph-Small configuration with no external dependencies
beyond PyTorch.

Reference
---------
Chen et al., "TransMorph: Transformer for Unsupervised Medical Image
Registration", Medical Image Analysis, 2022.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Dict

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.base import RegistrationMethod, RegistrationResult
from models._spatial import warp, integrate_svf
from models.voxelmorph_method import _sitk_to_tensor, _tensor_to_sitk

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Swin Transformer building blocks
# ---------------------------------------------------------------------------

def _window_partition(x: torch.Tensor, win: int) -> torch.Tensor:
    """Partition (N, D, H, W, C) into non-overlapping windows of size win³.

    Returns (num_windows*N, win, win, win, C).
    """
    N, D, H, W, C = x.shape
    x = x.view(N, D // win, win, H // win, win, W // win, win, C)
    windows = x.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous()
    return windows.view(-1, win, win, win, C)


def _window_reverse(windows: torch.Tensor, win: int, D: int, H: int, W: int) -> torch.Tensor:
    """Reverse _window_partition.  Returns (N, D, H, W, C)."""
    N = int(windows.shape[0] / (D * H * W / win ** 3))
    x = windows.view(N, D // win, H // win, W // win, win, win, win, -1)
    x = x.permute(0, 1, 4, 2, 5, 3, 6, 7).contiguous()
    return x.view(N, D, H, W, -1)


class _WindowAttention(nn.Module):
    """Window-based multi-head self-attention (W-MSA) without relative position bias
    (kept simple for baseline reproducibility)."""

    def __init__(self, dim: int, win: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.win = win
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5

        self.qkv  = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (num_windows*N, win³, C)."""
        B_, L, C = x.shape
        qkv = self.qkv(x).reshape(B_, L, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, L, C)
        x = self.proj_drop(self.proj(x))
        return x


class _SwinBlock(nn.Module):
    """One Swin Transformer block (W-MSA + MLP, no shifted window for simplicity)."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        win: int,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.win = win
        self.norm1 = nn.LayerNorm(dim)
        self.attn  = _WindowAttention(dim, win, num_heads, dropout=drop)
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(mlp_hidden, dim),
            nn.Dropout(drop),
        )

    def forward(self, x: torch.Tensor, D: int, H: int, W: int) -> torch.Tensor:
        """x: (N, D*H*W, C)."""
        N, L, C = x.shape
        shortcut = x
        x = self.norm1(x).view(N, D, H, W, C)

        # Pad to multiple of window size
        pad_d = (self.win - D % self.win) % self.win
        pad_h = (self.win - H % self.win) % self.win
        pad_w = (self.win - W % self.win) % self.win
        if pad_d or pad_h or pad_w:
            x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h, 0, pad_d))

        _, Dp, Hp, Wp, _ = x.shape
        windows = _window_partition(x, self.win)                  # (nW*N, win, win, win, C)
        windows = windows.view(-1, self.win ** 3, C)
        attn_out = self.attn(windows)
        attn_out = attn_out.view(-1, self.win, self.win, self.win, C)
        x = _window_reverse(attn_out, self.win, Dp, Hp, Wp)       # (N, Dp, Hp, Wp, C)

        # Remove padding
        if pad_d or pad_h or pad_w:
            x = x[:, :D, :H, :W, :].contiguous()

        x = x.view(N, D * H * W, C) + shortcut
        x = x + self.mlp(self.norm2(x))
        return x


class _PatchMerging(nn.Module):
    """Downsample by 2× via patch merging (Swin style)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(8 * dim)
        self.reduction = nn.Linear(8 * dim, 2 * dim, bias=False)

    def forward(self, x: torch.Tensor, D: int, H: int, W: int) -> tuple[torch.Tensor, int, int, int]:
        N, L, C = x.shape
        x = x.view(N, D, H, W, C)

        # Pad to even dimensions
        pad_d = D % 2
        pad_h = H % 2
        pad_w = W % 2
        if pad_d or pad_h or pad_w:
            x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h, 0, pad_d))

        x0 = x[:, 0::2, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, 0::2, :]
        x3 = x[:, 0::2, 0::2, 1::2, :]
        x4 = x[:, 1::2, 1::2, 0::2, :]
        x5 = x[:, 1::2, 0::2, 1::2, :]
        x6 = x[:, 0::2, 1::2, 1::2, :]
        x7 = x[:, 1::2, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3, x4, x5, x6, x7], dim=-1)

        D2, H2, W2 = x.shape[1], x.shape[2], x.shape[3]
        x = x.view(N, -1, 8 * C)
        x = self.reduction(self.norm(x))
        return x, D2, H2, W2


class _SwinStage(nn.Module):
    """A sequence of Swin blocks optionally followed by patch merging."""

    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int,
        win: int,
        downsample: bool = True,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([
            _SwinBlock(dim, num_heads, win) for _ in range(depth)
        ])
        self.downsample = _PatchMerging(dim) if downsample else None

    def forward(
        self, x: torch.Tensor, D: int, H: int, W: int
    ) -> tuple[torch.Tensor, int, int, int, torch.Tensor, int, int, int]:
        for blk in self.blocks:
            x = blk(x, D, H, W)
        skip = x  # before downsampling
        skip_D, skip_H, skip_W = D, H, W
        if self.downsample is not None:
            x, D, H, W = self.downsample(x, D, H, W)
        return x, D, H, W, skip, skip_D, skip_H, skip_W


# ---------------------------------------------------------------------------
# Full TransMorph network
# ---------------------------------------------------------------------------

class _TransMorphNet(nn.Module):
    """TransMorph-Small: Swin encoder + CNN decoder.

    Parameters
    ----------
    img_size:
        Input volume shape (D, H, W).  All dims must be divisible by the
        patch size (2) at every stage.
    in_channels:
        Number of input channels (2 for fixed+moving concatenated).
    embed_dim:
        Base feature dimension (doubled at each stage by patch merging).
    depths:
        Number of Swin blocks per stage.
    num_heads:
        Attention heads per stage (one entry per stage).
    window_size:
        Swin window size (cubed).
    int_steps:
        Scaling-and-squaring steps (0 → non-diffeomorphic).
    """

    def __init__(
        self,
        img_size: tuple[int, int, int],
        in_channels: int = 2,
        embed_dim: int = 48,
        depths: list[int] = (2, 2, 4, 2),
        num_heads: list[int] = (3, 6, 12, 24),
        window_size: int = 5,
        int_steps: int = 7,
    ) -> None:
        super().__init__()
        self.int_steps = int_steps
        D, H, W = img_size

        # --- Patch embedding: Conv3d with stride=patch_size ---
        patch_size = 2
        self.patch_embed = nn.Sequential(
            nn.Conv3d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size),
            nn.LayerNorm([embed_dim, D // patch_size, H // patch_size, W // patch_size]),
        )
        # After patch embed: (N, embed_dim, D/2, H/2, W/2)

        # --- Swin encoder stages ---
        self.stages = nn.ModuleList()
        dims = [embed_dim * (2 ** i) for i in range(len(depths))]
        for i, (d, nh) in enumerate(zip(depths, num_heads)):
            downsample = (i < len(depths) - 1)
            self.stages.append(_SwinStage(dims[i], d, nh, window_size, downsample))

        # --- CNN decoder: upsample + skip + conv ---
        # Decoder channels: merge bottleneck with skip from preceding stage
        self.decoder_convs = nn.ModuleList()
        self.decoder_ups   = nn.ModuleList()

        # Iterate decoder from deepest→shallowest (skip dims reversed)
        # skip dims available: dims[2], dims[1], dims[0], embed_dim (patch space)
        enc_dims_reversed = list(reversed(dims[:-1]))  # [dims[2], dims[1], dims[0]]
        in_dec = dims[-1]
        dec_channels = [dims[-1] // 2, dims[-1] // 4, dims[-1] // 8]

        for i, skip_dim in enumerate(enc_dims_reversed):
            out_ch = dec_channels[i]
            self.decoder_ups.append(nn.Upsample(scale_factor=2, mode="trilinear", align_corners=True))
            # after upsample and concat with skip: in_dec + skip_dim channels
            self.decoder_convs.append(nn.Sequential(
                nn.Conv3d(in_dec + skip_dim, out_ch, kernel_size=3, padding=1),
                nn.LeakyReLU(0.2),
                nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1),
                nn.LeakyReLU(0.2),
            ))
            in_dec = out_ch

        # Final upsample back to patch-embed resolution, then upsample to input resolution
        # patch embed halved resolution → need one more 2× up
        self.final_up = nn.Upsample(scale_factor=2, mode="trilinear", align_corners=True)
        self.final_conv = nn.Sequential(
            nn.Conv3d(in_dec, in_dec, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2),
        )

        # Flow head
        self.flow_head = nn.Conv3d(in_dec, 3, kernel_size=3, padding=1)
        nn.init.normal_(self.flow_head.weight, std=1e-5)
        nn.init.zeros_(self.flow_head.bias)

    def forward(
        self, fixed: torch.Tensor, moving: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(flow, warped_moving)``."""
        N = fixed.shape[0]
        x = torch.cat([fixed, moving], dim=1)  # (N, 2, D, H, W)

        # Patch embedding
        x = self.patch_embed[0](x)  # (N, embed_dim, D/2, H/2, W/2)
        _, C, D, H, W = x.shape
        # LayerNorm expects (N, C, D, H, W) but LayerNorm over C dim — reshape
        x = x.flatten(2).transpose(1, 2)  # (N, D*H*W, C)

        # Swin encoder
        skips = []
        for stage in self.stages:
            x, D, H, W, skip, sD, sH, sW = stage(x, D, H, W)
            skips.append((skip, sD, sH, sW))

        # Reshape bottleneck to spatial
        x = x.transpose(1, 2).view(N, -1, D, H, W)

        # CNN decoder with skip connections
        for i, (up, conv) in enumerate(zip(self.decoder_ups, self.decoder_convs)):
            x = up(x)
            skip, sD, sH, sW = skips[-(i + 2)]  # skip from preceding stage
            skip = skip.transpose(1, 2).view(N, -1, sD, sH, sW)
            # Crop/pad skip to match x spatial size
            x = _match_size(x, skip)
            x = torch.cat([x, skip], dim=1)
            x = conv(x)

        # Final upsampling to input resolution
        x = self.final_up(x)
        x = self.final_conv(x)

        velocity = self.flow_head(x)
        flow = integrate_svf(velocity, self.int_steps) if self.int_steps > 0 else velocity
        warped = warp(moving, flow)
        return flow, warped


def _match_size(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Crop or pad x to match ref's spatial size (D, H, W)."""
    xD, xH, xW = x.shape[2:]
    rD, rH, rW = ref.shape[2:]
    if xD != rD or xH != rH or xW != rW:
        x = x[:, :, :rD, :rH, :rW]
    return x


# ---------------------------------------------------------------------------
# RegistrationMethod wrapper
# ---------------------------------------------------------------------------

class TransMorphMethod(RegistrationMethod):
    """TransMorph inference (requires a trained checkpoint).

    Configuration keys
    ------------------
    model.embed_dim : int          Base embedding dimension (default 48).
    model.depths : list[int]       Blocks per stage (default [2,2,4,2]).
    model.num_heads : list[int]    Attention heads per stage (default [3,6,12,24]).
    model.window_size : int        Swin window size (default 5).
    model.int_steps : int          Scaling-and-squaring steps (default 7).
    training.checkpoint : str      Path to pretrained weights.
    """

    def register(
        self,
        fixed: sitk.Image,
        moving: sitk.Image,
    ) -> RegistrationResult:
        model_cfg = self.config.get("model", {})
        train_cfg = self.config.get("training", {})

        embed_dim: int      = model_cfg.get("embed_dim", 48)
        depths: list[int]   = model_cfg.get("depths", [2, 2, 4, 2])
        num_heads: list[int]= model_cfg.get("num_heads", [3, 6, 12, 24])
        window_size: int    = model_cfg.get("window_size", 5)
        int_steps: int      = model_cfg.get("int_steps", 7)
        checkpoint: str     = train_cfg.get("checkpoint", "")

        if not checkpoint:
            raise ValueError(
                "TransMorphMethod requires a trained checkpoint. "
                "Set 'training.checkpoint' in configs/transmorph.yaml."
            )
        ckpt_path = Path(checkpoint)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("TransMorph inference on device: %s", device)

        # Infer image size from fixed image
        arr = sitk.GetArrayFromImage(fixed)  # (D, H, W)
        img_size = tuple(arr.shape)

        net = _TransMorphNet(
            img_size=img_size,
            embed_dim=embed_dim,
            depths=depths,
            num_heads=num_heads,
            window_size=window_size,
            int_steps=int_steps,
        ).to(device)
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
