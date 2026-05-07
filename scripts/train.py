#!/usr/bin/env python3
"""Training script for learning-based registration methods.

Supported methods
-----------------
voxelmorph, voxelmorph_pp, deepali_unet, synthmorph
    Standard LCC + gradient-penalty training on image pairs.
    (voxelmorph_pp trains the same base network as voxelmorph;
     instance optimisation happens at inference time.)

cyclemorph
    Bidirectional training with cycle-consistency loss.

synthmorph
    Trains on synthetic label maps; no real image pairs needed.
    Activated when config ``training.mode: synthmorph``.

transmorph
    Swin Transformer encoder; same loss as voxelmorph.

Supported dataset formats
--------------------------
1. **NumPy array** (``--data path/to/file.npy``):
   Shape ``(N, 2, D, H, W)`` float32 in [0, 1].
   ``data[i, 0]`` = moving image, ``data[i, 1]`` = fixed image.

2. **Directory of NIfTI files** (``--data path/to/dir/``):
   All ``*.nii`` / ``*.nii.gz`` files are loaded and randomly paired.

Example
-------
    python scripts/train.py --method voxelmorph --data data/ixi_t2_pairs.npy
    python scripts/train.py --method cyclemorph --data data/ixi_t2_pairs.npy
    python scripts/train.py --method synthmorph --config configs/synthmorph.yaml --data data/ixi_t2_pairs.npy
    python scripts/train.py --method transmorph  --data data/ixi_t2_pairs.npy
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset, random_split

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

TRAINABLE_METHODS = [
    "voxelmorph",
    "voxelmorph_pp",
    "cyclemorph",
    "transmorph",
    "synthmorph",
    "deepali_unet",
]

# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

class NumpyPairDataset(Dataset):
    """Pairs dataset from a pre-processed .npy file.

    Accepts two formats:
    - ``(N, 2, D, H, W)`` — pre-built pairs (index 0 = moving, 1 = fixed)
    - ``(N, 1, D, H, W)`` or ``(N, D, H, W)`` — individual volumes; pairs are
      sampled on-the-fly each epoch to avoid materialising all N*(N-1) pairs.
    """

    def __init__(self, npy_path: Path, pairs_per_epoch: int = 2000) -> None:
        data = np.load(npy_path, mmap_mode="r")
        if data.ndim == 4:
            # (N, D, H, W) → treat as volumes
            self._vols = data.astype(np.float32)
            self._pairs = None
        elif data.ndim == 5 and data.shape[1] == 1:
            # (N, 1, D, H, W) → volumes with channel dim
            self._vols = data[:, 0].astype(np.float32)
            self._pairs = None
        elif data.ndim == 5 and data.shape[1] == 2:
            # (N, 2, D, H, W) → pre-built pairs
            self._vols = None
            self._pairs = data.astype(np.float32)
        else:
            raise ValueError(f"Unexpected .npy shape {data.shape}")

        if self._vols is not None:
            n = len(self._vols)
            self._pairs_per_epoch = min(pairs_per_epoch, n * (n - 1))
            self._resample_indices()
            logger.info(
                "Loaded %d volumes from %s; sampling %d pairs per epoch on-the-fly",
                n, npy_path, self._pairs_per_epoch,
            )
        else:
            logger.info("Loaded %d pre-built pairs from %s", len(self._pairs), npy_path)

    def _resample_indices(self) -> None:
        """Draw fresh random (moving, fixed) index pairs."""
        n = len(self._vols)
        rng = np.random.default_rng()
        moving_idx = rng.integers(0, n, size=self._pairs_per_epoch)
        fixed_idx  = rng.integers(0, n, size=self._pairs_per_epoch)
        # avoid identical pairs
        same = moving_idx == fixed_idx
        fixed_idx[same] = (fixed_idx[same] + 1) % n
        self._indices = list(zip(moving_idx.tolist(), fixed_idx.tolist()))

    def __len__(self) -> int:
        if self._pairs is not None:
            return len(self._pairs)
        return len(self._indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._pairs is not None:
            moving = torch.from_numpy(self._pairs[idx, 0:1])
            fixed  = torch.from_numpy(self._pairs[idx, 1:2])
        else:
            m, f = self._indices[idx]
            moving = torch.from_numpy(self._vols[m][np.newaxis])
            fixed  = torch.from_numpy(self._vols[f][np.newaxis])
        return fixed, moving

    @property
    def vol_shape(self) -> Tuple[int, int, int]:
        if self._pairs is not None:
            return tuple(self._pairs.shape[2:])
        return tuple(self._vols.shape[1:])


class NiftiPairDataset(Dataset):
    """Randomly-paired dataset from a directory of NIfTI files."""

    def __init__(self, data_dir: Path, volume_size: Tuple[int, int, int]) -> None:
        import SimpleITK as sitk
        from data.preprocessing import resample_to_spacing, crop_or_pad_to_shape, normalize_intensity

        nifti_files = sorted(
            list(data_dir.glob("*.nii.gz")) + list(data_dir.glob("*.nii"))
        )
        if not nifti_files:
            raise FileNotFoundError(f"No NIfTI files found in {data_dir}")
        logger.info("Found %d NIfTI files in %s", len(nifti_files), data_dir)

        vols = []
        for p in nifti_files:
            img = sitk.ReadImage(str(p))
            img = resample_to_spacing(img, 1.0)
            img = normalize_intensity(img)
            img = crop_or_pad_to_shape(img, volume_size)
            arr = sitk.GetArrayFromImage(img).astype(np.float32)
            vols.append(torch.from_numpy(arr).unsqueeze(0))

        self.vols = vols
        self._vol_shape = tuple(vols[0].shape[1:])
        n = len(vols)
        self.pairs = [(i, j) for i in range(n) for j in range(n) if i != j]

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        i, j = self.pairs[idx]
        return self.vols[j], self.vols[i]

    @property
    def vol_shape(self) -> Tuple[int, int, int]:
        return self._vol_shape


# ---------------------------------------------------------------------------
# Loss helpers
# ---------------------------------------------------------------------------

def _gradient_penalty(flow: torch.Tensor) -> torch.Tensor:
    dz = flow[:, :, 1:, :, :] - flow[:, :, :-1, :, :]
    dy = flow[:, :, :, 1:, :] - flow[:, :, :, :-1, :]
    dx = flow[:, :, :, :, 1:] - flow[:, :, :, :, :-1]
    return (dz.pow(2).mean() + dy.pow(2).mean() + dx.pow(2).mean()) / 3.0


def _lcc(x: torch.Tensor, y: torch.Tensor, win: int = 9) -> torch.Tensor:
    """Local cross-correlation (negative, so minimise)."""
    c = win ** 3
    filt = torch.ones(1, 1, win, win, win, device=x.device) / c
    pad  = win // 2
    x2, y2, xy = x * x, y * y, x * y
    mu_x  = F.conv3d(x,  filt, padding=pad)
    mu_y  = F.conv3d(y,  filt, padding=pad)
    mu_x2 = F.conv3d(x2, filt, padding=pad)
    mu_y2 = F.conv3d(y2, filt, padding=pad)
    mu_xy = F.conv3d(xy, filt, padding=pad)
    cross = mu_xy - mu_x * mu_y
    var_x = mu_x2 - mu_x * mu_x
    var_y = mu_y2 - mu_y * mu_y
    return -(cross * cross / (var_x * var_y + 1e-5)).mean()


# ---------------------------------------------------------------------------
# SynthMorph: synthetic label map generation
# ---------------------------------------------------------------------------

def _make_synthetic_pair(
    vol_shape: Tuple[int, int, int],
    num_labels: int,
    device: torch.device,
    num_blobs: int = 16,
    blob_sigma: float = 0.15,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate a synthetic fixed/moving image pair from random label maps.

    Strategy (simplified SynthMorph):
    1. Generate random label map via Gaussian blobs, one class per blob.
    2. Apply a random SVF warp to get the moving label map.
    3. Assign each label class a random intensity in [0, 1].
    4. Return (fixed_image, moving_image) as (1, 1, D, H, W) tensors.
    """
    from models._spatial import warp, integrate_svf

    D, H, W = vol_shape

    # --- Random label map (fixed) ---
    label_map = torch.zeros(1, D, H, W, device=device, dtype=torch.long)
    coords_d = torch.linspace(0, 1, D, device=device)
    coords_h = torch.linspace(0, 1, H, device=device)
    coords_w = torch.linspace(0, 1, W, device=device)
    gd, gh, gw = torch.meshgrid(coords_d, coords_h, coords_w, indexing="ij")

    for k in range(1, num_blobs + 1):
        label_id = (k % num_labels) + 1
        cd, ch, cw = torch.rand(3, device=device).tolist()
        blob = torch.exp(
            -0.5 * (
                ((gd - cd) / blob_sigma) ** 2
                + ((gh - ch) / blob_sigma) ** 2
                + ((gw - cw) / blob_sigma) ** 2
            )
        )
        label_map[0][blob > 0.3] = label_id

    # --- Random SVF warp for moving label map ---
    vel_scale = 1.5
    velocity = torch.randn(1, 3, D, H, W, device=device) * vel_scale
    # Smooth velocity for plausible deformations
    velocity = F.avg_pool3d(velocity, kernel_size=5, stride=1, padding=2)
    phi = integrate_svf(velocity, num_steps=7)
    label_map_float = label_map.float().unsqueeze(0)  # (1, 1, D, H, W)
    moved_label = warp(label_map_float, phi)
    moved_label = moved_label.squeeze(0).long()  # (1, D, H, W)

    # --- Label map → image via random per-label intensities ---
    max_label = num_labels + 1
    intensities = torch.rand(max_label + 1, device=device)

    fixed_img  = intensities[label_map.clamp(0, max_label)].unsqueeze(0)   # (1, 1, D, H, W)
    moving_img = intensities[moved_label.clamp(0, max_label)].unsqueeze(0) # (1, 1, D, H, W)

    return fixed_img, moving_img


# ---------------------------------------------------------------------------
# Model factories
# ---------------------------------------------------------------------------

def _build_standard_net(method: str, model_cfg: dict, vol_shape: Tuple[int, ...]) -> nn.Module:
    """Instantiate the network for standard (non-CycleMorph) methods."""
    int_steps = model_cfg.get("int_steps", 7)
    if method in ("voxelmorph", "voxelmorph_pp", "synthmorph"):
        from models.voxelmorph_method import _VoxelMorphUNet
        enc_nf = model_cfg.get("enc_nf", [16, 32, 32, 32])
        dec_nf = model_cfg.get("dec_nf", [32, 32, 32, 32, 32, 16, 16])
        return _VoxelMorphUNet(enc_nf, dec_nf, int_steps)
    elif method == "deepali_unet":
        from models.deepali_unet_method import _DeepAliUNet
        enc_nf = model_cfg.get("enc_nf", [16, 32, 32, 32, 32])
        dec_nf = model_cfg.get("dec_nf", [32, 32, 32, 32, 32, 32, 16, 16])
        return _DeepAliUNet(enc_nf, dec_nf, int_steps)
    elif method == "transmorph":
        from models.transmorph_method import _TransMorphNet
        return _TransMorphNet(
            img_size=vol_shape,
            embed_dim=model_cfg.get("embed_dim", 48),
            depths=model_cfg.get("depths", [2, 2, 4, 2]),
            num_heads=model_cfg.get("num_heads", [3, 6, 12, 24]),
            window_size=model_cfg.get("window_size", 5),
            int_steps=int_steps,
        )
    else:
        raise ValueError(f"Unknown method for standard training: {method}")


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------

from dataclasses import dataclass


@dataclass
class _LossParams:
    img_weight:   float
    reg_weight:   float
    cycle_weight: float
    window_size:  int


def _cyclemorph_loss(
    out: dict,
    fixed: torch.Tensor,
    moving: torch.Tensor,
    lp: _LossParams,
) -> torch.Tensor:
    loss_sim = lp.img_weight * (
        _lcc(out["warped_ab"], fixed,  lp.window_size)
        + _lcc(out["warped_ba"], moving, lp.window_size)
    )
    loss_reg = lp.reg_weight * (
        _gradient_penalty(out["phi_ab"]) + _gradient_penalty(out["phi_ba"])
    )
    loss_cycle = lp.cycle_weight * (
        F.mse_loss(out["cycle_a"], moving) + F.mse_loss(out["cycle_b"], fixed)
    )
    return loss_sim + loss_reg + loss_cycle


def _train_cyclemorph(
    model_cfg: dict,
    lr: float,
    epochs: int,
    device: torch.device,
    train_loader: DataLoader,
    val_loader: DataLoader,
    lp: _LossParams,
    best_ckpt: Path,
    last_ckpt: Path,
    patience: int = 30,
    min_delta: float = 0.001,
) -> None:
    from models.cyclemorph_method import CycleMorphNet

    enc_nf    = model_cfg.get("enc_nf", [16, 32, 32, 32])
    dec_nf    = model_cfg.get("dec_nf", [32, 32, 32, 32, 32, 16, 16])
    int_steps = model_cfg.get("int_steps", 7)

    model     = CycleMorphNet(enc_nf, dec_nf, int_steps).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.0)
    logger.info("CycleMorph  params: %d", sum(p.numel() for p in model.parameters()))

    best_val_loss = float("inf")
    epochs_no_improve = 0
    for epoch in range(1, epochs + 1):
        t0         = time.time()
        train_loss = _cyclemorph_epoch(model, optimizer, train_loader, device, lp, train=True)
        val_loss   = _cyclemorph_epoch(model, optimizer, val_loader,   device, lp, train=False)
        logger.info(
            "Epoch %4d/%d  train=%.4f  val=%.4f  (%.1fs)",
            epoch, epochs, train_loss, val_loss, time.time() - t0,
        )
        torch.save(model.state_dict(), last_ckpt)
        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), best_ckpt)
            logger.info("  New best val loss: %.4f → saved %s", best_val_loss, best_ckpt)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                logger.info(
                    "Early stopping at epoch %d: no improvement > %.4f for %d epochs.",
                    epoch, min_delta, patience,
                )
                break


def _cyclemorph_epoch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loader: DataLoader,
    device: torch.device,
    lp: _LossParams,
    train: bool,
) -> float:
    model.train(train)
    total = 0.0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for fixed, moving in loader:
            fixed, moving = fixed.to(device), moving.to(device)
            if train:
                optimizer.zero_grad()
            out  = model(moving, fixed)
            loss = _cyclemorph_loss(out, fixed, moving, lp)
            if train:
                loss.backward()
                optimizer.step()
            total += loss.item()
    return total / len(loader)


def _train_standard(
    net: nn.Module,
    lr: float,
    epochs: int,
    device: torch.device,
    train_loader: DataLoader,
    val_loader: DataLoader,
    lp: _LossParams,
    best_ckpt: Path,
    last_ckpt: Path,
    synth_mode: bool,
    vol_shape: Tuple[int, int, int],
    num_labels: int,
    patience: int = 30,
    min_delta: float = 0.001,
) -> None:
    optimizer     = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=0.0)
    best_val_loss = float("inf")
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        t0         = time.time()
        train_loss = _standard_train_epoch(
            net, optimizer, train_loader, device, lp,
            synth_mode, vol_shape, num_labels,
        )
        val_loss   = _standard_val_epoch(net, val_loader, device, lp)
        logger.info(
            "Epoch %4d/%d  train=%.4f  val=%.4f  (%.1fs)",
            epoch, epochs, train_loss, val_loss, time.time() - t0,
        )
        torch.save(net.state_dict(), last_ckpt)
        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            epochs_no_improve = 0
            torch.save(net.state_dict(), best_ckpt)
            logger.info("  New best val loss: %.4f → saved %s", best_val_loss, best_ckpt)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                logger.info(
                    "Early stopping at epoch %d: no improvement > %.4f for %d epochs.",
                    epoch, min_delta, patience,
                )
                break


def _standard_train_epoch(
    net: nn.Module,
    optimizer: torch.optim.Optimizer,
    train_loader: DataLoader,
    device: torch.device,
    lp: _LossParams,
    synth_mode: bool,
    vol_shape: Tuple[int, int, int],
    num_labels: int,
) -> float:
    net.train()
    total = 0.0
    if synth_mode:
        steps = max(len(train_loader), 10)
        valid_steps = 0
        for _ in range(steps):
            fixed, moving = _make_synthetic_pair(vol_shape, num_labels, device)
            optimizer.zero_grad()
            flow, warped = net(fixed, moving)
            loss = lp.img_weight * _lcc(warped, fixed, lp.window_size) + lp.reg_weight * _gradient_penalty(flow)
            if not torch.isfinite(loss):
                continue  # skip degenerate synthetic pair (zero-variance label map)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
            optimizer.step()
            total += loss.item()
            valid_steps += 1
        return total / max(valid_steps, 1)
    else:
        for fixed, moving in train_loader:
            fixed, moving = fixed.to(device), moving.to(device)
            optimizer.zero_grad()
            flow, warped = net(fixed, moving)
            loss = lp.img_weight * _lcc(warped, fixed, lp.window_size) + lp.reg_weight * _gradient_penalty(flow)
            loss.backward()
            optimizer.step()
            total += loss.item()
        return total / len(train_loader)


def _standard_val_epoch(
    net: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    lp: _LossParams,
) -> float:
    net.eval()
    total = 0.0
    with torch.no_grad():
        for fixed, moving in val_loader:
            fixed, moving = fixed.to(device), moving.to(device)
            flow, warped = net(fixed, moving)
            total += (
                lp.img_weight * _lcc(warped, fixed, lp.window_size)
                + lp.reg_weight * _gradient_penalty(flow)
            ).item()
    return total / len(val_loader)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Train a learning-based registration network.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--method", "-m",
        required=True,
        choices=TRAINABLE_METHODS,
        help="Which network to train.",
    )
    p.add_argument(
        "--data", "-d",
        required=True,
        type=Path,
        help="Path to .npy dataset file or directory of NIfTI files.",
    )
    p.add_argument(
        "--config", "-c",
        type=Path,
        default=None,
        help="YAML config. Defaults to configs/<method>.yaml.",
    )
    p.add_argument(
        "--output", "-o",
        type=Path,
        default=Path("results/checkpoints"),
        help="Directory to save checkpoints.",
    )
    p.add_argument(
        "--volume-size",
        nargs=3,
        type=int,
        default=[160, 160, 160],
        metavar=("D", "H", "W"),
        help="Target volume size for NIfTI loader (ignored for .npy).",
    )
    p.add_argument(
        "--val-split",
        type=float,
        default=0.1,
        help="Fraction of data used for validation.",
    )
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> None:
    args = build_parser().parse_args()

    # --- Config ---
    if args.config is None:
        args.config = (
            Path(__file__).resolve().parent.parent / "configs" / f"{args.method}.yaml"
        )
    with open(args.config) as f:
        config = yaml.safe_load(f)

    model_cfg  = config.get("model", {})
    train_cfg  = config.get("training", {})
    loss_cfg   = config.get("loss", {})

    epochs:       int   = train_cfg.get("epochs", 500)
    lr:           float = train_cfg.get("lr", 1e-4)
    img_weight:   float = loss_cfg.get("image", {}).get("weight", 1.0)
    reg_weight:   float = loss_cfg.get("regularization", {}).get("weight", 0.01)
    cycle_weight: float = loss_cfg.get("cycle_weight", 1.0)
    window_size:  int   = loss_cfg.get("image", {}).get("window_size", 9)
    num_labels:   int   = train_cfg.get("num_labels", 26)
    synth_mode:   bool  = (train_cfg.get("mode", "") == "synthmorph")

    if args.method == "synthmorph" and not synth_mode:
        logger.warning(
            "Method is 'synthmorph' but config training.mode != 'synthmorph'. "
            "Set training.mode: synthmorph in configs/synthmorph.yaml."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Training on device: %s", device)

    # --- Dataset ---
    data_path = args.data
    if data_path.suffix == ".npy":
        dataset = NumpyPairDataset(data_path)
    elif data_path.is_dir():
        dataset = NiftiPairDataset(data_path, tuple(args.volume_size))
    else:
        raise ValueError(f"--data must be a .npy file or directory, got: {data_path}")

    vol_shape: Tuple[int, int, int] = dataset.vol_shape
    logger.info("Dataset size: %d pairs  vol_shape: %s", len(dataset), vol_shape)

    torch.manual_seed(args.seed)
    n_val   = max(1, int(len(dataset) * args.val_split))
    n_train = len(dataset) - n_val
    train_set, val_set = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(train_set, batch_size=1, shuffle=True)
    val_loader   = DataLoader(val_set,   batch_size=1, shuffle=False)
    logger.info("Train: %d  Val: %d", n_train, n_val)

    # --- Output dir ---
    args.output.mkdir(parents=True, exist_ok=True)
    best_ckpt  = args.output / f"{args.method}_best.pth"
    last_ckpt  = args.output / f"{args.method}_last.pth"
    config_out = args.output / f"{args.method}_trained.yaml"

    loss_params = _LossParams(img_weight, reg_weight, cycle_weight, window_size)

    if args.method == "cyclemorph":
        _train_cyclemorph(
            model_cfg, lr, epochs, device,
            train_loader, val_loader,
            loss_params, best_ckpt, last_ckpt,
        )
    else:
        net = _build_standard_net(args.method, model_cfg, vol_shape).to(device)
        logger.info(
            "Model: %s  params: %d",
            args.method,
            sum(p.numel() for p in net.parameters()),
        )
        _train_standard(
            net, lr, epochs, device,
            train_loader, val_loader,
            loss_params, best_ckpt, last_ckpt,
            synth_mode=synth_mode,
            vol_shape=vol_shape,
            num_labels=num_labels,
        )

    config["training"]["checkpoint"] = str(best_ckpt.resolve())
    with open(config_out, "w") as f:
        yaml.dump(config, f, default_flow_style=False)
    logger.info("Training complete. Best checkpoint: %s", best_ckpt)
    logger.info("Updated config: %s", config_out)
    logger.info(
        "To run inference:\n  python scripts/register.py --method %s --config %s "
        "--fixed <fixed.nii.gz> --moving <moving.nii.gz>",
        args.method,
        config_out,
    )


if __name__ == "__main__":
    main()
