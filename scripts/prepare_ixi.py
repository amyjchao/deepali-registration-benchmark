#!/usr/bin/env python3
"""Download and preprocess the IXI T2 dataset into training-ready .npy format.

Downloads IXI-T2.tar from the official Imperial College London mirror,
extracts all NIfTI files, preprocesses each volume to a common voxel grid,
and saves the result as a single NumPy array for fast training.

Output
------
``data/ixi_t2.npy``  — shape ``(N, 1, D, H, W)`` float32 in [0, 1]
``data/ixi_t2_pairs.npy`` — shape ``(M, 2, D, H, W)`` moving/fixed pairs

Usage
-----
    python scripts/prepare_ixi.py
    python scripts/prepare_ixi.py --vol-size 160 --output-dir data/
"""

from __future__ import annotations

import argparse
import logging
import sys
import tarfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import SimpleITK as sitk

from data.preprocessing import resample_to_spacing, crop_or_pad_to_shape, normalize_intensity

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

IXI_T2_URL = "http://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-T2.tar"
TAR_FILENAME = "IXI-T2.tar"


def download_with_progress(url: str, dest: Path) -> None:
    """Download *url* to *dest* with a progress bar."""
    logger.info("Downloading %s → %s", url, dest)

    def _hook(count, block_size, total_size):
        pct = count * block_size * 100 // max(total_size, 1)
        mb = count * block_size / 1024 / 1024
        total_mb = total_size / 1024 / 1024
        print(f"\r  {pct:3d}%  {mb:.1f} / {total_mb:.1f} MB", end="", flush=True)

    urllib.request.urlretrieve(url, dest, reporthook=_hook)
    print()
    logger.info("Download complete: %s", dest)


def preprocess_volume(
    path: Path,
    vol_size: int,
) -> np.ndarray | None:
    """Load, resample, normalise, and crop/pad one NIfTI volume.

    Returns float32 array of shape ``(D, H, W)`` or ``None`` on error.
    """
    try:
        img = sitk.ReadImage(str(path))
        img = resample_to_spacing(img, 1.0)
        img = normalize_intensity(img)
        img = crop_or_pad_to_shape(img, [vol_size, vol_size, vol_size])
        arr = sitk.GetArrayFromImage(img).astype(np.float32)
        return arr  # (D, H, W)
    except Exception as exc:
        logger.warning("Skipping %s: %s", path.name, exc)
        return None


def build_pairs(vols: np.ndarray, seed: int = 42) -> np.ndarray:
    """Create random moving/fixed pairs from a set of volumes.

    Each volume appears roughly equally often as moving and as fixed.
    Returns array of shape ``(N*(N-1), 2, D, H, W)``.
    """
    n = len(vols)
    rng = np.random.default_rng(seed)
    indices = np.array([(i, j) for i in range(n) for j in range(n) if i != j])
    rng.shuffle(indices)
    pairs = np.stack([
        np.stack([vols[m], vols[f]], axis=0)   # (2, D, H, W)
        for m, f in indices
    ], axis=0)  # (M, 2, D, H, W)
    return pairs


def main() -> None:
    p = argparse.ArgumentParser(
        description="Download and preprocess IXI T2 dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--output-dir", type=Path, default=Path("data"), help="Output directory.")
    p.add_argument("--vol-size", type=int, default=160, help="Isotropic voxel grid size (³).")
    p.add_argument("--max-vols", type=int, default=None, help="Limit number of volumes (for testing).")
    p.add_argument("--skip-download", action="store_true", help="Skip download if tar already exists.")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tar_path = args.output_dir / TAR_FILENAME
    nifti_dir = args.output_dir / "ixi_t2_nifti"
    vols_path = args.output_dir / "ixi_t2.npy"

    # --- 1. Download ---
    if not tar_path.exists() or not args.skip_download:
        download_with_progress(IXI_T2_URL, tar_path)
    else:
        logger.info("Skipping download — %s already exists.", tar_path)

    # --- 2. Extract ---
    if not nifti_dir.exists() or not any(nifti_dir.glob("*.nii.gz")):
        logger.info("Extracting %s → %s", tar_path, nifti_dir)
        nifti_dir.mkdir(exist_ok=True)
        with tarfile.open(tar_path, "r") as tf:
            tf.extractall(nifti_dir)
        logger.info("Extraction complete.")
    else:
        logger.info("NIfTI files already extracted in %s.", nifti_dir)

    # --- 3. Preprocess ---
    nifti_files = sorted(nifti_dir.rglob("*.nii.gz"))
    if not nifti_files:
        nifti_files = sorted(nifti_dir.rglob("*.nii"))
    if not nifti_files:
        logger.error("No NIfTI files found in %s after extraction.", nifti_dir)
        sys.exit(1)

    if args.max_vols:
        nifti_files = nifti_files[: args.max_vols]
    logger.info("Preprocessing %d volumes at %d³ voxels ...", len(nifti_files), args.vol_size)

    vols = []
    for i, path in enumerate(nifti_files):
        arr = preprocess_volume(path, args.vol_size)
        if arr is not None:
            vols.append(arr)
        if (i + 1) % 20 == 0:
            logger.info("  %d / %d done", i + 1, len(nifti_files))

    if not vols:
        logger.error("No volumes processed successfully.")
        sys.exit(1)

    vols_arr = np.stack(vols, axis=0)[:, np.newaxis]  # (N, 1, D, H, W)
    np.save(vols_path, vols_arr)
    logger.info("Saved %d volumes → %s  shape=%s", len(vols), vols_path, vols_arr.shape)

    logger.info(
        "\nDone! Run training with:\n"
        "  python scripts/train.py --method voxelmorph   --data %s\n"
        "  python scripts/train.py --method deepali_unet --data %s",
        vols_path,
        vols_path,
    )


if __name__ == "__main__":
    main()
