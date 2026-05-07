#!/usr/bin/env python3
"""Preprocess VerSe2020 vertebra CT dataset into training-ready .npy format.

VerSe2020 (Verse Challenge 2020) provides CT scans and per-vertebra label maps
in NIfTI format.  This script preprocesses image/label pairs to a common voxel
grid and saves them as NumPy arrays for use with ``scripts/train.py``.

Dataset structure expected (after downloading from https://verse2020.grand-challenge.org/):
    <data_dir>/
        <case_id>/
            <case_id>_ct.nii.gz          or  <case_id>_img.nii.gz
            <case_id>_seg.nii.gz         or  <case_id>_msk.nii.gz

Output
------
``<output_dir>/verse_images.npy``  — shape ``(N, 1, D, H, W)`` float32 in [0, 1]
``<output_dir>/verse_segs.npy``    — shape ``(N, 1, D, H, W)`` uint8 label maps
``<output_dir>/verse_nifti/``      — individual preprocessed NIfTI images (for benchmark)
``<output_dir>/verse_labels/``     — individual preprocessed NIfTI label maps (for benchmark)

Usage
-----
    python scripts/prepare_verse.py --data_dir data/verse2020/
    python scripts/prepare_verse.py --data_dir data/verse2020/ --vol-size 96 96 128

Then train and benchmark:
    python scripts/train.py --method voxelmorph --data <output_dir>/verse_images.npy \
        --output results/checkpoints/voxelmorph_verse/
    python scripts/run_benchmark.py --methods ffd svf voxelmorph \
        --nifti-dir <output_dir>/verse_nifti/ \
        --labels-dir <output_dir>/verse_labels/ \
        --output results/benchmark_verse/
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import SimpleITK as sitk

from data.preprocessing import (
    resample_to_spacing,
    crop_or_pad_to_shape,
    crop_to_label_centroid,
    normalize_ct,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# VerSe2020 HU window: soft-tissue + bone range
HU_MIN = -1000.0
HU_MAX = 1000.0


_CT_SUFFIXES  = ["_ct.nii.gz",  "_img.nii.gz",  "_ct.nii",  "_img.nii"]
_SEG_SUFFIXES = ["_seg-vert_msk.nii.gz", "_seg.nii.gz", "_msk.nii.gz",
                 "_seg-vert_msk.nii",    "_seg.nii",    "_msk.nii"]


def _glob_ct(directory: Path) -> list[Path]:
    results = []
    for s in _CT_SUFFIXES:
        results += sorted(directory.glob(f"*{s}"))
    return results


def _glob_seg(directory: Path) -> list[Path]:
    results = []
    for s in _SEG_SUFFIXES:
        results += sorted(directory.glob(f"*{s}"))
    return results


def _find_image_seg_pairs(data_dir: Path) -> list[tuple[Path, Path | None]]:
    """Discover (image, segmentation) path pairs in *data_dir*.

    Handles three layouts:

    1. **MICCAI2020 BIDS** — separate ``rawdata/`` and ``derivatives/`` trees:
       ``rawdata/sub-verseXXX/anat/*_ct.nii.gz``
       ``derivatives/sub-verseXXX/anat/*_seg-vert_msk.nii.gz``

    2. **Subject-based** — one subdirectory per case, image + seg together:
       ``sub-verseXXX/*_ct.nii.gz`` and ``sub-verseXXX/*_seg.nii.gz``

    3. **Flat** — all files in *data_dir* with no subdirectories.
    """
    pairs: list[tuple[Path, Path | None]] = []

    # --- Layout 1: MICCAI2020 BIDS (rawdata/ + derivatives/) ---
    rawdata_dir     = data_dir / "rawdata"
    derivatives_dir = data_dir / "derivatives"
    if rawdata_dir.is_dir():
        logger.info("Detected MICCAI2020 BIDS layout (rawdata/ + derivatives/).")
        # Build stem → seg path index from derivatives tree
        seg_index: dict[str, Path] = {}
        if derivatives_dir.is_dir():
            for seg_path in derivatives_dir.rglob("*.nii.gz"):
                if any(seg_path.name.endswith(s.lstrip("*")) for s in _SEG_SUFFIXES):
                    # Key on subject stem (e.g. "sub-verse001")
                    stem = seg_path.name.split("_")[0]
                    seg_index.setdefault(stem, seg_path)
            for seg_path in derivatives_dir.rglob("*.nii"):
                if any(seg_path.name.endswith(s.lstrip("*")) for s in _SEG_SUFFIXES):
                    stem = seg_path.name.split("_")[0]
                    seg_index.setdefault(stem, seg_path)

        for img_path in sorted(rawdata_dir.rglob("*.nii.gz")):
            if not any(img_path.name.endswith(s.lstrip("*")) for s in _CT_SUFFIXES):
                continue
            subject_stem = img_path.name.split("_")[0]
            seg = seg_index.get(subject_stem)
            pairs.append((img_path, seg))
        for img_path in sorted(rawdata_dir.rglob("*.nii")):
            if not any(img_path.name.endswith(s.lstrip("*")) for s in _CT_SUFFIXES):
                continue
            subject_stem = img_path.name.split("_")[0]
            seg = seg_index.get(subject_stem)
            pairs.append((img_path, seg))
        if pairs:
            return pairs

    # --- Layout 2: Subject-based (one subdir per case) ---
    subdirs = [p for p in sorted(data_dir.iterdir()) if p.is_dir()]
    if subdirs:
        for case_dir in subdirs:
            img_candidates = _glob_ct(case_dir)
            seg_candidates = _glob_seg(case_dir)
            if img_candidates:
                pairs.append((img_candidates[0],
                               seg_candidates[0] if seg_candidates else None))
        if pairs:
            return pairs

    # --- Layout 3: Flat ---
    for img in _glob_ct(data_dir):
        stem = img.name
        for s in _CT_SUFFIXES:
            stem = stem.replace(s.lstrip("*"), "")
        seg = None
        for ss in _SEG_SUFFIXES:
            candidate = img.parent / (stem + ss.lstrip("*"))
            if candidate.exists():
                seg = candidate
                break
        pairs.append((img, seg))

    return pairs


def preprocess_pair(
    img_path: Path,
    seg_path: Path | None,
    vol_size: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray] | None:
    """Load, resample, centroid-crop, and normalise one CT image + segmentation pair.

    Crops both volumes jointly, centered on the label centroid so that
    vertebrae are consistently positioned across subjects regardless of FOV.
    Falls back to center-crop when no segmentation is provided.

    Returns ``(image_arr, seg_arr)`` as float32 / uint8 arrays of shape
    ``(D, H, W)``, or ``None`` on error.
    """
    # SimpleITK size convention: (x, y, z) = (W, H, D)
    sitk_size = [vol_size[2], vol_size[1], vol_size[0]]
    try:
        img = sitk.ReadImage(str(img_path))
        img = resample_to_spacing(img, 1.0)

        if seg_path is not None:
            seg = sitk.ReadImage(str(seg_path))
            seg = resample_to_spacing(seg, 1.0, interpolator=sitk.sitkNearestNeighbor,
                                      default_value=0.0)
            img, seg = crop_to_label_centroid(img, seg, sitk_size)
        else:
            img = crop_or_pad_to_shape(img, sitk_size)
            seg = sitk.Image(*[int(s) for s in sitk_size], sitk.sitkUInt8)  # empty seg

        img = normalize_ct(img, HU_MIN, HU_MAX)
        img_arr = sitk.GetArrayFromImage(img).astype(np.float32)
        seg_arr = sitk.GetArrayFromImage(seg).astype(np.uint8)
        return img_arr, seg_arr
    except Exception as exc:
        logger.warning("Skipping %s: %s", img_path.name, exc)
        return None


def main() -> None:
    p = argparse.ArgumentParser(
        description="Preprocess VerSe2020 vertebra CT dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--data_dir", type=Path, required=True,
        help="Root directory of the VerSe2020 dataset.",
    )
    p.add_argument(
        "--output_dir", type=Path, default=None,
        help="Output directory (defaults to --data_dir).",
    )
    p.add_argument(
        "--vol-size", type=int, nargs=3, default=[96, 96, 128],
        metavar=("D", "H", "W"),
        help="Target volume size as D H W (depth, height, width).",
    )
    p.add_argument(
        "--max-vols", type=int, default=None,
        help="Limit number of volumes (for quick testing).",
    )
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    output_dir = args.output_dir or args.data_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    vol_size = tuple(args.vol_size)  # (D, H, W)

    if not args.data_dir.exists():
        logger.error("data_dir not found: %s", args.data_dir)
        sys.exit(1)

    # --- Discover pairs ---
    pairs_found = _find_image_seg_pairs(args.data_dir)
    if not pairs_found:
        logger.error("No CT images found in %s", args.data_dir)
        logger.error("Expected files matching *_ct.nii.gz or *_img.nii.gz")
        sys.exit(1)

    if args.max_vols:
        pairs_found = pairs_found[: args.max_vols]

    logger.info(
        "Found %d image(s). Target size: %s. Processing ...",
        len(pairs_found), vol_size,
    )

    images: list[np.ndarray] = []
    segs:   list[np.ndarray] = []
    has_segs = False

    for i, (img_path, seg_path) in enumerate(pairs_found):
        result = preprocess_pair(img_path, seg_path, vol_size)
        if result is None:
            continue
        img_arr, seg_arr = result
        images.append(img_arr)
        segs.append(seg_arr)
        if seg_path is not None and seg_arr.max() > 0:
            has_segs = True

        if (i + 1) % 10 == 0:
            logger.info("  %d / %d done", i + 1, len(pairs_found))

    if not images:
        logger.error("No volumes processed successfully.")
        sys.exit(1)

    n = len(images)
    stems = [pairs_found[i][0].name.replace("_ct.nii.gz", "").replace("_img.nii.gz", "")
             .replace("_ct.nii", "").replace("_img.nii", "")
             for i in range(len(pairs_found)) if i < n]

    # --- Save .npy arrays (for train.py) ---
    vols_arr = np.stack(images, axis=0)[:, np.newaxis]  # (N, 1, D, H, W)
    vols_path = output_dir / "verse_images.npy"
    np.save(vols_path, vols_arr)
    logger.info("Saved %d images → %s  shape=%s", n, vols_path, vols_arr.shape)

    if has_segs:
        segs_arr = np.stack(segs, axis=0)[:, np.newaxis]  # (N, 1, D, H, W)
        segs_path = output_dir / "verse_segs.npy"
        np.save(segs_path, segs_arr)
        logger.info("Saved %d seg maps → %s", n, segs_path)

    # --- Save individual NIfTIs (for run_benchmark.py) ---
    nifti_dir = output_dir / "verse_nifti"
    labels_dir = output_dir / "verse_labels"
    nifti_dir.mkdir(exist_ok=True)
    labels_dir.mkdir(exist_ok=True)

    for i, stem in enumerate(stems):
        img_sitk = sitk.GetImageFromArray(vols_arr[i, 0])
        img_sitk.SetSpacing((1.0, 1.0, 1.0))
        sitk.WriteImage(img_sitk, str(nifti_dir / f"{stem}.nii.gz"))
        if has_segs:
            seg_sitk = sitk.GetImageFromArray(segs[i].astype(np.uint8))
            seg_sitk.SetSpacing((1.0, 1.0, 1.0))
            sitk.WriteImage(seg_sitk, str(labels_dir / f"{stem}_seg.nii.gz"))

    logger.info("Saved NIfTIs → %s/", nifti_dir)
    if has_segs:
        logger.info("Saved label NIfTIs → %s/", labels_dir)

    logger.info(
        "\nDone! Run training with:\n"
        "  python scripts/train.py --method voxelmorph --data %s "
        "--output results/checkpoints/voxelmorph_verse/\n\n"
        "Run benchmark with:\n"
        "  python scripts/run_benchmark.py --methods ffd svf voxelmorph deepali_unet \\\n"
        "    --nifti-dir %s/ --labels-dir %s/ --output results/benchmark_verse/",
        vols_path, nifti_dir, labels_dir,
    )


if __name__ == "__main__":
    main()
