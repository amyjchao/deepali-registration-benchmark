#!/usr/bin/env python3
"""Preprocessing pipeline CLI.

Applies an nnU-Net-style preprocessing sequence to a directory of medical
images so that the pipeline works correctly on *any* NIfTI, regardless of
how it was acquired or stored:

    1. Reorient to RAS+ canonical orientation   (always, unless --no-reorient)
    2. Resample to a target voxel spacing        (--spacing or --auto-spacing)
    3. Crop / pad to a fixed spatial shape       (--shape, optional)
    4. Normalize intensities                     (--normalize, --modality)

Steps 1 and 2 together mirror nnU-Net's dataset fingerprinting + resampling:
the pipeline detects what the data looks like and adapts, rather than relying
on the caller knowing the right values in advance.

Examples
--------
    # Basic: reorient + resample to 1 mm isotropic
    python scripts/preprocess.py -i data/raw -o data/processed --spacing 1.0

    # Auto-detect target spacing from the dataset median (no --spacing needed)
    python scripts/preprocess.py -i data/raw -o data/processed --auto-spacing

    # Full pipeline: auto-spacing + fixed shape + CT normalization
    python scripts/preprocess.py -i data/raw -o data/processed \\
        --auto-spacing --shape 96 96 128 --normalize --modality ct

    # Skip reorientation (e.g. data already in RAS+)
    python scripts/preprocess.py -i data/raw -o data/processed \\
        --spacing 1.0 --no-reorient
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.loaders import load_image, save_image
from data.preprocessing import (
    compute_dataset_spacing,
    crop_or_pad_to_shape,
    normalize_ct,
    normalize_intensity,
    reorient_to_ras,
    resample_to_spacing,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".nii", ".nii.gz", ".mhd", ".mha", ".nrrd"}


def is_image(path: Path) -> bool:
    return "".join(path.suffixes).lower() in IMAGE_SUFFIXES or path.suffix.lower() in IMAGE_SUFFIXES


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Preprocess medical images: reorient, resample, crop/pad, normalize.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--input",  "-i", required=True, type=Path,
                   help="Directory containing raw image files.")
    p.add_argument("--output", "-o", required=True, type=Path,
                   help="Directory where preprocessed images will be saved.")

    # ── Orientation ──────────────────────────────────────────────────────────
    orient = p.add_mutually_exclusive_group()
    orient.add_argument(
        "--reorient", dest="reorient", action="store_true", default=True,
        help="Reorient every image to RAS+ canonical orientation (default: on).",
    )
    orient.add_argument(
        "--no-reorient", dest="reorient", action="store_false",
        help="Skip reorientation (use only if data is already in a consistent orientation).",
    )

    # ── Spacing ───────────────────────────────────────────────────────────────
    spacing_grp = p.add_mutually_exclusive_group()
    spacing_grp.add_argument(
        "--spacing", "-s", type=float, default=None,
        help="Target isotropic voxel spacing in mm (e.g. 1.0).",
    )
    spacing_grp.add_argument(
        "--auto-spacing", action="store_true", default=False,
        help="Compute target spacing as the median spacing across the dataset "
             "(nnU-Net-style fingerprinting). Ignores --spacing.",
    )
    p.add_argument(
        "--spacing-percentile", type=float, default=50.0, metavar="PCT",
        help="Percentile used by --auto-spacing (default: 50 = median). "
             "Lower values bias toward finer resolution.",
    )

    # ── Shape ────────────────────────────────────────────────────────────────
    p.add_argument(
        "--shape", type=int, nargs=3, metavar=("X", "Y", "Z"), default=None,
        help="Crop / pad to this spatial shape (x y z, SimpleITK order). "
             "Skipped if not provided.",
    )

    # ── Normalization ─────────────────────────────────────────────────────────
    p.add_argument(
        "--normalize", action="store_true", default=False,
        help="Apply intensity normalization after resampling.",
    )
    p.add_argument(
        "--modality", choices=["mri", "ct"], default="mri",
        help="Normalization strategy: 'mri' uses per-image percentile clipping "
             "(default), 'ct' uses HU windowing [-1000, 1000].",
    )

    # ── File selection ────────────────────────────────────────────────────────
    p.add_argument(
        "--pattern", default="**/*",
        help="Glob pattern to select files within --input (default: '**/*').",
    )
    return p


def main() -> None:
    args = build_parser().parse_args()

    if not args.input.exists():
        log.error("Input directory does not exist: %s", args.input)
        sys.exit(1)

    candidates = sorted(args.input.glob(args.pattern))
    image_paths = [p for p in candidates if p.is_file() and is_image(p)]

    if not image_paths:
        log.warning("No image files found under %s with pattern '%s'.", args.input, args.pattern)
        sys.exit(0)

    log.info("Found %d image(s).", len(image_paths))

    # ── Dataset fingerprint (nnU-Net-style) ───────────────────────────────────
    target_spacing = None

    if args.auto_spacing:
        log.info("Computing dataset spacing fingerprint (percentile=%.0f%%) ...",
                 args.spacing_percentile)
        target_spacing = compute_dataset_spacing(image_paths, args.spacing_percentile)
        log.info("  → Target spacing: [%.4f, %.4f, %.4f] mm", *target_spacing)
    elif args.spacing is not None:
        target_spacing = np.array([args.spacing] * 3)
        log.info("Target spacing: %.4f mm isotropic", args.spacing)

    if args.reorient:
        log.info("Orientation: reorient all images to RAS+")
    else:
        log.info("Orientation: skipping (--no-reorient)")

    if args.shape:
        log.info("Shape: crop/pad to %s", args.shape)

    if args.normalize:
        log.info("Normalization: %s", args.modality.upper())

    log.info("─" * 50)

    # ── Per-image processing ──────────────────────────────────────────────────
    for img_path in image_paths:
        relative = img_path.relative_to(args.input)
        out_path = args.output / relative
        out_path.parent.mkdir(parents=True, exist_ok=True)

        log.info("Processing: %s", relative)
        image = load_image(img_path)

        orig_spacing = image.GetSpacing()
        orig_size    = image.GetSize()
        log.info("  Input:   size=%s  spacing=[%.3f, %.3f, %.3f] mm",
                 orig_size, *orig_spacing)

        # Step 1: reorient
        if args.reorient:
            image = reorient_to_ras(image)
            new_orientation = image.GetDirection()
            log.info("  Reoriented to RAS+")

        # Step 2: resample
        if target_spacing is not None:
            image = resample_to_spacing(image, target_spacing)
            log.info("  Resampled: size=%s  spacing=[%.3f, %.3f, %.3f] mm",
                     image.GetSize(), *image.GetSpacing())

        # Step 3: crop / pad
        if args.shape is not None:
            image = crop_or_pad_to_shape(image, args.shape)
            log.info("  Shape:     %s", image.GetSize())

        # Step 4: normalize
        if args.normalize:
            if args.modality == "ct":
                image = normalize_ct(image)
            else:
                image = normalize_intensity(image)
            log.info("  Normalized (%s)", args.modality)

        save_image(image, out_path)
        log.info("  Saved → %s", out_path)

    log.info("─" * 50)
    log.info("Done. Processed %d image(s) → %s", len(image_paths), args.output)


if __name__ == "__main__":
    main()
