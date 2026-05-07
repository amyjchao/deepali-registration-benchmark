#!/usr/bin/env python3
"""Affinely align all IXI-T2 volumes to a common reference using ANTsPy.

Registers every NIfTI in --nifti-dir to the reference template (ANTs Affine),
warps the image into the reference space, and saves the full aligned dataset as
a single (N, 1, D, H, W) float32 .npy file ready for train.py.

Usage
-----
    python scripts/affine_align_dataset.py \
        --nifti-dir data/ixi_t2_nifti/ \
        --reference IXI085-Guys-0759-T2 \
        --output data/ixi_t2_affine.npy \
        --workers 8

This is a one-time preprocessing step (~2–4 hours on 8 CPU cores).
Output file is the same format as ixi_t2.npy and is a drop-in replacement
for --data in train.py.
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import time
from pathlib import Path

import ants
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


VOL_SIZE = (160, 160, 160)  # target shape after ANTs alignment (matches ixi_t2.npy)


def _align_one(args: tuple) -> tuple[int, np.ndarray | None, str]:
    """Worker: register one volume to the reference. Returns (index, array, stem)."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    import SimpleITK as sitk
    from data.preprocessing import resample_to_spacing, crop_or_pad_to_shape, normalize_intensity

    idx, nifti_path, ref_path = args
    try:
        moving = ants.image_read(str(nifti_path))
        fixed  = ants.image_read(str(ref_path))
        reg = ants.registration(
            fixed=fixed,
            moving=moving,
            type_of_transform="Affine",
            reg_iterations=(200, 100, 50),
            aff_metric="mattes",
            verbose=False,
        )
        warped_ants = ants.apply_transforms(
            fixed=fixed,
            moving=moving,
            transformlist=reg["fwdtransforms"],
            interpolator="linear",
        )

        # Convert to SimpleITK and apply the same preprocessing as run_benchmark.py
        # so the output shape (160³) and normalisation match ixi_t2.npy exactly.
        arr_raw = warped_ants.numpy().astype(np.float32)  # (D, H, W)
        spacing = list(warped_ants.spacing)               # (x, y, z)
        sitk_img = sitk.GetImageFromArray(arr_raw)
        sitk_img.SetSpacing(spacing)

        sitk_img = resample_to_spacing(sitk_img, 1.0, interpolator=sitk.sitkLinear)
        sitk_img = crop_or_pad_to_shape(sitk_img, VOL_SIZE)
        sitk_img = normalize_intensity(sitk_img)

        arr = sitk.GetArrayFromImage(sitk_img).astype(np.float32)
        arr = np.clip(arr, 0.0, 1.0)
        stem = Path(nifti_path).name.replace(".nii.gz", "").replace(".nii", "")
        return idx, arr, stem
    except Exception as e:
        stem = Path(nifti_path).name
        logger.warning("FAILED %s: %s", stem, e)
        return idx, None, stem


def main() -> None:
    p = argparse.ArgumentParser(
        description="Affinely align IXI-T2 NIfTI volumes to a reference template.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--nifti-dir",  type=Path, required=True,
                   help="Directory of preprocessed NIfTI files.")
    p.add_argument("--reference",  type=str, default="IXI085-Guys-0759-T2",
                   help="Reference subject stem (must exist in --nifti-dir).")
    p.add_argument("--output",     type=Path, default=Path("data/ixi_t2_affine.npy"),
                   help="Output .npy file path.")
    p.add_argument("--workers",    type=int, default=8,
                   help="Number of parallel ANTs registration workers.")
    p.add_argument("--dry-run",    action="store_true",
                   help="Process only first 5 volumes (for testing).")
    args = p.parse_args()

    # --- Find reference file ---
    ref_candidates = list(args.nifti_dir.glob(f"{args.reference}*.nii.gz"))
    if not ref_candidates:
        ref_candidates = list(args.nifti_dir.glob(f"{args.reference}*.nii"))
    if not ref_candidates:
        raise FileNotFoundError(
            f"Reference '{args.reference}' not found in {args.nifti_dir}"
        )
    ref_path = ref_candidates[0]
    logger.info("Reference: %s", ref_path)

    vol_shape = VOL_SIZE
    logger.info("Output volume shape (post-preprocessing): %s", vol_shape)

    # --- Collect all NIfTI files ---
    nifti_files = sorted(
        list(args.nifti_dir.glob("*.nii.gz")) + list(args.nifti_dir.glob("*.nii"))
    )
    if args.dry_run:
        nifti_files = nifti_files[:5]
        logger.info("Dry run: processing %d files", len(nifti_files))
    else:
        logger.info("Found %d NIfTI files", len(nifti_files))

    N = len(nifti_files)
    tasks = [(i, str(f), str(ref_path)) for i, f in enumerate(nifti_files)]

    # --- Allocate output array ---
    out = np.zeros((N, 1, *vol_shape), dtype=np.float32)
    stems: list[str] = [""] * N
    failed: list[str] = []

    # --- Run in parallel ---
    t_start = time.time()
    n_done = 0
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=args.workers) as pool:
        for idx, arr, stem in pool.imap_unordered(_align_one, tasks):
            n_done += 1
            if arr is None:
                failed.append(stem)
                # Leave as zeros; will be noted in log
            else:
                out[idx, 0] = arr
                stems[idx] = stem
            elapsed = time.time() - t_start
            rate = n_done / elapsed
            eta = (N - n_done) / rate if rate > 0 else 0
            logger.info(
                "[%d/%d] %s  (%.1f/min, ETA %.0fs)",
                n_done, N, stem, rate * 60, eta,
            )

    # --- Save ---
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, out)
    logger.info("Saved %s  shape=%s  dtype=%s", args.output, out.shape, out.dtype)

    stems_path = args.output.with_suffix(".txt")
    with open(stems_path, "w") as f:
        f.write("\n".join(stems))
    logger.info("Subject order saved to %s", stems_path)

    if failed:
        logger.warning("%d subjects FAILED: %s", len(failed), failed)
    else:
        logger.info("All %d subjects aligned successfully.", N)

    logger.info(
        "Total time: %.1f min. Run training with:\n"
        "  python scripts/train.py --method voxelmorph --data %s "
        "--output results/checkpoints/voxelmorph_affine/",
        (time.time() - t_start) / 60,
        args.output,
    )


if __name__ == "__main__":
    main()
