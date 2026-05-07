#!/usr/bin/env python3
"""Atlas-based label propagation via ANTsPy.

Registers a single well-labeled template subject (IXI085) to all other subjects
using ANTs SyN, then warps the template labels to each subject space.
This gives consistent brain parcellations across subjects regardless of
TotalSegmentator per-subject inconsistency.

Usage
-----
    python scripts/generate_labels_ants.py \
        --nifti-dir data/ixi_t2_nifti/ \
        --template IXI085-Guys-0759-T2 \
        --template-seg data/ixi_labels/IXI085-Guys-0759-T2_seg.nii.gz \
        --output data/ixi_labels_ants/ \
        --subjects-file data/dense_subjects.txt  # optional: restrict subjects
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import ants
import nibabel as nib
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

MIN_LABEL_VOXELS = 5000  # subjects below this threshold skipped as targets


def load_dense_subjects(nifti_dir: Path, labels_dir: Path, min_vox: int):
    """Return list of (stem, nifti_path) for subjects with dense existing labels."""
    results = []
    for nifti in sorted(nifti_dir.glob("*.nii.gz")):
        stem = nifti.stem.replace(".nii", "")  # handle .nii.gz
        seg_path = labels_dir / f"{stem}_seg.nii.gz"
        if not seg_path.exists():
            continue
        arr = nib.load(str(seg_path)).get_fdata()
        if int((arr > 0).sum()) >= min_vox:
            results.append((stem, nifti))
    return results


def register_and_propagate(
    template_img: ants.ANTsImage,
    template_seg: np.ndarray,
    template_seg_affine,
    subject_nifti: Path,
    output_path: Path,
    skip_existing: bool = True,
) -> bool:
    if skip_existing and output_path.exists():
        logger.info("  Skip (exists): %s", output_path.name)
        return True

    subject_img = ants.image_read(str(subject_nifti))

    # Intensity normalize to [0,1] for robust registration
    arr = subject_img.numpy()
    p1, p99 = np.percentile(arr[arr > 0], [1, 99])
    arr_norm = np.clip((arr - p1) / (p99 - p1 + 1e-6), 0, 1).astype(np.float32)
    subject_norm = subject_img.new_image_like(arr_norm)

    t_arr = template_img.numpy()
    tp1, tp99 = np.percentile(t_arr[t_arr > 0], [1, 99])
    t_arr_norm = np.clip((t_arr - tp1) / (tp99 - tp1 + 1e-6), 0, 1).astype(np.float32)
    template_norm = template_img.new_image_like(t_arr_norm)

    # SyN registration: warp template → subject
    reg = ants.registration(
        fixed=subject_norm,
        moving=template_norm,
        type_of_transform="SyN",
        grad_step=0.1,
        flow_sigma=3,
        total_sigma=0,
        syn_metric="CC",
        syn_sampling=4,
        reg_iterations=(40, 20, 10),
        verbose=False,
    )

    # Warp template labels to subject space (nearest-neighbour)
    template_seg_ants = ants.from_numpy(
        template_seg.astype(np.float32),
        origin=template_img.origin,
        spacing=template_img.spacing,
        direction=template_img.direction,
    )
    warped_seg = ants.apply_transforms(
        fixed=subject_img,
        moving=template_seg_ants,
        transformlist=reg["fwdtransforms"],
        interpolator="nearestNeighbor",
    )

    # Save as NIfTI
    warped_arr = warped_seg.numpy().astype(np.int16)
    warped_nib = nib.Nifti1Image(warped_arr, affine=_ants_to_affine(warped_seg))
    nib.save(warped_nib, str(output_path))
    return True


def _ants_to_affine(img: ants.ANTsImage) -> np.ndarray:
    """Reconstruct a NIfTI affine from ANTs image metadata."""
    spacing = np.array(img.spacing)
    origin = np.array(img.origin)
    direction = np.array(img.direction).reshape(3, 3)
    affine = np.eye(4)
    affine[:3, :3] = direction * spacing
    affine[:3, 3] = origin
    return affine


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nifti-dir", type=Path, default=Path("data/ixi_t2_nifti"))
    p.add_argument("--labels-dir", type=Path, default=Path("data/ixi_labels"))
    p.add_argument("--template", type=str, default="IXI085-Guys-0759-T2")
    p.add_argument("--template-seg", type=Path, default=None)
    p.add_argument("--output", type=Path, default=Path("data/ixi_labels_ants"))
    p.add_argument("--skip-existing", action="store_true", default=True)
    args = p.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    # Load template
    template_nifti = args.nifti_dir / f"{args.template}.nii.gz"
    if not template_nifti.exists():
        raise FileNotFoundError(f"Template NIfTI not found: {template_nifti}")

    template_seg_path = args.template_seg or (args.labels_dir / f"{args.template}_seg.nii.gz")
    if not template_seg_path.exists():
        raise FileNotFoundError(f"Template seg not found: {template_seg_path}")

    template_img = ants.image_read(str(template_nifti))
    template_seg_nib = nib.load(str(template_seg_path))
    template_seg_arr = template_seg_nib.get_fdata().astype(np.int16)

    logger.info("Template: %s  seg nonzero=%d  labels=%d",
                args.template, (template_seg_arr > 0).sum(),
                len(np.unique(template_seg_arr)) - 1)

    # Copy template's own labels directly (no registration needed)
    import shutil
    own_out = args.output / f"{args.template}_seg.nii.gz"
    if not own_out.exists():
        shutil.copy(str(template_seg_path), str(own_out))
        logger.info("Copied template labels → %s", own_out.name)

    # Find all dense subjects (excluding template)
    subjects = load_dense_subjects(args.nifti_dir, args.labels_dir, MIN_LABEL_VOXELS)
    subjects = [(s, p) for s, p in subjects if s != args.template]
    logger.info("Found %d target subjects (dense labels, excluding template)", len(subjects))

    done, failed = 0, 0
    for idx, (stem, nifti_path) in enumerate(subjects):
        out_path = args.output / f"{stem}_seg.nii.gz"
        logger.info("[%d/%d] %s", idx + 1, len(subjects), stem)
        t0 = time.perf_counter()
        try:
            register_and_propagate(
                template_img, template_seg_arr, template_seg_nib.affine,
                nifti_path, out_path, skip_existing=args.skip_existing,
            )
            elapsed = time.perf_counter() - t0
            logger.info("  Done in %.1fs", elapsed)
            done += 1
        except Exception as exc:
            logger.error("  FAILED: %s", exc)
            failed += 1

    logger.info("Done. Propagated=%d  Failed=%d  Labels in: %s", done, failed, args.output)


if __name__ == "__main__":
    main()
