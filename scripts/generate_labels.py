#!/usr/bin/env python3
"""Generate brain segmentation labels for IXI-T2 volumes using TotalSegmentator.

Processes a deterministic subset of IXI NIfTI volumes and saves combined
16-label brain segmentation maps. Labels correspond to TotalSegmentator's
`brain_structures` task:
  1=brainstem, 2=subarachnoid_space, 3=venous_sinuses, 4=septum_pellucidum,
  5=cerebellum, 6=caudate_nucleus, 7=lentiform_nucleus, 8=insular_cortex,
  9=internal_capsule, 10=ventricle, 11=central_sulcus, 12=frontal_lobe,
  13=parietal_lobe, 14=occipital_lobe, 15=temporal_lobe, 16=thalamus

Example
-------
    python scripts/generate_labels.py \
        --nifti-dir data/ixi_t2_nifti/ \
        --output-dir data/ixi_labels/ \
        --n 100 \
        --device gpu
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Batch brain segmentation via TotalSegmentator.")
    p.add_argument("--nifti-dir", type=Path, default=Path("data/ixi_t2_nifti"),
                   help="Directory containing IXI NIfTI volumes (*.nii.gz).")
    p.add_argument("--output-dir", type=Path, default=Path("data/ixi_labels"),
                   help="Directory to write *_seg.nii.gz label maps.")
    p.add_argument("--n", type=int, default=100,
                   help="Number of volumes to process (deterministic: sorted order). Default: 100.")
    p.add_argument("--device", default="gpu", choices=["gpu", "cpu"],
                   help="Inference device. Default: gpu.")
    p.add_argument("--license", default=None,
                   help="TotalSegmentator academic license key (required for brain_structures task). "
                        "Free for non-commercial use: https://backend.totalsegmentator.com/license-academic/")
    p.add_argument("--skip-existing", action="store_true", default=True,
                   help="Skip volumes that already have a label file (default: True).")
    return p


def main() -> None:
    args = build_parser().parse_args()

    try:
        from totalsegmentator.python_api import totalsegmentator
    except ImportError:
        logger.error("TotalSegmentator not installed. Run: pip install TotalSegmentator")
        sys.exit(1)

    nifti_dir: Path = args.nifti_dir
    output_dir: Path = args.output_dir

    if not nifti_dir.exists():
        logger.error("NIfTI directory not found: %s", nifti_dir)
        sys.exit(1)

    volumes = sorted(nifti_dir.glob("*.nii.gz"))
    if not volumes:
        logger.error("No .nii.gz files found in %s", nifti_dir)
        sys.exit(1)

    subset = volumes[: args.n]
    logger.info("Processing %d / %d volumes → %s", len(subset), len(volumes), output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    done, skipped, failed = 0, 0, 0

    if args.license is None:
        logger.error(
            "The brain_structures task requires a license key.\n"
            "  Free for non-commercial use: https://backend.totalsegmentator.com/license-academic/\n"
            "  Then rerun with: --license <YOUR_KEY>"
        )
        sys.exit(1)

    import nibabel as nib
    import numpy as np
    import tempfile, os

    for i, vol_path in enumerate(subset):
        stem = vol_path.name.replace(".nii.gz", "")
        seg_path = output_dir / f"{stem}_seg.nii.gz"

        if args.skip_existing and seg_path.exists():
            arr = nib.load(str(seg_path)).get_fdata()
            if np.count_nonzero(arr) >= 5000:
                logger.info("[%d/%d] Skip (exists, dense): %s", i + 1, len(subset), stem)
                skipped += 1
                continue
            else:
                logger.info("[%d/%d] Re-processing (sparse seg, %d voxels): %s",
                            i + 1, len(subset), int(np.count_nonzero(arr)), stem)

        logger.info("[%d/%d] Segmenting: %s", i + 1, len(subset), stem)
        tmp_path = None
        try:
            # Normalize intensity to [0, 1000] so TotalSegmentator sees a consistent
            # dynamic range regardless of scanner/protocol, then run on the original
            # full-head NIfTI so brain detection succeeds.
            img = nib.load(str(vol_path))
            arr = img.get_fdata().astype(np.float32)
            p1, p99 = np.percentile(arr[arr > 0], [1, 99])
            arr = np.clip(arr, p1, p99)
            arr = (arr - p1) / (p99 - p1) * 1000.0
            norm_img = nib.Nifti1Image(arr, img.affine, img.header)

            with tempfile.NamedTemporaryFile(suffix=".nii.gz", delete=False) as f:
                tmp_path = f.name
            nib.save(norm_img, tmp_path)

            seg = totalsegmentator(
                input=tmp_path,
                output=None,
                task="brain_structures",
                ml=True,
                device=args.device,
                quiet=True,
                skip_saving=True,
                license_number=args.license,
            )
            os.unlink(tmp_path)
            tmp_path = None
            nib.save(seg, str(seg_path))
            done += 1
        except Exception as exc:
            logger.warning("Failed on %s: %s", stem, exc)
            if tmp_path:
                try: os.unlink(tmp_path)
                except: pass
            failed += 1

    logger.info("Done. Processed=%d  Skipped=%d  Failed=%d", done, skipped, failed)
    logger.info("Label maps written to: %s", output_dir)


if __name__ == "__main__":
    main()
