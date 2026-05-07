#!/usr/bin/env python3
"""Evaluation CLI.

Computes registration metrics (Dice, TRE, Jacobian det) for results saved
under a results directory and prints / saves a summary table.

Expected directory structure
----------------------------
    results/
        <case_id>/
            warped.nii.gz
            displacement_field.nii.gz
            fixed_seg.nii.gz        (optional – for Dice)
            warped_seg.nii.gz       (optional – for Dice)
            landmarks_fixed.csv     (optional – for TRE, columns: x,y,z)
            landmarks_moving.csv    (optional – for TRE, columns: x,y,z)

Example
-------
    python scripts/evaluate.py --results results/ --output results/metrics.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import SimpleITK as sitk

from data.loaders import load_image, load_segmentation
from metrics.registration_metrics import dice, jacobian_det, mean_dice, mutual_information, tre

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def evaluate_case(case_dir: Path) -> Dict[str, float]:
    """Compute all available metrics for a single registration result case."""
    metrics: Dict[str, float] = {}

    warped_path = case_dir / "warped.nii.gz"
    fixed_path = case_dir / "fixed.nii.gz"
    disp_path = case_dir / "displacement_field.nii.gz"
    fixed_seg_path = case_dir / "fixed_seg.nii.gz"
    warped_seg_path = case_dir / "warped_seg.nii.gz"
    lm_fixed_path = case_dir / "landmarks_fixed.csv"
    lm_moving_path = case_dir / "landmarks_moving.csv"

    # ---- Jacobian determinant (requires displacement field) ----
    if disp_path.exists():
        try:
            disp = sitk.ReadImage(str(disp_path))
            jac = jacobian_det(disp)
            metrics["jac_mean"] = jac["mean"]
            metrics["jac_std"] = jac["std"]
            metrics["jac_min"] = jac["min"]
            metrics["jac_max"] = jac["max"]
            metrics["jac_pct_negative"] = jac["pct_negative"]
        except Exception as exc:
            logger.warning("Jacobian computation failed for %s: %s", case_dir.name, exc)
    else:
        logger.debug("No displacement field found in %s – skipping Jacobian.", case_dir.name)

    # ---- Dice (requires both segmentations) ----
    if fixed_seg_path.exists() and warped_seg_path.exists():
        try:
            seg_fixed = load_segmentation(fixed_seg_path)
            seg_warped = load_segmentation(warped_seg_path)
            metrics["dice_mean"] = mean_dice(seg_fixed, seg_warped)
            per_label = dice(seg_fixed, seg_warped)
            for label, score in per_label.items():
                metrics[f"dice_label_{label}"] = score
        except Exception as exc:
            logger.warning("Dice computation failed for %s: %s", case_dir.name, exc)
    else:
        logger.debug("Segmentation files not found in %s – skipping Dice.", case_dir.name)

    # ---- Mutual information (requires fixed + warped images) ----
    if fixed_path.exists() and warped_path.exists():
        try:
            fixed_img = load_image(fixed_path)
            warped_img = load_image(warped_path)
            metrics["mi"] = mutual_information(fixed_img, warped_img)
        except Exception as exc:
            logger.warning("MI computation failed for %s: %s", case_dir.name, exc)

    # ---- TRE (requires both landmark files and displacement field) ----
    if lm_fixed_path.exists() and lm_moving_path.exists() and disp_path.exists():
        try:
            import pandas as pd_inner

            lm_fixed = pd_inner.read_csv(lm_fixed_path).values
            lm_moving = pd_inner.read_csv(lm_moving_path).values
            disp = sitk.ReadImage(str(disp_path))
            metrics["tre_mm"] = tre(lm_fixed, lm_moving, disp)
        except Exception as exc:
            logger.warning("TRE computation failed for %s: %s", case_dir.name, exc)
    else:
        logger.debug("Landmark files not found in %s – skipping TRE.", case_dir.name)

    return metrics


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Evaluate registration results and collect a metrics table.",
    )
    p.add_argument(
        "--results", "-r",
        required=True,
        type=Path,
        help="Root results directory. Each sub-directory is treated as one case.",
    )
    p.add_argument(
        "--output", "-o",
        type=Path,
        default=None,
        help="CSV path to save the metrics table. Prints to stdout if not provided.",
    )
    p.add_argument(
        "--format",
        choices=["csv", "markdown"],
        default="csv",
        help="Output format (default: csv).",
    )
    return p


def main() -> None:
    args = build_parser().parse_args()

    results_dir: Path = args.results
    if not results_dir.exists():
        logger.error("Results directory does not exist: %s", results_dir)
        sys.exit(1)

    case_dirs = sorted([d for d in results_dir.iterdir() if d.is_dir()])
    if not case_dirs:
        logger.warning("No sub-directories found in %s.", results_dir)
        sys.exit(0)

    rows = []
    for case_dir in case_dirs:
        logger.info("Evaluating case: %s", case_dir.name)
        metrics = evaluate_case(case_dir)
        if metrics:
            rows.append({"case": case_dir.name, **metrics})
        else:
            logger.warning("No metrics computed for %s.", case_dir.name)

    if not rows:
        logger.warning("No metrics could be computed. Check that result files exist.")
        sys.exit(0)

    df = pd.DataFrame(rows).set_index("case")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.format == "csv":
            df.to_csv(args.output)
        else:
            df.to_markdown(args.output)
        logger.info("Metrics table saved to %s", args.output)

    # Always print to stdout
    if args.format == "markdown":
        print(df.to_markdown())
    else:
        print(df.to_string())


if __name__ == "__main__":
    main()
