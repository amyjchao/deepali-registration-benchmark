#!/usr/bin/env python3
"""Wilcoxon signed-rank tests comparing registration methods on IXI-T2 benchmark.

Paired t-test assumes normality; Wilcoxon signed-rank is the non-parametric
alternative recommended for small samples (n=50 pairs).

Tests performed (affine + deformable condition, 50 pairs):
  - SVF vs FFD
  - Best DL (CycleMorph) vs best classical (FFD)
  - VoxelMorph++ vs VoxelMorph
  - TransMorph vs VoxelMorph
  - CycleMorph vs SVF
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results" / "benchmark_affine"
OUT_DIR = REPO_ROOT / "results"


def load_dice(method: str, results_dir: Path) -> np.ndarray:
    csv = results_dir / method / f"{method}_metrics.csv"
    if not csv.exists():
        # Try evaluating on the fly
        import subprocess
        tmp = Path(f"/tmp/stats_{method}.csv")
        subprocess.run(
            ["python", "scripts/evaluate.py",
             "--results", str(results_dir / method),
             "--output", str(tmp), "--format", "csv"],
            capture_output=True, cwd=str(REPO_ROOT)
        )
        df = pd.read_csv(tmp, index_col=0)
    else:
        df = pd.read_csv(csv, index_col=0)
    return df["dice_mean"].values


def run_test(name_a: str, dice_a: np.ndarray, name_b: str, dice_b: np.ndarray) -> dict:
    n = min(len(dice_a), len(dice_b))
    a, b = dice_a[:n], dice_b[:n]
    diff = a - b

    # Wilcoxon signed-rank test (non-parametric; no normality assumption)
    # zero_method='wilcox' drops zero differences; alternative='two-sided'
    w_stat, w_pval = stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided")

    # Shapiro-Wilk normality test on the differences (to show whether t-test would even be valid)
    _, sw_pval = stats.shapiro(diff)

    return {
        "comparison": f"{name_a} vs {name_b}",
        "mean_A": round(float(np.mean(a)), 4),
        "mean_B": round(float(np.mean(b)), 4),
        "mean_diff": round(float(np.mean(diff)), 4),
        "W_stat": round(float(w_stat), 1),
        "p_value": float(w_pval),
        "significant (p<0.05)": w_pval < 0.05,
        "shapiro_p (normality)": round(float(sw_pval), 4),
        "normal?": sw_pval >= 0.05,
    }


def main():
    results_dir = RESULTS_DIR
    print(f"Loading results from: {results_dir}\n")

    methods = ["ffd", "svf", "voxelmorph", "voxelmorph_pp", "cyclemorph",
               "deepali_unet", "transmorph", "synthmorph"]

    dice_scores = {}
    for m in methods:
        try:
            dice_scores[m] = load_dice(m, results_dir)
            print(f"  {m}: n={len(dice_scores[m])}, mean={np.mean(dice_scores[m]):.4f}")
        except Exception as e:
            print(f"  {m}: SKIP ({e})")

    print()
    rows = []

    # Primary comparison: SVF vs FFD
    if "svf" in dice_scores and "ffd" in dice_scores:
        rows.append(run_test("SVF", dice_scores["svf"], "FFD", dice_scores["ffd"]))

    # Best DL vs best classical (under affine+deformable)
    if "cyclemorph" in dice_scores and "ffd" in dice_scores:
        rows.append(run_test("CycleMorph", dice_scores["cyclemorph"], "FFD", dice_scores["ffd"]))

    # VoxelMorph++ vs VoxelMorph
    if "voxelmorph_pp" in dice_scores and "voxelmorph" in dice_scores:
        rows.append(run_test("VoxelMorph++", dice_scores["voxelmorph_pp"],
                             "VoxelMorph", dice_scores["voxelmorph"]))

    # TransMorph vs VoxelMorph
    if "transmorph" in dice_scores and "voxelmorph" in dice_scores:
        rows.append(run_test("TransMorph", dice_scores["transmorph"],
                             "VoxelMorph", dice_scores["voxelmorph"]))

    # SVF vs best DL
    if "svf" in dice_scores and "cyclemorph" in dice_scores:
        rows.append(run_test("CycleMorph", dice_scores["cyclemorph"],
                             "SVF", dice_scores["svf"]))

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    print()

    out = OUT_DIR / "statistical_tests.csv"
    df.to_csv(out, index=False)
    print(f"Saved: {out}")

    print("\nMarkdown:")
    cols = ["comparison", "mean_A", "mean_B", "mean_diff", "W_stat", "p_value",
            "significant (p<0.05)", "shapiro_p (normality)", "normal?"]
    print(df[cols].to_markdown(index=False))


if __name__ == "__main__":
    main()
