#!/usr/bin/env python3
"""Plot hyperparameter sensitivity curves for Stage 5b.

Reads per-condition metrics.csv files written by evaluate.py (via run_hp_sweep.sh)
and produces three figures:

  results/figures/hp_sweep_lambda.png   — DSC & % neg Jac vs λ (FFD, SVF, VoxelMorph)
  results/figures/hp_sweep_lr.png       — DSC & % neg Jac vs LR (VoxelMorph)
  results/figures/hp_sweep_ffd_spacing.png — DSC & % neg Jac vs FFD spacing

Run after: bash scripts/run_hp_sweep.sh phase_d
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
SWEEP_DIR = REPO_ROOT / "results" / "hp_sweep"
FIG_DIR   = REPO_ROOT / "results" / "figures"

# ── Baselines (from ANTs affine + deformable benchmark) ───────────────────────
BASELINES = {
    "FFD":        {"dsc": 0.414, "neg_jac": 0.00},
    "SVF":        {"dsc": 0.387, "neg_jac": 2.09},
    "VoxelMorph": {"dsc": 0.343, "neg_jac": 3.61},
}

COLORS = {
    "FFD":        "#2ca02c",
    "SVF":        "#1f77b4",
    "VoxelMorph": "#d62728",
}

# Baseline λ / LR values (shown as vertical dashed lines)
BASELINE_LAMBDA = {"FFD": 0.0001, "SVF": 0.001, "VoxelMorph": 0.01}
BASELINE_LR     = {"VoxelMorph": 1e-4}


def read_metrics(cond_dir: Path) -> dict | None:
    """Return mean dice_mean and jac_pct_negative from a condition's metrics.csv."""
    csv = cond_dir / "metrics.csv"
    if not csv.exists():
        return None
    try:
        df = pd.read_csv(csv, index_col=0)
        result = {}
        if "dice_mean" in df.columns:
            result["dsc"] = df["dice_mean"].mean()
        if "jac_pct_negative" in df.columns:
            result["neg_jac"] = df["jac_pct_negative"].mean()
        return result if result else None
    except Exception as e:
        print(f"  WARNING: could not read {csv}: {e}", file=sys.stderr)
        return None


def _setup_fig(n_rows=2):
    fig, axes = plt.subplots(n_rows, 1, figsize=(6, 4 * n_rows))
    fig.tight_layout(pad=3.0)
    return fig, axes


# ── Figure 1: λ sensitivity ────────────────────────────────────────────────────
def plot_lambda() -> None:
    lambdas = [0.0001, 0.001, 0.01, 0.1]
    cond_map = {
        "FFD":        [f"ffd_lambda_{v:.4g}" for v in lambdas],
        "SVF":        [f"svf_lambda_{v:.4g}" for v in lambdas],
        "VoxelMorph": [f"voxelmorph_lambda_{v:.4g}" for v in lambdas],
    }

    fig, (ax_dsc, ax_jac) = _setup_fig(2)

    found_any = False
    for method, conds in cond_map.items():
        xs, dscs, jacs = [], [], []
        for lam, cond in zip(lambdas, conds):
            m = read_metrics(SWEEP_DIR / cond)
            if m and "dsc" in m:
                xs.append(lam)
                dscs.append(m["dsc"])
                jacs.append(m.get("neg_jac", np.nan))

        if not xs:
            continue
        found_any = True
        c = COLORS[method]
        ax_dsc.semilogx(xs, dscs, "o-", color=c, label=method)
        ax_jac.semilogx(xs, jacs, "o-", color=c, label=method)
        # baseline vertical line
        bl = BASELINE_LAMBDA[method]
        ax_dsc.axvline(bl, color=c, linestyle=":", alpha=0.5)
        ax_jac.axvline(bl, color=c, linestyle=":", alpha=0.5)

    if not found_any:
        print("  No λ sweep data found — skipping hp_sweep_lambda.png")
        plt.close(fig)
        return

    ax_dsc.set_xlabel("Regularisation weight λ")
    ax_dsc.set_ylabel("Mean DSC ↑")
    ax_dsc.set_title("Sensitivity to Regularisation Weight λ")
    ax_dsc.legend(fontsize=9)
    ax_dsc.grid(True, alpha=0.3)

    ax_jac.set_xlabel("Regularisation weight λ")
    ax_jac.set_ylabel("% Negative Jacobian ↓")
    ax_jac.legend(fontsize=9)
    ax_jac.grid(True, alpha=0.3)

    out = FIG_DIR / "hp_sweep_lambda.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out.relative_to(REPO_ROOT)}")


# ── Figure 2: LR sensitivity (VoxelMorph) ─────────────────────────────────────
def plot_lr() -> None:
    lrs = [1e-5, 5e-5, 1e-4, 5e-4]
    lr_tags = ["1e-5", "5e-5", "1e-4", "5e-4"]
    conds = [f"voxelmorph_lr_{t}" for t in lr_tags]

    fig, (ax_dsc, ax_jac) = _setup_fig(2)
    xs, dscs, jacs = [], [], []
    for lr, cond in zip(lrs, conds):
        m = read_metrics(SWEEP_DIR / cond)
        if m and "dsc" in m:
            xs.append(lr)
            dscs.append(m["dsc"])
            jacs.append(m.get("neg_jac", np.nan))

    if not xs:
        print("  No LR sweep data found — skipping hp_sweep_lr.png")
        plt.close(fig)
        return

    c = COLORS["VoxelMorph"]
    ax_dsc.semilogx(xs, dscs, "o-", color=c, label="VoxelMorph")
    ax_jac.semilogx(xs, jacs, "o-", color=c, label="VoxelMorph")
    for ax in (ax_dsc, ax_jac):
        ax.axvline(BASELINE_LR["VoxelMorph"], color=c, linestyle=":", alpha=0.5,
                   label="baseline LR")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)

    ax_dsc.set_xlabel("Learning rate")
    ax_dsc.set_ylabel("Mean DSC ↑")
    ax_dsc.set_title("VoxelMorph: Sensitivity to Learning Rate")
    ax_jac.set_xlabel("Learning rate")
    ax_jac.set_ylabel("% Negative Jacobian ↓")

    out = FIG_DIR / "hp_sweep_lr.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out.relative_to(REPO_ROOT)}")


# ── Figure 3: FFD spacing sensitivity ─────────────────────────────────────────
def plot_ffd_spacing() -> None:
    spacings = [4, 8, 16, 32]
    conds = [f"ffd_spacing_{s}" for s in spacings]

    fig, (ax_dsc, ax_jac) = _setup_fig(2)
    xs, dscs, jacs = [], [], []
    for sp, cond in zip(spacings, conds):
        m = read_metrics(SWEEP_DIR / cond)
        if m and "dsc" in m:
            xs.append(sp)
            dscs.append(m["dsc"])
            jacs.append(m.get("neg_jac", np.nan))

    if not xs:
        print("  No FFD spacing sweep data found — skipping hp_sweep_ffd_spacing.png")
        plt.close(fig)
        return

    c = COLORS["FFD"]
    ax_dsc.plot(xs, dscs, "o-", color=c, label="FFD")
    ax_jac.plot(xs, jacs, "o-", color=c, label="FFD")
    for ax in (ax_dsc, ax_jac):
        ax.set_xticks(spacings)
        ax.set_xticklabels([f"{s} mm" for s in spacings])
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)

    ax_dsc.set_xlabel("Control-point spacing (single level)")
    ax_dsc.set_ylabel("Mean DSC ↑")
    ax_dsc.set_title("FFD: Sensitivity to Control-Point Spacing")
    ax_jac.set_xlabel("Control-point spacing (single level)")
    ax_jac.set_ylabel("% Negative Jacobian ↓")

    out = FIG_DIR / "hp_sweep_ffd_spacing.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out.relative_to(REPO_ROOT)}")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    if not SWEEP_DIR.exists():
        print(f"Sweep results not found at {SWEEP_DIR}. "
              "Run scripts/run_hp_sweep.sh first.")
        sys.exit(1)

    print("Plotting λ sensitivity...")
    plot_lambda()
    print("Plotting LR sensitivity...")
    plot_lr()
    print("Plotting FFD spacing sensitivity...")
    plot_ffd_spacing()
    print("Done.")


if __name__ == "__main__":
    main()
