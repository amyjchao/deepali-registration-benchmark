#!/usr/bin/env python3
"""Plot dataset-size ablation learning curves.

Reads best validation LCC from ablation training logs and plots
val LCC vs. dataset size (n=50, 100, 200, 578) for each method.

VoxelMorph / DeepAli / TransMorph use LCC-only val loss (left y-axis).
CycleMorph uses a combined loss (2×LCC + cycle-MSE, right y-axis).

Usage:
    python scripts/plot_ablation.py
    python scripts/plot_ablation.py --out results/figures/ablation_val_lcc.png
"""

import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOG_DIR = Path("results/logs")
OUT_PATH = Path("results/figures/ablation_val_lcc.png")

# LCC-only methods — plotted on left y-axis
LCC_METHODS = {
    "voxelmorph":   {"color": "#1f77b4", "label": "VoxelMorph"},
    "deepali_unet": {"color": "#ff7f0e", "label": "DeepAli U-Net"},
    "transmorph":   {"color": "#d62728", "label": "TransMorph"},
}

# n=578 reuses original (non-ablation) training logs
LCC_FALLBACK = {
    "voxelmorph": LOG_DIR / "ablation_voxelmorph_n578.log",
}

# CycleMorph uses combined loss (2×LCC + cycle-MSE) — plotted on right y-axis
CYCLE_COLOR = "#2ca02c"
# n=578 main training value (log lost; from Section 5.3 of report)
CYCLEMORPH_N578_HARDCODED = -1.1367

SIZES = [50, 100, 200, 578]
LOG_RE = re.compile(r"New best val loss:\s+([-\d.]+)")


def best_val(log_path: Path) -> float | None:
    if not log_path.exists():
        return None
    vals = [float(m.group(1)) for m in LOG_RE.finditer(log_path.read_text())]
    return min(vals) if vals else None


def ablation_log(method: str, n: int) -> Path:
    return LOG_DIR / f"ablation_{method}_n{n}.log"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=OUT_PATH)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax2 = ax1.twinx()

    # --- LCC-only methods (left axis) ---
    for method, meta in LCC_METHODS.items():
        xs, ys = [], []
        for n in SIZES:
            log = ablation_log(method, n)
            if not log.exists() and n == 578:
                log = LCC_FALLBACK.get(method, log)
            val = best_val(log)
            if val is not None:
                xs.append(n)
                ys.append(val)
        if not xs:
            continue
        ax1.plot(xs, ys, marker="o", color=meta["color"],
                 label=meta["label"], linewidth=1.8, markersize=5)

    # --- CycleMorph (right axis, combined loss) ---
    cm_xs, cm_ys = [], []
    for n in SIZES:
        if n == 578:
            cm_xs.append(n)
            cm_ys.append(CYCLEMORPH_N578_HARDCODED)
        else:
            val = best_val(ablation_log("cyclemorph", n))
            if val is not None:
                cm_xs.append(n)
                cm_ys.append(val)

    if cm_xs:
        # dashed line + hollow marker for n=578 (hardcoded, not from log)
        log_xs = [x for x, y in zip(cm_xs, cm_ys) if x != 578]
        log_ys = [y for x, y in zip(cm_xs, cm_ys) if x != 578]
        ax2.plot(log_xs, log_ys, marker="o", color=CYCLE_COLOR,
                 label="CycleMorph (right axis)", linewidth=1.8, markersize=5)
        if 578 in cm_xs:
            idx = cm_xs.index(578)
            ax2.plot([log_xs[-1], 578], [log_ys[-1], cm_ys[idx]],
                     color=CYCLE_COLOR, linewidth=1.8, linestyle="--")
            ax2.scatter([578], [cm_ys[idx]], color=CYCLE_COLOR,
                        marker="o", facecolors="none", s=40, zorder=5)

    ax1.set_xlabel("Training set size (volumes)", fontsize=11)
    ax1.set_ylabel("Best val LCC — VoxelMorph / DeepAli / TransMorph\n(lower = better)",
                   fontsize=10, color="black")
    ax2.set_ylabel("Best val loss — CycleMorph (combined)\n(lower = better)",
                   fontsize=10, color=CYCLE_COLOR)
    ax2.tick_params(axis="y", labelcolor=CYCLE_COLOR)

    ax1.set_title("Dataset size ablation — IXI-T2 (val loss proxy)", fontsize=12)
    ax1.set_xscale("log")
    ax1.set_xticks(SIZES)
    ax1.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax1.grid(True, alpha=0.3)

    # Combined legend from both axes
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=9, loc="lower right")

    plt.tight_layout()
    plt.savefig(args.out, dpi=150)
    plt.close()
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
