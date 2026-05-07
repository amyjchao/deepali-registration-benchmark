#!/usr/bin/env python3
"""Plot dataset-size learning curves from ablation benchmark results."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = REPO_ROOT / "results" / "benchmark_ablation"
OUT_DIR = REPO_ROOT / "results" / "figures"

METHODS = {
    "voxelmorph":   ("VoxelMorph",    "#1f77b4"),
    "deepali_unet": ("DeepAli U-Net", "#ff7f0e"),
    "transmorph":   ("TransMorph",    "#d62728"),
    "cyclemorph":   ("CycleMorph",    "#2ca02c"),
}
SIZES = [50, 100, 200, 578]


def load_dice(method: str, n: int) -> float | None:
    csv = BENCH_DIR / f"{method}_n{n}" / method / f"{method}_metrics.csv"
    if not csv.exists():
        return None
    df = pd.read_csv(csv, index_col=0)
    return float(df["dice_mean"].mean())


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # --- Collect data ---
    data: dict[str, list[tuple[int, float]]] = {m: [] for m in METHODS}
    for method in METHODS:
        for n in SIZES:
            dice = load_dice(method, n)
            if dice is not None:
                data[method].append((n, dice))
            else:
                print(f"  Missing: {method} n={n}")

    # --- Plot ---
    fig, ax = plt.subplots(figsize=(8, 5))

    for method, (label, color) in METHODS.items():
        pts = data[method]
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.plot(xs, ys, marker="o", color=color, lw=2, label=label)
        for x, y in pts:
            ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                        xytext=(0, 6), ha="center", fontsize=8, color=color)

    ax.set_xscale("log")
    ax.set_xticks(SIZES)
    ax.set_xticklabels([str(n) for n in SIZES])
    ax.set_xlabel("Training set size (volumes)", fontsize=11)
    ax.set_ylabel("Mean Dice (IXI-T2, 50 pairs)", fontsize=11)
    ax.set_title("Dataset Size vs Registration Performance", fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out = OUT_DIR / "ablation_learning_curves.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")

    # --- Print table ---
    rows = []
    for method, (label, _) in METHODS.items():
        row = {"Method": label}
        for n in SIZES:
            dice = load_dice(method, n)
            row[f"n={n}"] = f"{dice:.4f}" if dice is not None else "—"
        rows.append(row)
    df = pd.DataFrame(rows).set_index("Method")
    print("\nDataset-size ablation (mean Dice):")
    print(df.to_string())

    csv_out = REPO_ROOT / "results" / "ablation_learning_curves.csv"
    df.to_csv(csv_out)
    print(f"\nSaved: {csv_out}")


if __name__ == "__main__":
    main()
