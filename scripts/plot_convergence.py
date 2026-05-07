#!/usr/bin/env python3
"""Plot training convergence curves from training log files."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
LOG_RE = re.compile(r"Epoch\s+(\d+)/\d+\s+train=([-\d.]+)\s+val=([-\d.]+)")


def parse_log(path: Path):
    epochs, train_loss, val_loss = [], [], []
    for line in path.read_text().splitlines():
        m = LOG_RE.search(line)
        if m:
            epochs.append(int(m.group(1)))
            train_loss.append(float(m.group(2)))
            val_loss.append(float(m.group(3)))
    return np.array(epochs), np.array(train_loss), np.array(val_loss)


def main():
    out_dir = REPO_ROOT / "results" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- IXI original training ---
    ixi_logs = {
        "VoxelMorph":   REPO_ROOT / "results" / "train_voxelmorph.log",
        "DeepAli U-Net": REPO_ROOT / "results" / "train_deepali_unet.log",
        "CycleMorph":   REPO_ROOT / "results" / "train_cyclemorph.log",
        "TransMorph":   REPO_ROOT / "results" / "train_transmorph.log",
    }

    # --- IXI affine-retrained ---
    affine_logs = {
        "VoxelMorph":   REPO_ROOT / "results" / "logs" / "train_voxelmorph_affine.log",
        "DeepAli U-Net": REPO_ROOT / "results" / "logs" / "train_deepali_unet_affine.log",
        "CycleMorph":   REPO_ROOT / "results" / "logs" / "train_cyclemorph_affine.log",
        "TransMorph":   REPO_ROOT / "results" / "logs" / "train_transmorph_affine.log",
    }

    # --- VerSe training ---
    verse_logs = {
        "VoxelMorph":   REPO_ROOT / "results" / "logs" / "train_voxelmorph_verse.log",
        "DeepAli U-Net": REPO_ROOT / "results" / "logs" / "train_deepali_unet_verse.log",
        "CycleMorph":   REPO_ROOT / "results" / "logs" / "train_cyclemorph_verse.log",
        "TransMorph":   REPO_ROOT / "results" / "logs" / "train_transmorph_verse.log",
    }

    colors = {
        "VoxelMorph": "#1f77b4",
        "DeepAli U-Net": "#ff7f0e",
        "CycleMorph": "#2ca02c",
        "TransMorph": "#d62728",
    }

    # --- Plot 1: IXI original vs affine-retrained (val loss only) ---
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=False)
    axes = axes.flatten()
    fig.suptitle("IXI-T2 Training: Original vs Affine-Retrained (Validation LCC Loss)", fontsize=13)

    for ax, (method, orig_path) in zip(axes, ixi_logs.items()):
        aff_path = affine_logs[method]
        color = colors[method]

        if orig_path.exists():
            ep, _, val = parse_log(orig_path)
            ax.plot(ep, val, color=color, lw=1.5, label="Original")

        if aff_path.exists():
            ep, _, val = parse_log(aff_path)
            ax.plot(ep, val, color=color, lw=1.5, ls="--", label="Affine-retrained")

        ax.set_title(method)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Val LCC Loss")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out = out_dir / "convergence_ixi.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")

    # --- Plot 2: VerSe training ---
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=False)
    axes = axes.flatten()
    fig.suptitle("VerSe2020 Training: Validation LCC Loss", fontsize=13)

    for ax, (method, log_path) in zip(axes, verse_logs.items()):
        color = colors[method]
        if log_path.exists():
            ep, train, val = parse_log(log_path)
            ax.plot(ep, train, color=color, lw=1.5, ls="--", alpha=0.6, label="Train")
            ax.plot(ep, val, color=color, lw=1.5, label="Val")

        ax.set_title(method)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("LCC Loss")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out = out_dir / "convergence_verse.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")

    # --- Plot 3: All IXI methods val loss on one axis ---
    fig, ax = plt.subplots(figsize=(10, 5))
    for method, log_path in ixi_logs.items():
        if log_path.exists():
            ep, _, val = parse_log(log_path)
            ax.plot(ep, val, color=colors[method], lw=1.5, label=method)
    ax.set_title("IXI-T2 Validation Loss — All Methods")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Val LCC Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = out_dir / "convergence_ixi_combined.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
