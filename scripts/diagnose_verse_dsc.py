#!/usr/bin/env python3
"""Diagnose VerSe2020 DSC by analysing per-label and per-pair performance.

Loads warped_seg / fixed_seg pairs from a benchmark output directory and
prints:
  1. Label coverage table — which vertebra IDs appear in how many subjects
  2. Per-label mean DSC across all pairs that share that label
  3. Per-pair DSC breakdown (to identify which pairs drag the average down)

Usage:
    python scripts/diagnose_verse_dsc.py
    python scripts/diagnose_verse_dsc.py --method cyclemorph
    python scripts/diagnose_verse_dsc.py --bench-dir /media/volume/SOFA/pinn_deepali/results/benchmark_verse_final_dl
"""

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk

BENCH_DIR = Path("/media/volume/SOFA/pinn_deepali/results/benchmark_verse_final_dl")
LABELS_DIR = Path("data/verse/verse_labels")

VERTEBRA_NAMES = {
    1: "C1", 2: "C2", 3: "C3", 4: "C4", 5: "C5", 6: "C6", 7: "C7",
    8: "T1", 9: "T2", 10: "T3", 11: "T4", 12: "T5", 13: "T6", 14: "T7",
    15: "T8", 16: "T9", 17: "T10", 18: "T11", 19: "T12",
    20: "L1", 21: "L2", 22: "L3", 23: "L4", 24: "L5", 25: "L6",
}


def dice(pred: np.ndarray, gt: np.ndarray, label: int) -> float:
    p = pred == label
    g = gt == label
    denom = p.sum() + g.sum()
    if denom == 0:
        return float("nan")
    return 2 * (p & g).sum() / denom


def load_seg(path: Path) -> np.ndarray:
    return sitk.GetArrayFromImage(sitk.ReadImage(str(path))).astype(np.int32)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--method", default="voxelmorph")
    p.add_argument("--bench-dir", type=Path, default=BENCH_DIR)
    args = p.parse_args()

    method_dir = args.bench_dir / args.method
    if not method_dir.exists():
        print(f"ERROR: {method_dir} not found")
        return

    pairs = sorted(method_dir.iterdir())
    print(f"Method: {args.method}  |  Pairs found: {len(pairs)}\n")

    # --- 1. Label coverage across all subjects ---
    print("=== Label coverage in verse_labels/ ===")
    label_subject_count: dict[int, int] = {}
    if LABELS_DIR.exists():
        for seg_path in sorted(LABELS_DIR.glob("*_seg.nii.gz")):
            seg = load_seg(seg_path)
            for lbl in np.unique(seg):
                if lbl > 0:
                    label_subject_count[int(lbl)] = label_subject_count.get(int(lbl), 0) + 1
        print(f"{'Label':>6}  {'Name':>5}  {'Subjects':>8}")
        print("-" * 24)
        for lbl in sorted(label_subject_count):
            name = VERTEBRA_NAMES.get(lbl, f"L{lbl}")
            print(f"{lbl:>6}  {name:>5}  {label_subject_count[lbl]:>8}")
    else:
        print(f"  {LABELS_DIR} not found — skipping coverage table")

    # --- 2. Per-label DSC across benchmark pairs ---
    print(f"\n=== Per-label DSC ({args.method}) ===")
    label_dices: dict[int, list[float]] = {}
    pair_dices: list[tuple[str, float, int]] = []

    for pair_dir in pairs:
        ws = pair_dir / "warped_seg.nii.gz"
        fs = pair_dir / "fixed_seg.nii.gz"
        if not (ws.exists() and fs.exists()):
            continue

        warped = load_seg(ws)
        fixed  = load_seg(fs)

        shared_labels = sorted(set(np.unique(fixed)) & set(np.unique(warped)) - {0})
        if not shared_labels:
            pair_dices.append((pair_dir.name, 0.0, 0))
            continue

        pair_label_dices = []
        for lbl in shared_labels:
            d = dice(warped, fixed, lbl)
            if not np.isnan(d):
                label_dices.setdefault(lbl, []).append(d)
                pair_label_dices.append(d)

        mean_dice = float(np.mean(pair_label_dices)) if pair_label_dices else 0.0
        pair_dices.append((pair_dir.name, mean_dice, len(shared_labels)))

    # Per-label summary
    print(f"{'Label':>6}  {'Name':>5}  {'Mean DSC':>9}  {'N pairs':>7}")
    print("-" * 32)
    for lbl in sorted(label_dices):
        name = VERTEBRA_NAMES.get(lbl, f"L{lbl}")
        vals = label_dices[lbl]
        print(f"{lbl:>6}  {name:>5}  {np.mean(vals):>9.3f}  {len(vals):>7}")

    # --- 3. Per-pair summary ---
    print(f"\n=== Per-pair DSC ({args.method}) ===")
    print(f"{'Pair':>12}  {'Mean DSC':>9}  {'Shared labels':>13}")
    print("-" * 38)
    for name, d, n in sorted(pair_dices, key=lambda x: x[1]):
        print(f"{name:>12}  {d:>9.3f}  {n:>13}")

    valid = [(d, n) for _, d, n in pair_dices if n > 0]
    if valid:
        overall = np.mean([d for d, _ in valid])
        print(f"\nOverall mean DSC (pairs with shared labels): {overall:.3f}")
        print(f"Pairs with 0 shared labels: {sum(1 for _, d, n in pair_dices if n == 0)}/{len(pair_dices)}")


if __name__ == "__main__":
    main()
