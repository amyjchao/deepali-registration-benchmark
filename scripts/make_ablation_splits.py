#!/usr/bin/env python3
"""Create nested subset splits of ixi_t2_affine.npy for dataset-size ablation.

Saves data/ablation/ixi_n{N}.npy for N in (50, 100, 200).
The full 578-volume dataset is used as-is; no copy needed.

Subsets are nested: n50 ⊂ n100 ⊂ n200 ⊂ full578.
Same random seed guarantees reproducibility.

Usage:
    python scripts/make_ablation_splits.py
    python scripts/make_ablation_splits.py --src data/ixi_t2_affine.npy --seed 42
"""

import argparse
from pathlib import Path

import numpy as np


SUBSET_SIZES = [50, 100, 200]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, default=Path("data/ixi_t2_affine.npy"))
    p.add_argument("--out-dir", type=Path, default=Path("data/ablation"))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.src} (mmap) ...", flush=True)
    data = np.load(args.src, mmap_mode="r")
    N = len(data)
    print(f"  Full dataset: {N} volumes, shape per volume: {data.shape[1:]}")

    rng = np.random.default_rng(args.seed)
    # Draw max(SUBSET_SIZES) indices; smaller subsets are the first k elements
    max_n = max(SUBSET_SIZES)
    indices = rng.choice(N, size=max_n, replace=False)
    indices.sort()  # keep sorted for cleaner mmap access patterns

    for n in SUBSET_SIZES:
        out_path = args.out_dir / f"ixi_n{n}.npy"
        if out_path.exists():
            print(f"  {out_path} already exists — skipping")
            continue
        subset_idx = indices[:n]
        print(f"  Saving n={n} subset → {out_path} ...", flush=True)
        subset = np.array(data[subset_idx])   # materialise the subset
        np.save(out_path, subset)
        print(f"    Done. Shape: {subset.shape}  ({subset.nbytes / 1e9:.1f} GB)")

    print("\nAll splits ready. Full dataset path (n=578):")
    print(f"  {args.src.resolve()}")
    print("\nRun ablation with:")
    print("  bash scripts/run_ablation.sh")


if __name__ == "__main__":
    main()
