#!/usr/bin/env python3
"""Generate YAML configs for the hyperparameter sensitivity sweep (Stage 5b).

Writes all sweep configs to configs/sweep/<method>_<param>_<value>.yaml.
Each config is a copy of the base config with one field overridden.

Sweep axes
----------
VoxelMorph  λ (loss.regularization.weight):  0.0001, 0.001, 0.01*, 0.1
VoxelMorph  LR (training.lr):                1e-5, 5e-5, 1e-4*, 5e-4
FFD         λ (loss.regularization.weight):  0.0001*, 0.001, 0.01, 0.1
FFD         spacing (model.control_point_spacing):  4, 8, 16, 32 mm (single level)
SVF         λ (loss.regularization.weight):  0.0001, 0.001*, 0.01, 0.1

* marks the baseline value already covered by existing checkpoints.

All VoxelMorph sweep configs cap training.epochs at 100.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_CFG_DIR = REPO_ROOT / "configs"
OUT_DIR = BASE_CFG_DIR / "sweep"


def _set_nested(d: dict, dotkey: str, value) -> None:
    keys = dotkey.split(".")
    for k in keys[:-1]:
        d = d[k]
    d[keys[-1]] = value


def write_sweep(base_file: Path, overrides: dict, condition: str) -> None:
    """Write a sweep config to configs/sweep/<condition>/<method>.yaml.

    run_benchmark.py's --config-dir flag expects the config to be named
    after the method (e.g. ffd.yaml), so each condition gets its own subdir.
    """
    method = base_file.stem  # e.g. "ffd", "svf", "voxelmorph"
    cfg = yaml.safe_load(base_file.read_text())
    for dotkey, val in overrides.items():
        _set_nested(cfg, dotkey, val)
    cond_dir = OUT_DIR / condition
    cond_dir.mkdir(parents=True, exist_ok=True)
    out_path = cond_dir / f"{method}.yaml"
    out_path.write_text(yaml.dump(cfg, default_flow_style=False))
    print(f"  wrote {out_path.relative_to(REPO_ROOT)}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    vm_base = BASE_CFG_DIR / "voxelmorph.yaml"
    ffd_base = BASE_CFG_DIR / "ffd.yaml"
    svf_base = BASE_CFG_DIR / "svf.yaml"

    # ── VoxelMorph λ sweep ────────────────────────────────────────────────
    print("VoxelMorph λ sweep:")
    for lam in [0.0001, 0.001, 0.01, 0.1]:
        tag = f"{lam:.4g}".replace("+", "")
        write_sweep(vm_base,
                    {"loss.regularization.weight": lam, "training.epochs": 100},
                    f"voxelmorph_lambda_{tag}")

    # ── VoxelMorph LR sweep ───────────────────────────────────────────────
    print("VoxelMorph LR sweep:")
    for lr in [1e-5, 5e-5, 1e-4, 5e-4]:
        tag = f"{lr:.0e}".replace("-0", "-").replace("+0", "")
        write_sweep(vm_base,
                    {"training.lr": lr, "training.epochs": 100},
                    f"voxelmorph_lr_{tag}")

    # ── FFD λ sweep ───────────────────────────────────────────────────────
    print("FFD λ sweep:")
    for lam in [0.0001, 0.001, 0.01, 0.1]:
        tag = f"{lam:.4g}".replace("+", "")
        write_sweep(ffd_base,
                    {"loss.regularization.weight": lam},
                    f"ffd_lambda_{tag}")

    # ── FFD spacing sweep (single-level pyramid) ──────────────────────────
    print("FFD spacing sweep:")
    ffd_cfg = yaml.safe_load(ffd_base.read_text())
    for spacing in [4, 8, 16, 32]:
        cfg = copy.deepcopy(ffd_cfg)
        cfg["model"]["control_point_spacing"] = [spacing]
        cfg["pyramid"]["num_levels"] = 1
        cfg["pyramid"]["sigma"] = [1]
        condition = f"ffd_spacing_{spacing}"
        cond_dir = OUT_DIR / condition
        cond_dir.mkdir(parents=True, exist_ok=True)
        out_path = cond_dir / "ffd.yaml"
        out_path.write_text(yaml.dump(cfg, default_flow_style=False))
        print(f"  wrote {out_path.relative_to(REPO_ROOT)}")

    # ── SVF λ sweep ───────────────────────────────────────────────────────
    print("SVF λ sweep:")
    for lam in [0.0001, 0.001, 0.01, 0.1]:
        tag = f"{lam:.4g}".replace("+", "")
        write_sweep(svf_base,
                    {"loss.regularization.weight": lam},
                    f"svf_lambda_{tag}")

    total = len(list(OUT_DIR.glob("*/*.yaml")))
    print(f"\nDone — {total} sweep configs written to {OUT_DIR.relative_to(REPO_ROOT)}/")


if __name__ == "__main__":
    main()
