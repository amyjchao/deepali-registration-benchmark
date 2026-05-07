#!/usr/bin/env python3
"""Registration CLI.

Runs a specified registration method on a fixed/moving image pair and saves
the warped image and displacement field.

Example
-------
    python scripts/register.py \
        --fixed data/processed/fixed.nii.gz \
        --moving data/processed/moving.nii.gz \
        --method ffd \
        --config configs/ffd.yaml \
        --output results/pair_01/
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml

from data.loaders import load_image
from models.base import RegistrationMethod, RegistrationResult

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# Registry: method name → (module, class)
METHOD_REGISTRY = {
    "ffd":            ("models.ffd_method",            "FFDMethod"),
    "voxelmorph":     ("models.voxelmorph_method",     "VoxelMorphMethod"),
    "voxelmorph_pp":  ("models.voxelmorph_pp_method",  "VoxelMorphPPMethod"),
    "cyclemorph":     ("models.cyclemorph_method",     "CycleMorphMethod"),
    "transmorph":     ("models.transmorph_method",     "TransMorphMethod"),
    "synthmorph":     ("models.synthmorph_method",     "SynthMorphMethod"),
    "deepali_unet":   ("models.deepali_unet_method",   "DeepAliUNetMethod"),
    "svf":            ("models.svf_method",            "SVFMethod"),
}


def load_method(name: str, config_path: Path) -> RegistrationMethod:
    """Instantiate a registration method by name, loading config from YAML."""
    name = name.lower()
    if name not in METHOD_REGISTRY:
        raise ValueError(
            f"Unknown method '{name}'. Available: {list(METHOD_REGISTRY.keys())}"
        )

    module_name, class_name = METHOD_REGISTRY[name]
    import importlib
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name)

    with open(config_path) as f:
        config = yaml.safe_load(f)

    return cls(config)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Register a moving image to a fixed image using a chosen method.",
    )
    p.add_argument("--fixed", required=True, type=Path, help="Fixed (reference) image path.")
    p.add_argument("--moving", required=True, type=Path, help="Moving image path.")
    p.add_argument(
        "--method", "-m",
        required=True,
        choices=list(METHOD_REGISTRY.keys()),
        help="Registration method to use.",
    )
    p.add_argument(
        "--config", "-c",
        type=Path,
        default=None,
        help="YAML config file. Defaults to configs/<method>.yaml.",
    )
    p.add_argument(
        "--output", "-o",
        type=Path,
        default=Path("results"),
        help="Output directory for warped image and displacement field.",
    )
    return p


def main() -> None:
    args = build_parser().parse_args()

    if args.config is None:
        args.config = Path(__file__).resolve().parent.parent / "configs" / f"{args.method}.yaml"

    for p, label in [(args.fixed, "fixed"), (args.moving, "moving"), (args.config, "config")]:
        if not Path(p).exists():
            logger.error("%s file not found: %s", label, p)
            sys.exit(1)

    logger.info("Loading images ...")
    fixed = load_image(args.fixed)
    moving = load_image(args.moving)

    logger.info("Loading method '%s' with config %s ...", args.method, args.config)
    method = load_method(args.method, args.config)

    logger.info("Running registration ...")
    result: RegistrationResult = method.register(fixed, moving)

    logger.info("Saving results to %s ...", args.output)
    result.save(args.output)

    if result.metrics:
        logger.info("Metrics:")
        for k, v in result.metrics.items():
            logger.info("  %s: %.6f", k, v)

    logger.info("Done.")


if __name__ == "__main__":
    main()
