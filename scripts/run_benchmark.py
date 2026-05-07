#!/usr/bin/env python3
"""Batch benchmark driver.

For every (method, test pair) combination:
  1. Load fixed + moving NIfTI images and their segmentation label maps.
  2. Run registration → warped image + displacement field.
  3. Warp moving segmentation through displacement field (nearest-neighbour).
  4. Save all outputs under results/benchmark/<method>/<pair_id>/.

The output structure is compatible with scripts/evaluate.py.

Example
-------
    # Run all trained methods on 50 random test pairs:
    python scripts/run_benchmark.py \
        --methods ffd svf voxelmorph deepali_unet \
        --pairs 50 \
        --nifti-dir data/ixi_t2_nifti/ \
        --labels-dir data/ixi_labels/ \
        --output results/benchmark/

    # Smoke test (2 pairs, 2 methods):
    python scripts/run_benchmark.py \
        --methods ffd voxelmorph \
        --pairs 2 \
        --nifti-dir data/ixi_t2_nifti/ \
        --labels-dir data/ixi_labels/ \
        --output results/benchmark_test/
"""

from __future__ import annotations

import argparse
import importlib
import logging
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import SimpleITK as sitk
import yaml

from data.loaders import load_image, load_segmentation
from data.preprocessing import resample_to_spacing, crop_or_pad_to_shape, normalize_intensity

VOL_SIZE = (160, 160, 160)  # (x, y, z) — SimpleITK convention; override with --vol-size


_CANONICAL_ORIGIN = [0.0, 0.0, 0.0]


def preprocess_image(image: sitk.Image, vol_size=VOL_SIZE) -> sitk.Image:
    image = resample_to_spacing(image, 1.0, interpolator=sitk.sitkLinear)
    image = crop_or_pad_to_shape(image, vol_size)
    image = normalize_intensity(image)
    image.SetOrigin(_CANONICAL_ORIGIN)
    return image


def preprocess_seg(seg: sitk.Image, vol_size=VOL_SIZE) -> sitk.Image:
    seg = resample_to_spacing(seg, 1.0, interpolator=sitk.sitkNearestNeighbor)
    seg = crop_or_pad_to_shape(seg, vol_size)
    seg.SetOrigin(_CANONICAL_ORIGIN)
    return seg


def _sitk_to_ants(img: sitk.Image):
    """Convert SimpleITK image to ANTs image (float32)."""
    import ants
    arr = sitk.GetArrayFromImage(img).astype(np.float32)  # (D, H, W)
    spacing = list(img.GetSpacing())                       # (x, y, z)
    origin  = list(img.GetOrigin())
    direction = np.array(img.GetDirection()).reshape(3, 3).T.flatten().tolist()
    return ants.from_numpy(arr, origin=origin, spacing=spacing, direction=np.array(direction).reshape(3,3))


def _ants_to_sitk(ants_img, reference: sitk.Image) -> sitk.Image:
    """Convert ANTs image back to SimpleITK, copying metadata from reference."""
    arr = ants_img.numpy()
    out = sitk.GetImageFromArray(arr)
    out.CopyInformation(reference)
    return out


def affine_prealign(
    fixed: sitk.Image,
    moving: sitk.Image,
    moving_seg: sitk.Image,
) -> Tuple[sitk.Image, sitk.Image]:
    """Affinely align moving (and its seg) to fixed using ANTs.

    Returns (moving_aligned, moving_seg_aligned) both in the fixed image space,
    with the same metadata as `fixed`.
    """
    import ants

    fixed_ants  = _sitk_to_ants(fixed)
    moving_ants = _sitk_to_ants(moving)

    reg = ants.registration(
        fixed=fixed_ants,
        moving=moving_ants,
        type_of_transform="Affine",
        reg_iterations=(200, 100, 50),
        grad_step=0.1,
        verbose=False,
    )

    moving_aligned_ants = reg["warpedmovout"]

    # Apply the same affine to the segmentation (nearest-neighbour).
    # The seg file has wrong direction metadata (artifact from label generation) but its
    # voxel data is correctly aligned to the moving image grid. Copy moving's physical
    # metadata onto the seg so ANTs applies the transform in the correct physical space.
    seg_corrected = sitk.GetImageFromArray(sitk.GetArrayFromImage(moving_seg))
    seg_corrected.CopyInformation(moving)
    seg_corrected = sitk.Cast(seg_corrected, moving_seg.GetPixelID())
    seg_ants = _sitk_to_ants(seg_corrected)
    seg_aligned_ants = ants.apply_transforms(
        fixed=fixed_ants,
        moving=seg_ants,
        transformlist=reg["fwdtransforms"],
        interpolator="nearestNeighbor",
    )

    moving_aligned  = _ants_to_sitk(moving_aligned_ants, fixed)
    moving_seg_aligned = _ants_to_sitk(seg_aligned_ants, fixed)
    moving_seg_aligned = sitk.Cast(moving_seg_aligned, moving_seg.GetPixelID())

    return moving_aligned, moving_seg_aligned

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent

METHOD_REGISTRY = {
    "ffd":           ("models.ffd_method",           "FFDMethod"),
    "svf":           ("models.svf_method",            "SVFMethod"),
    "svffd":         ("models.svffd_method",          "SVFFDMethod"),
    "ants_syn":      ("models.ants_syn_method",       "ANTsSyNMethod"),
    "voxelmorph":    ("models.voxelmorph_method",     "VoxelMorphMethod"),
    "voxelmorph_pp": ("models.voxelmorph_pp_method",  "VoxelMorphPPMethod"),
    "deepali_unet":  ("models.deepali_unet_method",   "DeepAliUNetMethod"),
    "cyclemorph":    ("models.cyclemorph_method",     "CycleMorphMethod"),
    "transmorph":    ("models.transmorph_method",     "TransMorphMethod"),
    "synthmorph":    ("models.synthmorph_method",     "SynthMorphMethod"),
}


def load_method(name: str, checkpoint_suffix: str = "", config_dir: Optional[Path] = None):
    """Instantiate a registration method from its name, loading YAML config.

    checkpoint_suffix: appended to the checkpoint directory name, e.g. "_affine"
    loads from results/checkpoints/<name>_affine/<name>_best.pth.
    config_dir: directory to load configs from (default: REPO_ROOT/configs).
    """
    name = name.lower()
    if name not in METHOD_REGISTRY:
        raise ValueError(f"Unknown method '{name}'. Available: {list(METHOD_REGISTRY)}")
    module_name, class_name = METHOD_REGISTRY[name]
    cls = getattr(importlib.import_module(module_name), class_name)
    cfg_dir = Path(config_dir) if config_dir else REPO_ROOT / "configs"
    config_path = cfg_dir / f"{name}.yaml"

    # Learning-based methods: inject checkpoint path into config
    ckpt_dir = f"{name}{checkpoint_suffix}"
    checkpoint_path = REPO_ROOT / "results" / "checkpoints" / ckpt_dir / f"{name}_best.pth"
    with open(config_path) as f:
        config = yaml.safe_load(f)
    if checkpoint_path.exists():
        config.setdefault("training", {})["checkpoint"] = str(checkpoint_path)

    return cls(config)


def warp_segmentation(
    moving_seg: sitk.Image,
    displacement_field: sitk.Image,
    reference: sitk.Image,
) -> sitk.Image:
    """Apply a dense displacement field to a label map in voxel space (nearest-neighbour).

    Works entirely in voxel coordinates so physical-space origin differences between
    subjects are irrelevant.  The displacement field must be in voxel units (one
    vector per output voxel pointing back to the source location in moving space),
    which is the convention used by all models in this codebase.
    """
    from scipy.ndimage import map_coordinates

    # disp: (D, H, W, 3)  — channels are (dx, dy, dz) in (x, y, z) / (W, H, D) order
    disp = sitk.GetArrayFromImage(displacement_field).astype(np.float64)
    seg = sitk.GetArrayFromImage(moving_seg)          # (D, H, W)

    D, H, W = seg.shape
    iz, iy, ix = np.mgrid[0:D, 0:H, 0:W]

    # SimpleITK stores vector components in (x, y, z) order → remap to (z, y, x)
    coords = np.array([
        iz + disp[..., 2],   # z
        iy + disp[..., 1],   # y
        ix + disp[..., 0],   # x
    ])

    warped_arr = map_coordinates(seg.astype(np.float32), coords,
                                 order=0, mode='constant', cval=0).astype(seg.dtype)

    warped = sitk.GetImageFromArray(warped_arr)
    warped.CopyInformation(reference)
    return warped


def sample_pairs(
    volumes: List[Path],
    labels: List[Path],
    n_pairs: int,
    seed: int,
    min_label_voxels: int = 5000,
    require_shared_labels: bool = False,
) -> List[Tuple[Path, Path, Path, Path]]:
    """Return n_pairs of (fixed_img, moving_img, fixed_seg, moving_seg) tuples.

    Only volumes that have a corresponding label map with >= min_label_voxels
    foreground voxels are eligible (sparse segs produce meaningless Dice scores).

    If require_shared_labels=True, only pairs where both subjects share at least
    one non-zero label ID are kept. Useful for datasets with varying FOV (e.g.
    VerSe2020 vertebra CT) where random pairs may cover completely different
    anatomical regions.
    """
    import nibabel as nib

    rng = np.random.default_rng(seed)

    # Build stem → path mapping for labels
    label_map = {}
    for lp in labels:
        stem = lp.name.replace("_seg.nii.gz", "")
        label_map[stem] = lp

    # Keep only volumes that have labels
    candidates = [(v, label_map[v.name.replace(".nii.gz", "")])
                  for v in volumes
                  if v.name.replace(".nii.gz", "") in label_map]

    # Filter by label density; optionally cache label sets for overlap check
    eligible = []
    label_sets: List[set] = []
    n_sparse = 0
    for v, lp in candidates:
        arr = nib.load(str(lp)).get_fdata()
        n_fg = int((arr > 0).sum())
        if n_fg >= min_label_voxels:
            eligible.append((v, lp))
            if require_shared_labels:
                label_sets.append(set(np.unique(arr.astype(int))) - {0})
        else:
            n_sparse += 1
    if n_sparse:
        logger.info(
            "Filtered out %d subjects with sparse labels (<%d voxels); %d remain eligible.",
            n_sparse, min_label_voxels, len(eligible),
        )

    if len(eligible) < 2:
        raise RuntimeError(
            f"Need at least 2 labeled volumes to form pairs; found {len(eligible)}."
        )

    # Pre-build valid pair index when shared-label filtering is on
    if require_shared_labels:
        valid_indices = [
            (i, j)
            for i in range(len(eligible))
            for j in range(len(eligible))
            if i != j and label_sets[i] & label_sets[j]
        ]
        rng.shuffle(valid_indices)
        if len(valid_indices) < n_pairs:
            logger.warning(
                "Only %d pairs share at least one label; requested %d.",
                len(valid_indices), n_pairs,
            )
        pairs = []
        for i, j in valid_indices[:n_pairs]:
            v_fix, s_fix = eligible[i]
            v_mov, s_mov = eligible[j]
            pairs.append((v_fix, v_mov, s_fix, s_mov))
        logger.info(
            "Sampled %d pairs with shared labels (require_shared_labels=True).", len(pairs)
        )
        return pairs

    if n_pairs > len(eligible) * (len(eligible) - 1):
        logger.warning(
            "Requested %d pairs but only %d eligible volumes; using %d unique pairs.",
            n_pairs, len(eligible), len(eligible) * (len(eligible) - 1),
        )
        n_pairs = len(eligible) * (len(eligible) - 1)

    pairs = []
    seen = set()
    attempts = 0
    while len(pairs) < n_pairs and attempts < n_pairs * 20:
        i, j = rng.choice(len(eligible), size=2, replace=False)
        if (i, j) not in seen:
            seen.add((i, j))
            v_fix, s_fix = eligible[i]
            v_mov, s_mov = eligible[j]
            pairs.append((v_fix, v_mov, s_fix, s_mov))
        attempts += 1

    if len(pairs) < n_pairs:
        logger.warning("Could only sample %d unique pairs (requested %d).", len(pairs), n_pairs)

    return pairs


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Batch registration benchmark runner.")
    p.add_argument(
        "--methods", nargs="+", required=True,
        choices=list(METHOD_REGISTRY),
        help="Registration methods to evaluate.",
    )
    p.add_argument(
        "--pairs", type=int, default=50,
        help="Number of fixed/moving test pairs to register. Default: 50.",
    )
    p.add_argument(
        "--nifti-dir", type=Path, default=Path("data/ixi_t2_nifti"),
        help="Directory containing IXI NIfTI volumes.",
    )
    p.add_argument(
        "--labels-dir", type=Path, default=Path("data/ixi_labels"),
        help="Directory containing *_seg.nii.gz label maps.",
    )
    p.add_argument(
        "--output", type=Path, default=Path("results/benchmark"),
        help="Root output directory. Results go to <output>/<method>/<pair_id>/.",
    )
    p.add_argument("--seed", type=int, default=42, help="Random seed for pair sampling.")
    p.add_argument(
        "--min-label-voxels", type=int, default=5000,
        help="Minimum foreground voxels in a label map for a subject to be eligible. Default: 5000.",
    )
    p.add_argument(
        "--skip-existing", action="store_true", default=True,
        help="Skip pairs whose output directory already contains warped.nii.gz.",
    )
    p.add_argument(
        "--affine-prealign", action="store_true", default=False,
        help="Apply ANTs affine registration to the moving image before deformable registration.",
    )
    p.add_argument(
        "--require-shared-labels", action="store_true", default=False,
        help="Only sample pairs that share at least one non-zero label ID. "
             "Recommended for datasets with varying FOV (e.g. VerSe2020).",
    )
    p.add_argument(
        "--checkpoint-suffix", default="",
        help="Suffix appended to checkpoint directory name for DL methods. "
             "E.g. '_affine' loads results/checkpoints/<method>_affine/<method>_best.pth.",
    )
    p.add_argument(
        "--config-dir", type=Path, default=None,
        help="Directory to load method YAML configs from instead of configs/. "
             "Config files must be named <method>.yaml. "
             "Useful for hyperparameter sweep configs.",
    )
    p.add_argument(
        "--vol-size", nargs=3, type=int, default=[160, 160, 160], metavar=("X", "Y", "Z"),
        help="Volume size (x y z, SimpleITK convention) to crop/pad images to. "
             "Default: 160 160 160. Use 96 96 128 for VerSe2020.",
    )
    return p


def run_pair(method, method_name: str, fixed_img: sitk.Image, moving_img: sitk.Image,
             fixed_seg: sitk.Image, moving_seg: sitk.Image,
             output_dir: Path) -> Optional[float]:
    """Register one pair, warp seg, save outputs. Returns runtime in seconds or None on failure."""
    t0 = time.perf_counter()
    try:
        result = method.register(fixed_img, moving_img)
    except Exception as exc:
        logger.error("Registration failed (%s): %s", method_name, exc)
        return None
    runtime = time.perf_counter() - t0

    output_dir.mkdir(parents=True, exist_ok=True)
    result.save(output_dir)

    # Save fixed image and seg alongside results for evaluate.py
    sitk.WriteImage(fixed_img, str(output_dir / "fixed.nii.gz"))
    sitk.WriteImage(fixed_seg, str(output_dir / "fixed_seg.nii.gz"))

    # Warp moving seg through displacement field
    if result.displacement_field is not None:
        warped_seg = warp_segmentation(moving_seg, result.displacement_field, fixed_img)
        sitk.WriteImage(warped_seg, str(output_dir / "warped_seg.nii.gz"))
    else:
        logger.warning("%s returned no displacement field — skipping seg warp.", method_name)

    return runtime


def main() -> None:
    args = build_parser().parse_args()

    volumes = sorted(args.nifti_dir.glob("*.nii.gz"))
    labels = sorted(args.labels_dir.glob("*_seg.nii.gz"))

    if not volumes:
        logger.error("No volumes found in %s", args.nifti_dir)
        sys.exit(1)
    if not labels:
        logger.error(
            "No label maps found in %s. Run scripts/generate_labels.py first.", args.labels_dir
        )
        sys.exit(1)

    logger.info("Found %d volumes, %d label maps.", len(volumes), len(labels))
    pairs = sample_pairs(volumes, labels, args.pairs, args.seed,
                         min_label_voxels=args.min_label_voxels,
                         require_shared_labels=args.require_shared_labels)
    logger.info("Sampled %d test pairs (seed=%d).", len(pairs), args.seed)

    for method_name in args.methods:
        # Skip methods whose checkpoint doesn't exist yet (still training)
        ckpt_dir = f"{method_name}{args.checkpoint_suffix}"
        checkpoint = (
            REPO_ROOT / "results" / "checkpoints" / ckpt_dir / f"{method_name}_best.pth"
        )
        is_classical = method_name in ("ffd", "svf", "svffd", "ants_syn")
        if not is_classical and not checkpoint.exists():
            logger.warning(
                "Skipping %s — checkpoint not found: %s", method_name, checkpoint
            )
            continue

        logger.info("=== Method: %s ===", method_name)
        try:
            method = load_method(method_name, checkpoint_suffix=args.checkpoint_suffix,
                                 config_dir=args.config_dir)
        except Exception as exc:
            logger.error("Could not load method %s: %s", method_name, exc)
            continue

        runtimes = []
        for idx, (v_fix, v_mov, s_fix, s_mov) in enumerate(pairs):
            pair_id = f"pair_{idx:04d}"
            out_dir = args.output / method_name / pair_id

            if args.skip_existing and (out_dir / "warped.nii.gz").exists():
                logger.info("[%s %d/%d] Skip (exists): %s", method_name, idx + 1, len(pairs), pair_id)
                continue

            logger.info("[%s %d/%d] %s → %s",
                        method_name, idx + 1, len(pairs),
                        v_mov.name, v_fix.name)

            try:
                vol_size = tuple(args.vol_size)
                fixed_img = preprocess_image(load_image(v_fix), vol_size)
                moving_img = preprocess_image(load_image(v_mov), vol_size)
                fixed_seg = preprocess_seg(load_segmentation(s_fix), vol_size)
                moving_seg = preprocess_seg(load_segmentation(s_mov), vol_size)
            except Exception as exc:
                logger.error("Failed to load images for pair %s: %s", pair_id, exc)
                continue

            if args.affine_prealign:
                try:
                    moving_img, moving_seg = affine_prealign(fixed_img, moving_img, moving_seg)
                    logger.info("  Affine pre-alignment done.")
                except Exception as exc:
                    logger.warning("  Affine pre-alignment failed (%s); using unaligned moving.", exc)

            rt = run_pair(method, method_name, fixed_img, moving_img,
                          fixed_seg, moving_seg, out_dir)
            if rt is not None:
                runtimes.append(rt)
                logger.info("  Done in %.1fs", rt)

        if runtimes:
            logger.info(
                "%s: avg %.1fs/pair over %d pairs", method_name, np.mean(runtimes), len(runtimes)
            )

    logger.info("Benchmark complete. Run scripts/evaluate.py --results %s/<method>/",
                args.output)


if __name__ == "__main__":
    main()
