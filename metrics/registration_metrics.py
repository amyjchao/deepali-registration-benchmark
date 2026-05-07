"""Evaluation metrics for image registration."""


from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import SimpleITK as sitk


# ---------------------------------------------------------------------------
# Dice similarity coefficient
# ---------------------------------------------------------------------------

def dice(
    seg_fixed: sitk.Image,
    seg_warped: sitk.Image,
    labels: Optional[Sequence[int]] = None,
) -> Dict[int, float]:
    """Compute Dice similarity coefficient per label.

    Parameters
    ----------
    seg_fixed:
        Ground-truth label map in fixed image space.
    seg_warped:
        Warped label map (moving segmentation after registration).
    labels:
        List of label values to evaluate. If ``None``, all non-zero labels
        found in *seg_fixed* are used.

    Returns
    -------
    dict
        Mapping from label value to Dice score in [0, 1].
    """
    arr_fixed = sitk.GetArrayFromImage(seg_fixed).astype(np.int32)
    arr_warped = sitk.GetArrayFromImage(seg_warped).astype(np.int32)

    if labels is None:
        labels = [int(v) for v in np.unique(arr_fixed) if v != 0]

    scores: Dict[int, float] = {}
    for label in labels:
        mask_f = arr_fixed == label
        mask_w = arr_warped == label
        intersection = np.logical_and(mask_f, mask_w).sum()
        denom = mask_f.sum() + mask_w.sum()
        scores[label] = float(2 * intersection / denom) if denom > 0 else 0.0

    return scores


def mean_dice(
    seg_fixed: sitk.Image,
    seg_warped: sitk.Image,
    labels: Optional[Sequence[int]] = None,
) -> float:
    """Mean Dice score averaged over all evaluated labels."""
    per_label = dice(seg_fixed, seg_warped, labels)
    if not per_label:
        return 0.0
    return float(np.mean(list(per_label.values())))


# ---------------------------------------------------------------------------
# Target registration error
# ---------------------------------------------------------------------------

def tre(
    landmarks_fixed: np.ndarray,
    landmarks_moving: np.ndarray,
    displacement_field: sitk.Image,
) -> float:
    """Target registration error (TRE) in physical space (mm).

    After registration, the *displacement_field* is used to map each
    landmark in the moving image to the fixed image space.  TRE is the mean
    Euclidean distance between the mapped moving landmarks and their
    corresponding fixed landmarks.

    Parameters
    ----------
    landmarks_fixed:
        Array of shape (N, D) with physical coordinates of landmarks in the
        fixed image (mm, world space).
    landmarks_moving:
        Array of shape (N, D) with corresponding physical coordinates in the
        moving image *before* registration.
    displacement_field:
        Dense displacement field (SimpleITK vector image) mapping moving to
        fixed space.

    Returns
    -------
    float
        Mean TRE over all landmark pairs in mm.
    """
    landmarks_fixed = np.asarray(landmarks_fixed, dtype=np.float64)
    landmarks_moving = np.asarray(landmarks_moving, dtype=np.float64)

    if landmarks_fixed.shape != landmarks_moving.shape:
        raise ValueError(
            "landmarks_fixed and landmarks_moving must have the same shape."
        )

    # Interpolate displacement at each moving landmark position
    interp = sitk.DisplacementFieldTransform(
        sitk.Cast(displacement_field, sitk.sitkVectorFloat64)
    )

    errors = []
    for lm_fixed, lm_moving in zip(landmarks_fixed, landmarks_moving):
        # TransformPoint maps a point from the domain (fixed) to moving;
        # InverseTransformPoint does moving → fixed.
        # For a displacement field stored as u (fixed → moving), we use
        # TransformPoint to get the predicted fixed location of lm_moving.
        try:
            mapped = np.array(interp.TransformPoint(lm_moving.tolist()))
        except Exception:
            mapped = lm_moving  # fall back to identity

        errors.append(np.linalg.norm(mapped - lm_fixed))

    return float(np.mean(errors)) if errors else float("nan")


# ---------------------------------------------------------------------------
# Jacobian determinant statistics
# ---------------------------------------------------------------------------

def jacobian_det(
    displacement_field: sitk.Image,
) -> Dict[str, float]:
    """Compute statistics of the Jacobian determinant of the displacement field.

    The Jacobian determinant indicates local volume change:
    - det > 1: expansion
    - det = 1: volume-preserving
    - 0 < det < 1: contraction
    - det ≤ 0: folding (physically implausible)

    Parameters
    ----------
    displacement_field:
        Dense displacement field as a SimpleITK vector image.

    Returns
    -------
    dict with keys:
        ``mean``, ``std``, ``min``, ``max``, ``pct_negative`` (fraction of
        voxels with non-positive Jacobian determinant).
    """
    jac_filter = sitk.DisplacementFieldJacobianDeterminantFilter()
    jac_image = jac_filter.Execute(
        sitk.Cast(displacement_field, sitk.sitkVectorFloat64)
    )
    jac_arr = sitk.GetArrayFromImage(jac_image)

    return {
        "mean": float(np.mean(jac_arr)),
        "std": float(np.std(jac_arr)),
        "min": float(np.min(jac_arr)),
        "max": float(np.max(jac_arr)),
        "pct_negative": float(np.mean(jac_arr <= 0)),
    }


# ---------------------------------------------------------------------------
# Mutual information
# ---------------------------------------------------------------------------

def mutual_information(
    fixed: sitk.Image,
    warped: sitk.Image,
    bins: int = 64,
) -> float:
    """Histogram-based mutual information between fixed and warped images.

    Parameters
    ----------
    fixed:
        Fixed image in its original space.
    warped:
        Warped moving image registered to the fixed space.
    bins:
        Number of histogram bins per axis for the joint histogram.

    Returns
    -------
    float
        Mutual information in nats.
    """
    arr_f = sitk.GetArrayFromImage(fixed).astype(np.float32).flatten()
    arr_w = sitk.GetArrayFromImage(warped).astype(np.float32).flatten()

    hist_2d, _, _ = np.histogram2d(arr_f, arr_w, bins=bins)
    pxy = hist_2d / hist_2d.sum()
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)
    px_py = px * py
    nonzero = pxy > 0
    mi = float(np.sum(pxy[nonzero] * np.log(pxy[nonzero] / px_py[nonzero])))
    return mi
