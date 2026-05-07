"""Image preprocessing utilities: resampling, cropping, padding, and orientation.

Design philosophy (nnU-Net-style):
    1. Reorient to RAS+ canonical orientation first — do not trust input orientation.
    2. Resample to a target spacing — either user-specified or derived automatically
       from the dataset median so the pipeline works on any NIfTI without manual tuning.
    3. Crop / pad to a fixed spatial shape.
    4. Normalize intensities per modality.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, Union

import numpy as np
import SimpleITK as sitk


def reorient_to_ras(image: sitk.Image) -> sitk.Image:
    """Reorient *image* to RAS+ canonical orientation.

    Handles any input orientation by permuting and/or flipping axes so that
    x = Right, y = Anterior, z = Superior.  Spacing, origin, and direction
    cosines are updated accordingly — voxel intensities are unchanged.

    This should be the *first* step in any preprocessing pipeline so that
    subsequent operations (crop/pad, axis-aligned augmentation, etc.) act on
    a consistent coordinate frame regardless of how the scanner saved the file.

    Parameters
    ----------
    image:
        Input SimpleITK image in any orientation.

    Returns
    -------
    sitk.Image
        Image in RAS+ orientation with updated metadata.
    """
    orient = sitk.DICOMOrientImageFilter()
    orient.SetDesiredCoordinateOrientation("RAS")
    return orient.Execute(image)


def compute_dataset_spacing(
    image_paths: Sequence[Union[str, Path]],
    percentile: float = 50.0,
) -> np.ndarray:
    """Compute a data-driven target spacing from a collection of images.

    Reads only the image header (no pixel data) of every file, collects the
    per-axis spacings, and returns the requested percentile across all images.
    Using the 50th percentile (median) matches nnU-Net's dataset fingerprinting
    approach: it gives a representative target spacing without outliers from
    unusually thick-slice or high-resolution acquisitions skewing the result.

    Call this once before preprocessing a dataset and pass the result as
    *new_spacing* to :func:`resample_to_spacing`.

    Parameters
    ----------
    image_paths:
        Iterable of paths to NIfTI (or any ITK-readable) files.
    percentile:
        Which percentile of the per-axis spacing distributions to return.
        50 (default) = median; 10 would bias toward higher resolution.

    Returns
    -------
    np.ndarray, shape (3,)
        Target spacing in mm as ``(x, y, z)``.

    Raises
    ------
    ValueError
        If *image_paths* is empty.
    """
    spacings = []
    for p in image_paths:
        img = sitk.ReadImage(str(p))
        spacings.append(np.array(img.GetSpacing()))
    if not spacings:
        raise ValueError("image_paths is empty — cannot compute dataset spacing.")
    return np.percentile(np.stack(spacings, axis=0), percentile, axis=0)


def resample_to_spacing(
    image: sitk.Image,
    new_spacing: Union[float, Sequence[float]],
    interpolator: int = sitk.sitkLinear,
    default_value: float = 0.0,
) -> sitk.Image:
    """Resample *image* to isotropic or anisotropic *new_spacing* (in mm).

    Parameters
    ----------
    image:
        Input SimpleITK image.
    new_spacing:
        Target voxel spacing in mm. A single float is broadcast to all axes.
    interpolator:
        SimpleITK interpolator constant (default: linear).
    default_value:
        Fill value for voxels outside the original FOV.

    Returns
    -------
    sitk.Image
        Resampled image with the requested spacing.
    """
    original_spacing = np.array(image.GetSpacing())
    original_size = np.array(image.GetSize())

    if isinstance(new_spacing, (int, float)):
        new_spacing = [float(new_spacing)] * image.GetDimension()
    new_spacing = np.array(new_spacing, dtype=float)

    new_size = np.round(original_size * original_spacing / new_spacing).astype(int)

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(new_spacing.tolist())
    resampler.SetSize(new_size.tolist())
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetTransform(sitk.Transform())
    resampler.SetDefaultPixelValue(default_value)
    resampler.SetInterpolator(interpolator)

    return resampler.Execute(image)


def crop_or_pad_to_shape(
    image: sitk.Image,
    target_shape: Sequence[int],
    pad_value: float = 0.0,
) -> sitk.Image:
    """Crop or zero-pad *image* to *target_shape* (x, y, z order, matching SimpleITK).

    The image is centered within the target shape: excess voxels are removed
    symmetrically from both sides; missing voxels are padded symmetrically.

    Parameters
    ----------
    image:
        Input SimpleITK image.
    target_shape:
        Desired output size as ``(x, y, z)`` (SimpleITK convention).
    pad_value:
        Constant fill value used when padding.

    Returns
    -------
    sitk.Image
        Image with size equal to *target_shape*.
    """
    current_size = np.array(image.GetSize())
    target_shape = np.array(target_shape)

    # ---- Crop ----
    lower_crop = np.maximum((current_size - target_shape) // 2, 0)
    upper_crop = np.maximum(current_size - target_shape - lower_crop, 0)

    if np.any(lower_crop > 0) or np.any(upper_crop > 0):
        image = sitk.Crop(
            image,
            lower_crop.tolist(),
            upper_crop.tolist(),
        )

    # ---- Pad ----
    current_size = np.array(image.GetSize())
    lower_pad = np.maximum((target_shape - current_size) // 2, 0)
    upper_pad = np.maximum(target_shape - current_size - lower_pad, 0)

    if np.any(lower_pad > 0) or np.any(upper_pad > 0):
        image = sitk.ConstantPad(
            image,
            lower_pad.tolist(),
            upper_pad.tolist(),
            pad_value,
        )

    return image


def crop_to_label_centroid(
    image: sitk.Image,
    seg: sitk.Image,
    target_shape: Sequence[int],
    pad_value: float = 0.0,
) -> tuple[sitk.Image, sitk.Image]:
    """Crop *image* and *seg* to *target_shape* centered on the label centroid.

    Rather than center-cropping (which may miss vertebrae when the scan covers
    a large FOV), this crops a window centered on the centroid of all non-zero
    voxels in *seg*.  Both image and segmentation are cropped identically.
    Regions outside the original FOV are padded with *pad_value* / 0.

    Parameters
    ----------
    image, seg:
        Co-registered SimpleITK image and segmentation (must have identical size).
    target_shape:
        Desired output size as ``(x, y, z)`` (SimpleITK / W-H-D convention).
    pad_value:
        Fill value for image padding (segmentation always pads with 0).

    Returns
    -------
    (image_cropped, seg_cropped) both with size *target_shape*.
    """
    seg_arr = sitk.GetArrayFromImage(seg)  # (D, H, W) — numpy z-y-x order
    fg = np.argwhere(seg_arr > 0)

    if len(fg) == 0:
        # No labels — fall back to center crop
        return crop_or_pad_to_shape(image, target_shape, pad_value), \
               crop_or_pad_to_shape(seg, target_shape, 0.0)

    # Centroid in numpy (z, y, x) order → convert to SimpleITK (x, y, z) order
    centroid_zyx = fg.mean(axis=0)
    centroid_xyz = np.array([centroid_zyx[2], centroid_zyx[1], centroid_zyx[0]])

    current_size = np.array(image.GetSize())   # (W, H, D) = (x, y, z)
    target = np.array(target_shape)

    # Compute crop start so centroid lands in the middle of the target window
    start = np.round(centroid_xyz - target / 2).astype(int)

    # Clamp so we don't go out of bounds (will pad the other side instead)
    start = np.clip(start, 0, np.maximum(current_size - target, 0))

    # Actual crop size (may be smaller than target at boundaries)
    crop_size = np.minimum(target, current_size - start)

    def _crop_and_pad(img: sitk.Image, fill: float) -> sitk.Image:
        cropped = sitk.RegionOfInterest(img, crop_size.tolist(), start.tolist())
        # Pad to target if crop hit an edge
        cs = np.array(cropped.GetSize())
        lower_pad = np.zeros(3, dtype=int)
        upper_pad = np.maximum(target - cs, 0)
        if np.any(upper_pad > 0):
            cropped = sitk.ConstantPad(cropped, lower_pad.tolist(), upper_pad.tolist(), fill)
        return cropped

    return _crop_and_pad(image, pad_value), _crop_and_pad(seg, 0.0)


def normalize_ct(
    image: sitk.Image,
    hu_min: float = -1000.0,
    hu_max: float = 1000.0,
) -> sitk.Image:
    """Clamp CT Hounsfield units and rescale to [0, 1].

    Parameters
    ----------
    image:
        Input CT image in Hounsfield units.
    hu_min, hu_max:
        HU window to clamp before normalisation.

    Returns
    -------
    sitk.Image
        Float32 image with intensities in [0, 1].
    """
    arr = sitk.GetArrayFromImage(image).astype(np.float32)
    arr = np.clip(arr, hu_min, hu_max)
    arr = (arr - hu_min) / (hu_max - hu_min)
    out = sitk.GetImageFromArray(arr)
    out.CopyInformation(image)
    return out


def normalize_intensity(
    image: sitk.Image,
    lower_percentile: float = 0.5,
    upper_percentile: float = 99.5,
) -> sitk.Image:
    """Clip and rescale intensities to [0, 1] using robust percentiles.

    Parameters
    ----------
    image:
        Input image (any scalar pixel type).
    lower_percentile, upper_percentile:
        Percentiles used to determine the clipping range.

    Returns
    -------
    sitk.Image
        Float32 image with intensities in [0, 1].
    """
    arr = sitk.GetArrayFromImage(image).astype(np.float32)
    lo = np.percentile(arr, lower_percentile)
    hi = np.percentile(arr, upper_percentile)
    arr = np.clip(arr, lo, hi)
    if hi > lo:
        arr = (arr - lo) / (hi - lo)
    out = sitk.GetImageFromArray(arr)
    out.CopyInformation(image)
    return out
