"""Dataset loading utilities using SimpleITK."""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np
import SimpleITK as sitk


def load_image(path: Union[str, Path]) -> sitk.Image:
    """Load a medical image from *path* and return a SimpleITK Image.

    Supports NIfTI (.nii, .nii.gz), MetaImage (.mhd, .mha), and any other
    format supported by SimpleITK.

    Parameters
    ----------
    path:
        Path to the image file.

    Returns
    -------
    sitk.Image
        Loaded image (pixel type preserved from file).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    image = sitk.ReadImage(str(path))
    return image


def load_segmentation(path: Union[str, Path]) -> sitk.Image:
    """Load a label map / segmentation from *path*.

    Identical to :func:`load_image` but casts the result to ``uint8`` so that
    downstream code can safely assume an integer label type.

    Parameters
    ----------
    path:
        Path to the segmentation file.

    Returns
    -------
    sitk.Image
        Label map cast to ``uint8``.
    """
    seg = load_image(path)
    seg = sitk.Cast(seg, sitk.sitkUInt8)
    return seg


def image_to_numpy(image: sitk.Image) -> np.ndarray:
    """Convert a SimpleITK Image to a NumPy array (z, y, x) ordering."""
    return sitk.GetArrayFromImage(image)


def numpy_to_image(
    array: np.ndarray,
    reference: sitk.Image,
) -> sitk.Image:
    """Convert a NumPy array back to a SimpleITK Image using *reference* metadata.

    Parameters
    ----------
    array:
        Array with shape matching *reference* (z, y, x).
    reference:
        Image whose origin, spacing, and direction are copied to the result.

    Returns
    -------
    sitk.Image
    """
    out = sitk.GetImageFromArray(array)
    out.CopyInformation(reference)
    return out


def save_image(image: sitk.Image, path: Union[str, Path]) -> None:
    """Write *image* to *path*, creating parent directories if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(path))
