"""Abstract base class for all registration methods."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Union

import SimpleITK as sitk


@dataclass
class RegistrationResult:
    """Container returned by every registration method.

    Attributes
    ----------
    warped_image:
        Moving image resampled into fixed image space.
    displacement_field:
        Dense displacement field (SimpleITK vector image, optional).
    metrics:
        Dictionary of scalar metrics computed during registration
        (e.g. final loss, NCC).
    extra:
        Method-specific auxiliary outputs.
    """

    warped_image: sitk.Image
    displacement_field: Optional[sitk.Image] = None
    metrics: Dict[str, float] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)

    def save(self, output_dir: Union[str, Path]) -> None:
        """Save warped image and displacement field to *output_dir*."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        sitk.WriteImage(self.warped_image, str(output_dir / "warped.nii.gz"))

        if self.displacement_field is not None:
            sitk.WriteImage(
                self.displacement_field,
                str(output_dir / "displacement_field.nii.gz"),
            )


class RegistrationMethod(ABC):
    """Abstract base class that every registration method must implement.

    Subclasses load their own configuration and implement
    :meth:`register`.  The rest of the codebase (``scripts/register.py``,
    evaluation) interacts exclusively with this interface so that swapping
    methods requires only a name change.

    Parameters
    ----------
    config:
        Method-specific configuration dictionary (typically loaded from YAML).
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config

    @abstractmethod
    def register(
        self,
        fixed: sitk.Image,
        moving: sitk.Image,
    ) -> RegistrationResult:
        """Register *moving* to *fixed* and return a :class:`RegistrationResult`.

        Parameters
        ----------
        fixed:
            Fixed (reference) image.
        moving:
            Moving (source) image to be aligned to *fixed*.

        Returns
        -------
        RegistrationResult
            Contains the warped image, optional displacement field, and metrics.
        """
        ...

    @classmethod
    def from_yaml(cls, yaml_path: Union[str, Path]) -> "RegistrationMethod":
        """Construct the method by loading config from a YAML file."""
        import yaml

        with open(yaml_path) as f:
            config = yaml.safe_load(f)
        return cls(config)
