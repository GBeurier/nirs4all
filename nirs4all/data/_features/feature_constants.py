"""Constants and enums for feature management."""

import re
from enum import StrEnum

import numpy as np

# Default processing identifier
DEFAULT_PROCESSING = "raw"

class FeatureLayout(StrEnum):
    """Feature data layout formats."""
    FLAT_2D = "2d"                           # (samples, processings * features)
    FLAT_2D_INTERLEAVED = "2d_interleaved"   # (samples, features * processings)
    VOLUME_3D = "3d"                         # (samples, processings, features)
    VOLUME_3D_TRANSPOSE = "3d_transpose"     # (samples, features, processings)

class HeaderUnit(StrEnum):
    """Feature header unit types.

    Defines the type of measurement units used in feature headers.
    """
    WAVENUMBER = "cm-1"    # Wavenumber in cm⁻¹
    WAVELENGTH = "nm"      # Wavelength in nanometers
    NONE = "none"          # No units
    TEXT = "text"          # Text labels
    INDEX = "index"        # Numeric indices

LayoutType = str | FeatureLayout

def normalize_layout(layout: LayoutType) -> FeatureLayout:
    """Convert string layout to enum.

    Args:
        layout: Layout as string or enum

    Returns:
        FeatureLayout enum value

    Raises:
        ValueError: If layout string is invalid
    """
    if isinstance(layout, FeatureLayout):
        return layout

    try:
        return FeatureLayout(layout)
    except ValueError:
        valid = [e.value for e in FeatureLayout]
        raise ValueError(f"Invalid layout '{layout}'. Valid options: {valid}") from None

class AssumedUnit(str):
    """A header unit that a loader filled in because the user declared none."""


def normalize_header_unit(unit: str | HeaderUnit) -> HeaderUnit:
    """Convert string header unit to enum.

    Args:
        unit: Unit as string or enum

    Returns:
        HeaderUnit enum value

    Raises:
        ValueError: If unit string is invalid
    """
    if isinstance(unit, HeaderUnit):
        return unit

    try:
        return HeaderUnit(unit)
    except ValueError:
        valid = [e.value for e in HeaderUnit]
        raise ValueError(f"Invalid header unit '{unit}'. Valid options: {valid}") from None


# A number, with or without a unit after it, such as "852.78_nm" or "4000 cm-1".
_NUMBER_WITH_UNIT = re.compile(r"\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)(?:\s*[_\- ]?\s*(?:nm|µm|um|cm-?1|cm⁻¹))?\s*", re.IGNORECASE)


def parse_numeric_headers(headers: list[str] | None) -> np.ndarray | None:
    """The numbers that these headers give, or None when one of them is not a number, such as "feature_852.78_nm"."""
    matches = [_NUMBER_WITH_UNIT.fullmatch(str(header)) for header in headers or ()]
    return np.array([float(match.group(1)) for match in matches if match]) if matches and all(matches) else None
