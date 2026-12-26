"""
SpectroDataset - A specialized dataset API for spectroscopy data.

This module provides zero-copy, multi-source aware dataset management
with transparent versioning and fine-grained indexing capabilities.
"""

from ._features import (
    FeatureLayout,
    FeatureSource,
    HeaderUnit,
    normalize_header_unit,
    normalize_layout,
)
from .config import DatasetConfigs
from .dataset import SpectroDataset

# Signal type management
from .signal_type import (
    SignalType,
    SignalTypeInput,
    detect_signal_type,
    normalize_signal_type,
)

__all__ = [
    "SpectroDataset",
    "DatasetConfigs",
    "FeatureSource",
    "FeatureLayout",
    "HeaderUnit",
    "normalize_layout",
    "normalize_header_unit",
    # Signal type
    "SignalType",
    "SignalTypeInput",
    "normalize_signal_type",
    "detect_signal_type",
]
