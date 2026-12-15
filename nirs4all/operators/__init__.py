from .base import SpectraTransformerMixin
from .filters import (
    SampleFilter,
    YOutlierFilter,
)
from .transforms import (
    CropTransformer,
    Derivate,
    Detrend,
    IdentityTransformer,
    MultiplicativeScatterCorrection,
    RobustStandardNormalVariate,
    SavitzkyGolay,
    StandardNormalVariate,
    Wavelet,
    derivate,
    detrend,
    msc,
    savgol,
    wavelet_transform,
)

__all__ = [
    # Base classes
    "SpectraTransformerMixin",


    # Sample filtering
    "SampleFilter",
    "YOutlierFilter",

    # NIRS transformations
    "MultiplicativeScatterCorrection",
    "SavitzkyGolay",
    "Wavelet",
    "msc",
    "savgol",
    "wavelet_transform",

    # Scalers
    "Derivate",
    "derivate",

    # Signal processing
    "Detrend",
    "detrend",

    # Features
    "CropTransformer",

    # Sklearn aliases
    "IdentityTransformer",
    "StandardNormalVariate",
    "RobustStandardNormalVariate",
]
