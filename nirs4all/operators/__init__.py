from .augmentation.environmental import TemperatureAugmenter
from .augmentation.random import Random_X_Operation
from .augmentation.splines import Spline_X_Perturbations
from .augmentation.synthesis import BatchEffectAugmenter, HeteroscedasticNoiseAugmenter, PathLengthAugmenter
from .base import SpectraTransformerMixin
from .filters import (
    SampleFilter,
    YOutlierFilter,
)
from .transforms import (
    CropTransformer,
    Derivate,
    Detrend,
    Gaussian,
    Haar,
    IdentityTransformer,
    MultiplicativeScatterCorrection,
    ResampleTransformer,
    RobustStandardNormalVariate,
    SavitzkyGolay,
    StandardNormalVariate,
    Wavelet,
    derivate,
    detrend,
    gaussian,
    msc,
    savgol,
    wavelet_transform,
)

__all__ = [
    # Base classes
    "SpectraTransformerMixin",

    # Data augmentation
    "Random_X_Operation",
    "Spline_X_Perturbations",
    # Environmental effects augmentation
    "TemperatureAugmenter",
    # Synthesis-derived augmentations
    "PathLengthAugmenter",
    "BatchEffectAugmenter",
    "HeteroscedasticNoiseAugmenter",

    # Sample filtering
    "SampleFilter",
    "YOutlierFilter",

    # NIRS transformations
    "Haar",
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
    "Gaussian",
    "detrend",
    "gaussian",

    # Features
    "CropTransformer",
    "ResampleTransformer",

    # Sklearn aliases
    "IdentityTransformer",
    "StandardNormalVariate",
    "RobustStandardNormalVariate",
]
