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
    # Signal processing
    Baseline,
    # Features
    CropTransformer,
    # Scalers
    Derivate,
    Detrend,
    Gaussian,
    # NIRS transformations
    Haar,
    # Sklearn aliases
    IdentityTransformer,
    LocalStandardNormalVariate,
    MultiplicativeScatterCorrection,
    Normalize,
    ResampleTransformer,
    RobustStandardNormalVariate,
    SavitzkyGolay,
    SimpleScale,
    StandardNormalVariate,
    Wavelet,
    baseline,
    derivate,
    detrend,
    gaussian,
    msc,
    norml,
    savgol,
    spl_norml,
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
    "Normalize",
    "SimpleScale",
    "derivate",
    "norml",
    "spl_norml",

    # Signal processing
    "Baseline",
    "Detrend",
    "Gaussian",
    "baseline",
    "detrend",
    "gaussian",

    # Features
    "CropTransformer",
    "ResampleTransformer",

    # Sklearn aliases
    "IdentityTransformer",
    "StandardNormalVariate",
    "RobustStandardNormalVariate",
    "LocalStandardNormalVariate"
]
