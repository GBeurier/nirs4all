from .fck_static import FCKStaticTransformer
from .feature_selection import CARS, MCUVE, FlexiblePCA, FlexibleSVD
from .features import CropTransformer, FlattenPreprocessing
from .nirs import PYBASELINES_METHODS, ExtendedMultiplicativeScatterCorrection, PyBaselineCorrection, SavitzkyGolay, Wavelet, WaveletFeatures, WaveletPCA, WaveletSVD, pybaseline_correction, savgol, wavelet_transform
from .presets import (
    decon_set,
    dumb_and_dumber_set,
    dumb_set,
    dumb_set_2D,
    fat_set,
    haar_only,
    id_preprocessing,
    list_of_2D_sets,
    nicon_set,
    optimal_set_2D,
    preprocessing_list,
    savgol_only,
    senseen_set,
    small_set,
    special_set,
    transf_set,
)
from .resampler import Resampler

# Import scalers (including local aliases such as IdentityTransformer and
# RobustNormalVariate which are defined in the scalers module)
from .scalers import IdentityTransformer, StandardNormalVariate
from .sequence import SequenceSummary

# Common shorthand aliases used throughout docs, examples, and README
SNV = StandardNormalVariate
from .targets import IntegerKBinsDiscretizer, RangeDiscretizer
from .wavelet_denoise import WaveletDenoise, wavelet_denoise

__all__ = [
    "ExtendedMultiplicativeScatterCorrection",
    "SequenceSummary",

    # Sklearn aliases
    "IdentityTransformer",  # sklearn.preprocessing.FunctionTransformer alias
    "StandardNormalVariate",
    "SNV",

    # NIRS transformations
    "SavitzkyGolay",
    "Wavelet",
    "WaveletDenoise",
    "wavelet_denoise",
    "WaveletFeatures",
    "WaveletPCA",
    "WaveletSVD",
    "savgol",
    "wavelet_transform",
    # Baseline correction (pybaselines wrapper)
    "PYBASELINES_METHODS",
    "pybaseline_correction",
    "PyBaselineCorrection",

    # Scalers

    # Signal processing

    # Signal type conversion

    # Features
    "CropTransformer",
    "FlattenPreprocessing",

    # Wavelength resampling
    "Resampler",

    # Fractional convolutional kernels (static bank)
    "FCKStaticTransformer",

    # Feature selection
    "CARS",
    "MCUVE",

    # Dimensionality reduction
    "FlexiblePCA",
    "FlexibleSVD",

    # Norris-Williams gap derivative

    # Orthogonalization

    # Targets / discretizers
    "IntegerKBinsDiscretizer",
    "RangeDiscretizer",

    # Preset sets and helpers
    "id_preprocessing",
    "savgol_only",
    "haar_only",
    "nicon_set",
    "decon_set",
    "senseen_set",
    "transf_set",
    "special_set",
    "small_set",
    "dumb_set",
    "dumb_and_dumber_set",
    "dumb_set_2D",
    "list_of_2D_sets",
    "optimal_set_2D",
    "preprocessing_list",
    "fat_set",
]
