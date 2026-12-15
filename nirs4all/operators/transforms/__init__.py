from .feature_selection import CARS, MCUVE
from .features import CropTransformer, FlattenPreprocessing
from .nirs import PYBASELINES_METHODS, ExtendedMultiplicativeScatterCorrection, PyBaselineCorrection, SavitzkyGolay, pybaseline_correction, savgol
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

__all__ = [
    "ExtendedMultiplicativeScatterCorrection",
    "SequenceSummary",

    # Sklearn aliases
    "IdentityTransformer",  # sklearn.preprocessing.FunctionTransformer alias
    "StandardNormalVariate",
    "SNV",

    # NIRS transformations
    "SavitzkyGolay",
    "savgol",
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

    # Feature selection
    "CARS",
    "MCUVE",

    # Dimensionality reduction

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
