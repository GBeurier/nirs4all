from .._removed_names import missing_name
from .features import FlattenPreprocessing
from .nirs import PYBASELINES_METHODS, PyBaselineCorrection, pybaseline_correction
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
from .sequence import RaggedSeriesEncoder

__getattr__ = missing_name(__name__)
__all__ = [
    "RaggedSeriesEncoder",

    # Baseline correction (pybaselines wrapper)
    "PYBASELINES_METHODS",
    "pybaseline_correction",
    "PyBaselineCorrection",

    # Scalers

    # Signal processing

    # Signal type conversion

    # Features
    "FlattenPreprocessing",

    # Wavelength resampling

    # Fractional convolutional kernels (static bank)

    # Feature selection

    # Dimensionality reduction

    # Norris-Williams gap derivative

    # Orthogonalization

    # Targets / discretizers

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
