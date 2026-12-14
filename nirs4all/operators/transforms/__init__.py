from ..augmentation.random import Random_X_Operation
from ..augmentation.spectral import BandPerturbation, GaussianAdditiveNoise, LinearBaselineDrift, MultiplicativeNoise, PolynomialBaselineDrift, ScatterSimulationMSC, SpikeNoise
from ..augmentation.splines import Spline_X_Perturbations
from ..augmentation.synthesis import BatchEffectAugmenter, HeteroscedasticNoiseAugmenter, PathLengthAugmenter
from .fck_static import FCKStaticTransformer
from .feature_selection import CARS, MCUVE, FlexiblePCA, FlexibleSVD
from .features import CropTransformer, FlattenPreprocessing, ResampleTransformer
from .nirs import (
    BEADS,
    IASLS,
    PYBASELINES_METHODS,
    SNIP,
    AirPLS,
    ArPLS,
    ASLSBaseline,
    ExtendedMultiplicativeScatterCorrection,
    FirstDerivative,
    Haar,
    IModPoly,
    ModPoly,
    MultiplicativeScatterCorrection,
    PyBaselineCorrection,
    ReflectanceToAbsorbance,
    RollingBall,
    SavitzkyGolay,
    SecondDerivative,
    Wavelet,
    WaveletFeatures,
    WaveletPCA,
    WaveletSVD,
    first_derivative,
    msc,
    pybaseline_correction,
    reflectance_to_absorbance,
    savgol,
    second_derivative,
    wavelet_transform,
)
from .norris_williams import NorrisWilliams, norris_williams
from .orthogonalization import EPO, OSC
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
from .scalers import Derivate, IdentityTransformer, RobustStandardNormalVariate, StandardNormalVariate, derivate
from .sequence import SequenceSummary

# Common shorthand aliases used throughout docs, examples, and README
SNV = StandardNormalVariate
RNV = RobustStandardNormalVariate
MSC = MultiplicativeScatterCorrection
EMSC = ExtendedMultiplicativeScatterCorrection
from .signal import Detrend, Gaussian, detrend, gaussian
from .signal_conversion import (
    FractionToPercent,
    FromAbsorbance,
    KubelkaMunk,
    PercentToFraction,
    SignalTypeConverter,
    ToAbsorbance,
)
from .targets import IntegerKBinsDiscretizer, RangeDiscretizer
from .wavelet_denoise import WaveletDenoise, wavelet_denoise

__all__ = [
    "SequenceSummary",
    # Data augmentation
    "Spline_X_Perturbations",
    "Random_X_Operation",
    "GaussianAdditiveNoise",
    "MultiplicativeNoise",
    "LinearBaselineDrift",
    "PolynomialBaselineDrift",
    "BandPerturbation",
    "SpikeNoise",
    "ScatterSimulationMSC",
    # Synthesis-derived augmentations
    "PathLengthAugmenter",
    "BatchEffectAugmenter",
    "HeteroscedasticNoiseAugmenter",

    # Sklearn aliases
    "IdentityTransformer",  # sklearn.preprocessing.FunctionTransformer alias
    "StandardNormalVariate",
    "SNV",
    "RobustStandardNormalVariate",
    "RNV",
    "MSC",
    "EMSC",

    # NIRS transformations
    "SavitzkyGolay",
    "Haar",
    "MultiplicativeScatterCorrection",
    "Wavelet",
    "WaveletDenoise",
    "wavelet_denoise",
    "WaveletFeatures",
    "WaveletPCA",
    "WaveletSVD",
    "savgol",
    "msc",
    "wavelet_transform",
    "FirstDerivative",
    "SecondDerivative",
    "first_derivative",
    "second_derivative",
    "ReflectanceToAbsorbance",
    "reflectance_to_absorbance",
    # Baseline correction (pybaselines wrapper)
    "PYBASELINES_METHODS",
    "pybaseline_correction",
    "PyBaselineCorrection",
    "ASLSBaseline",
    "AirPLS",
    "ArPLS",
    "IModPoly",
    "ModPoly",
    "SNIP",
    "RollingBall",
    "IASLS",
    "BEADS",
    "ExtendedMultiplicativeScatterCorrection",

    # Scalers
    "Derivate",
    "derivate",

    # Signal processing
    "Detrend",
    "Gaussian",
    "detrend",
    "gaussian",

    # Signal type conversion
    "ToAbsorbance",
    "FromAbsorbance",
    "PercentToFraction",
    "FractionToPercent",
    "KubelkaMunk",
    "SignalTypeConverter",

    # Features
    "CropTransformer",
    "ResampleTransformer",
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
    "NorrisWilliams",
    "norris_williams",

    # Orthogonalization
    "OSC",
    "EPO",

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
