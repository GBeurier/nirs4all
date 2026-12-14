"""
Augmentation operators for spectral data.

This module provides data augmentation operators for NIRS spectra, including:

Noise and Distortion:
    - GaussianAdditiveNoise: Add Gaussian noise
    - MultiplicativeNoise: Apply random gain factors
    - HeteroscedasticNoiseAugmenter: Signal-dependent noise
    - SpikeNoise: Add spike artifacts

Baseline Effects:
    - LinearBaselineDrift: Add linear baseline
    - PolynomialBaselineDrift: Add polynomial baseline


Spectral Distortions:
    - BandPerturbation: Perturb random wavelength bands

Mixing:
    - ScatterSimulationMSC: Simple MSC-style scatter

Spline-based:
    - Spline_X_Perturbations: Wavelength axis perturbations via B-spline

Environmental Effects (require wavelengths):
    - TemperatureAugmenter: Simulate temperature-induced spectral changes

Synthesis-derived:
    - PathLengthAugmenter: Optical path length scaling
    - BatchEffectAugmenter: Batch/session/instrument effects

Random/Geometric:
    - Random_X_Operation: Random multiplicative/additive operations
"""

from .environmental import TEMPERATURE_REGION_PARAMS, TemperatureAugmenter
from .random import Random_X_Operation
from .spectral import BandPerturbation, GaussianAdditiveNoise, LinearBaselineDrift, MultiplicativeNoise, PolynomialBaselineDrift, ScatterSimulationMSC, SpikeNoise
from .splines import Spline_X_Perturbations
from .synthesis import BatchEffectAugmenter, HeteroscedasticNoiseAugmenter, PathLengthAugmenter

__all__ = [
    # Spectral noise and distortion
    "GaussianAdditiveNoise",
    "MultiplicativeNoise",
    "SpikeNoise",
    # Baseline effects
    "LinearBaselineDrift",
    "PolynomialBaselineDrift",
    # Spectral distortions
    "BandPerturbation",
    # Mixing
    "ScatterSimulationMSC",
    # Random augmentations
    "Random_X_Operation",
    # Spline-based augmentations
    "Spline_X_Perturbations",
    # Environmental effects (require wavelengths)
    "TemperatureAugmenter",
    "TEMPERATURE_REGION_PARAMS",
    # Synthesis-derived augmentations
    "PathLengthAugmenter",
    "BatchEffectAugmenter",
    "HeteroscedasticNoiseAugmenter",
]
