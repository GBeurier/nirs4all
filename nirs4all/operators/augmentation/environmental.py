"""
Environmental effects augmentation operators for spectral data.

This module provides wavelength-aware augmentation operators that simulate
environmental effects on NIR spectra, including temperature-induced changes.
Use n4m.roles.Moisture for water activity effects.

These operators inherit from SpectraTransformerMixin and automatically receive
wavelength information from the dataset when used in nirs4all pipelines.

References:
    - Maeda, H., Ozaki, Y., et al. (1995). Near infrared spectroscopy and
      chemometrics studies of temperature-dependent spectral variations of water.
      Journal of Near Infrared Spectroscopy, 3(4), 191-201.
    - Segtnan, V. H., et al. (2001). Studies on the structure of water using
      two-dimensional near-infrared correlation spectroscopy. Analytical Chemistry,
      73(13), 3153-3161.
    - Luck, W. A. P. (1998). The importance of cooperativity for the properties
      of liquid water. Journal of Molecular Structure, 448(2-3), 131-142.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..base import SpectraTransformerMixin
from .spectral import _ordered_warp_inputs

# =============================================================================
# Temperature Effect Parameters by Spectral Region
# =============================================================================

# Literature-based temperature effect parameters (nm, shift/°C, intensity/°C, broadening/°C)
TEMPERATURE_REGION_PARAMS: dict[str, dict] = {
    "oh_1st_overtone": {
        "range": (1400, 1520),
        "shift_per_degree": -0.30,
        "intensity_per_degree": -0.002,
        "broadening_per_degree": 0.001,
    },
    "oh_combination": {
        "range": (1900, 2000),
        "shift_per_degree": -0.40,
        "intensity_per_degree": -0.003,
        "broadening_per_degree": 0.0012,
    },
    "ch_1st_overtone": {
        "range": (1650, 1780),
        "shift_per_degree": -0.05,
        "intensity_per_degree": -0.0005,
        "broadening_per_degree": 0.0008,
    },
    "nh_1st_overtone": {
        "range": (1490, 1560),
        "shift_per_degree": -0.20,
        "intensity_per_degree": -0.0015,
        "broadening_per_degree": 0.001,
    },
    "water_free": {
        "range": (1380, 1420),
        "shift_per_degree": -0.10,
        "intensity_per_degree": 0.003,
        "broadening_per_degree": 0.0008,
    },
    "water_bound": {
        "range": (1440, 1500),
        "shift_per_degree": -0.35,
        "intensity_per_degree": -0.004,
        "broadening_per_degree": 0.0015,
    },
}

class TemperatureAugmenter(SpectraTransformerMixin):
    """
    Simulate temperature-induced spectral changes for data augmentation.

    Temperature affects NIR spectra through:
    - Peak position shifts (especially O-H, N-H bands)
    - Intensity changes (hydrogen bonding disruption)
    - Band broadening (thermal motion)

    This operator applies region-specific temperature effects based on
    literature values for NIR spectroscopy.

    Parameters
    ----------
    temperature_delta : float, default=5.0
        Temperature change from reference (°C). Positive = heating.
    temperature_range : tuple of (float, float), optional
        If provided, randomly sample temperature_delta from this range
        for each sample. Overrides temperature_delta parameter.
    reference_temperature : float, default=25.0
        Reference temperature for the input spectra (°C).
    enable_shift : bool, default=True
        Apply peak position shifts.
    enable_intensity : bool, default=True
        Apply intensity changes.
    enable_broadening : bool, default=True
        Apply band broadening.
    region_specific : bool, default=True
        Apply region-specific effects (recommended). If False, applies
        uniform average effects across all wavelengths.
    random_state : int, optional
        Random seed for reproducibility.

    Attributes
    ----------
    _requires_wavelengths : bool
        Always True - this operator requires wavelength information.

    Examples
    --------
    >>> from nirs4all.operators.augmentation import TemperatureAugmenter
    >>> aug = TemperatureAugmenter(temperature_delta=10.0)
    >>> X_aug = aug.transform(X, wavelengths=wavelengths)

    >>> # Random temperature variation in pipeline
    >>> aug = TemperatureAugmenter(temperature_range=(-5, 10))
    >>> pipeline = [aug, PLSRegression(10)]

    References
    ----------
    - Maeda et al. (1995). JNIR Spectroscopy, 3(4), 191-201.
    - Segtnan et al. (2001). Analytical Chemistry, 73(13), 3153-3161.
    """

    _webapp_meta = {
        "category": "environmental",
        "tier": "advanced",
        "tags": ["temperature", "environmental", "physical", "augmentation"],
    }

    _requires_wavelengths: bool = True

    def __init__(
        self,
        temperature_delta: float = 5.0,
        temperature_range: tuple[float, float] | None = None,
        reference_temperature: float = 25.0,
        enable_shift: bool = True,
        enable_intensity: bool = True,
        enable_broadening: bool = True,
        region_specific: bool = True,
        random_state: int | None = None,
    ):
        self.temperature_delta = temperature_delta
        self.temperature_range = temperature_range
        self.reference_temperature = reference_temperature
        self.enable_shift = enable_shift
        self.enable_intensity = enable_intensity
        self.enable_broadening = enable_broadening
        self.region_specific = region_specific
        self.random_state = random_state

    def _transform_impl(
        self, X: np.ndarray, wavelengths: np.ndarray
    ) -> np.ndarray:
        """
        Apply temperature effects to spectra.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Input spectra.
        wavelengths : ndarray of shape (n_features,)
            Wavelength array in nm.

        Returns
        -------
        X_transformed : ndarray of shape (n_samples, n_features)
            Spectra with temperature effects applied.
        """
        rng = np.random.default_rng(self.random_state)
        X, wavelengths, inverse = _ordered_warp_inputs(X, wavelengths)
        n_samples = X.shape[0]
        result = X.copy()

        # Determine temperature delta for each sample
        delta_temps = np.asarray(rng.uniform(self.temperature_range[0], self.temperature_range[1], n_samples) if self.temperature_range is not None else np.full(n_samples, self.temperature_delta))

        # Apply effects to each sample
        for i in range(n_samples):
            delta_t = float(delta_temps[i])
            if abs(delta_t) < 0.01:
                continue

            if self.region_specific:
                result[i] = self._apply_region_specific(
                    result[i], wavelengths, delta_t
                )
            else:
                result[i] = self._apply_uniform(result[i], wavelengths, delta_t)

        return result[:, inverse] if inverse is not None else result

    def _apply_region_specific(
        self,
        spectrum: np.ndarray,
        wavelengths: np.ndarray,
        delta_temp: float
    ) -> np.ndarray:
        """Apply region-specific temperature effects."""
        result = spectrum.copy()

        for _region_name, params in TEMPERATURE_REGION_PARAMS.items():
            wl_min, wl_max = params["range"]
            mask = (wavelengths >= wl_min) & (wavelengths <= wl_max)

            if not np.any(mask):
                continue

            weights = self._create_region_weights(wavelengths, wl_min, wl_max)

            # Apply wavelength shift
            if self.enable_shift:
                shift = params["shift_per_degree"] * delta_temp
                result = self._apply_wavelength_shift(result, wavelengths, shift, weights)

            # Apply intensity change
            if self.enable_intensity:
                intensity_factor = 1.0 + params["intensity_per_degree"] * delta_temp
                result = result * (1 + (intensity_factor - 1) * weights)

            # Apply broadening
            if self.enable_broadening and params["broadening_per_degree"] != 0:
                broadening_factor = 1.0 + params["broadening_per_degree"] * delta_temp
                if broadening_factor > 1.0:
                    result = self._apply_broadening(result, broadening_factor, weights)

        return result

    def _apply_uniform(
        self,
        spectrum: np.ndarray,
        wavelengths: np.ndarray,
        delta_temp: float
    ) -> np.ndarray:
        """Apply uniform temperature effect across all wavelengths."""
        result = spectrum.copy()

        # Average parameters across all regions
        avg_shift = np.mean([p["shift_per_degree"] for p in TEMPERATURE_REGION_PARAMS.values()])
        avg_intensity = np.mean([p["intensity_per_degree"] for p in TEMPERATURE_REGION_PARAMS.values()])
        avg_broadening = np.mean([p["broadening_per_degree"] for p in TEMPERATURE_REGION_PARAMS.values()])

        # Apply shift
        if self.enable_shift:
            shift = avg_shift * delta_temp
            result = np.interp(wavelengths, wavelengths + shift, result)

        # Apply intensity change
        if self.enable_intensity:
            intensity_factor = 1.0 + avg_intensity * delta_temp
            result = result * intensity_factor

        # Apply broadening
        if self.enable_broadening:
            broadening_factor = 1.0 + avg_broadening * delta_temp
            if broadening_factor > 1.0:
                sigma = (broadening_factor - 1.0) * 5
                if sigma > 0.1:
                    result = gaussian_filter1d(result, sigma)

        return result

    def _create_region_weights(
        self,
        wavelengths: np.ndarray,
        wl_min: float,
        wl_max: float,
        edge_width: float = 20.0
    ) -> np.ndarray:
        """Create smooth weights for a spectral region using sigmoid transitions."""
        k = 10.0 / edge_width
        rising = 1.0 / (1.0 + np.exp(-k * (wavelengths - wl_min)))
        falling = 1.0 / (1.0 + np.exp(k * (wavelengths - wl_max)))
        return np.asarray(rising * falling)

    def _apply_wavelength_shift(
        self,
        spectrum: np.ndarray,
        wavelengths: np.ndarray,
        shift: float,
        weights: np.ndarray
    ) -> np.ndarray:
        """Apply weighted wavelength shift."""
        shifted_wl = wavelengths + shift * weights
        return np.asarray(np.interp(wavelengths, shifted_wl, spectrum))

    def _apply_broadening(
        self,
        spectrum: np.ndarray,
        factor: float,
        weights: np.ndarray
    ) -> np.ndarray:
        """Apply weighted spectral broadening."""
        sigma = (factor - 1.0) * 3.0
        if sigma < 0.1:
            return spectrum
        broadened = gaussian_filter1d(spectrum, sigma)
        return np.asarray(spectrum * (1 - weights) + broadened * weights)


__all__ = [
    "TemperatureAugmenter",
    "TEMPERATURE_REGION_PARAMS",
]
