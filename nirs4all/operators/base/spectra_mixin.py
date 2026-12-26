"""The base class of a transformer of the user that reads the wavelengths of the spectra."""

from abc import abstractmethod
from typing import Any, Self

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class SpectraTransformerMixin(TransformerMixin, BaseEstimator):
    """A transformer that receives the wavelengths in nm and gives one column for each column of the spectra.

    Write ``_transform_impl``. A run gives the wavelengths of the dataset to ``fit``, and ``transform`` uses them again.
    Elsewhere, pass them: ``step.fit(X, wavelengths=nm)``.

    ``_requires_wavelengths`` is ``True`` when the transformer stops without wavelengths, ``"optional"`` when it also
    works with ``None``, and ``False`` when it never reads them.

    Example:
        >>> class WaterBand(SpectraTransformerMixin):
        ...     def __init__(self, gain=1.5):
        ...         self.gain = gain
        ...
        ...     def _transform_impl(self, X, wavelengths):
        ...         band = (wavelengths > 1400) & (wavelengths < 1500)
        ...         return np.where(band, X * self.gain, X)
    """

    _requires_wavelengths: bool | str = True
    _wavelengths: Any = None

    def fit(self, X: Any, y: Any = None, *, wavelengths: Any = None) -> Self:
        """Keep the wavelengths for ``transform``."""
        self._validate_wavelengths(wavelengths, X.shape[1])
        self._wavelengths = wavelengths
        return self

    def transform(self, X: Any, *, wavelengths: Any = None) -> np.ndarray:
        """Transform the spectra, with the wavelengths of the fit unless others are given."""
        wavelengths = self._wavelengths if wavelengths is None else wavelengths
        self._validate_wavelengths(wavelengths, X.shape[1])
        return self._transform_impl(X, wavelengths)

    def _validate_wavelengths(self, wavelengths: Any, n_features: int) -> None:
        if self._requires_wavelengths is True and wavelengths is None:
            raise ValueError(f"{type(self).__name__} requires wavelengths but none were provided. Give the dataset wavelength headers, or pass `wavelengths`.")
        if wavelengths is not None and len(wavelengths) != n_features:
            raise ValueError(f"wavelengths length {len(wavelengths)} != features {n_features}")

    @abstractmethod
    def _transform_impl(self, X: np.ndarray, wavelengths: Any) -> np.ndarray:
        """The transformed spectra. ``wavelengths`` is an array in nm, or None when they are not required."""
        raise NotImplementedError(f"{type(self).__name__} must implement _transform_impl()")
