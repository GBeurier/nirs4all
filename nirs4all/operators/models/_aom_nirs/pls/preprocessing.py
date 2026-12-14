"""Fold-local AOM branch recipes and extended MSC."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_array, check_is_fitted


class PreprocessingPipeline:
    """Bind a named AOM branch to Core's reusable Methods pipeline."""

    def __init__(self, name: str, *steps: str | dict) -> None:
        self.name = self.signature = name
        self.steps = list(steps)

    def fit(self, X: np.ndarray, y=None) -> PreprocessingPipeline:
        from nirs4all_core import N4mRolePipeline

        self.fitted_ = N4mRolePipeline.fit_recipe({"pipeline": self.steps}, X, y)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.fitted_.transform(X), dtype=float)

    def fit_transform(self, X: np.ndarray, y=None) -> np.ndarray:
        return self.fit(X, y).transform(X)


class ExtendedMSC(TransformerMixin, BaseEstimator):
    """Extended Multiplicative Scatter Correction (EMSC).

    Vendored from `nirs4all.operators.transforms.nirs.ExtendedMultiplicativeScatterCorrection`.
    EMSC extends MSC by including polynomial terms to model chemical
    and physical light-scattering effects.

    Parameters
    ----------
    degree : int, default=2
        Degree of polynomial used to model interference.
    scale : bool, default=True
        Retained for parameter compatibility. Correction uses raw spectra
        for both settings, as column centering would destroy the reference.
    copy : bool, default=True
        Whether to copy input data.
    """

    def __init__(self, degree: int = 2, scale: bool = True, *, copy: bool = True):
        self.degree = int(degree)
        self.scale = bool(scale)
        self.copy = bool(copy)

    def _reset(self):
        for attr in ("scaler_", "reference_", "wavelengths_", "design_matrix_"):
            if hasattr(self, attr):
                delattr(self, attr)

    def fit(self, X, y=None):
        self._reset()
        return self.partial_fit(X, y)

    def partial_fit(self, X, y=None):
        X = check_array(X, dtype=float)
        if not isinstance(self.degree, (int, np.integer)) or self.degree < 0:
            raise ValueError("degree must be a non-negative integer")
        # Centering columns before computing the mean destroys the reference.
        # Fit the raw mean and a well-conditioned polynomial baseline instead.
        self.reference_ = np.mean(X, axis=0)
        self.wavelengths_ = np.linspace(-1.0, 1.0, X.shape[1])
        polynomial = np.polynomial.polynomial.polyvander(self.wavelengths_, self.degree)
        self.design_matrix_ = np.column_stack([self.reference_, polynomial])
        if np.linalg.matrix_rank(self.design_matrix_) < self.design_matrix_.shape[1]:
            raise ValueError("EMSC reference must be independent of the polynomial baseline")
        return self

    def transform(self, X):
        check_is_fitted(self, "design_matrix_")
        X_transformed = check_array(X, dtype=float, copy=self.copy)
        if X_transformed.shape[1] != len(self.reference_):
            raise ValueError("Transform has a different number of features than the fitted EMSC reference")
        coefficients = np.linalg.lstsq(self.design_matrix_, X_transformed.T, rcond=None)[0]
        slopes = coefficients[0]
        if np.any(np.abs(slopes) <= np.finfo(float).eps):
            raise ValueError("EMSC cannot correct a spectrum with zero multiplicative coefficient")
        baseline = (self.design_matrix_[:, 1:] @ coefficients[1:]).T
        X_transformed -= baseline
        X_transformed /= slopes[:, None]
        return X_transformed

    def _more_tags(self):
        return {"allow_nan": False}
