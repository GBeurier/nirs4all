"""Strict absorbance conversion with an option to reject non-positive inputs."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from nirs4all.data.signal_type import SignalType, SignalTypeInput, normalize_signal_type


class ToAbsorbance(TransformerMixin, BaseEstimator):
    """
    Convert reflectance or transmittance to absorbance.

    Applies the log transform: A = -log10(X)

    For reflectance, this gives "pseudo-absorbance" which is widely used
    in NIR but is not identical to true absorbance in transmission.

    Parameters
    ----------
    source_type : str or SignalType
        Input signal type. If "auto", attempts to detect.
        Valid: "reflectance", "reflectance%", "transmittance", "transmittance%"
    epsilon : float, default=1e-10
        Small value to add to avoid log(0)
    clip_negative : bool, default=True
        If True, clips values below epsilon before log transform.
        If False, non-positive input raises ValueError and positive values
        are transformed without clipping.

    Attributes
    ----------
    source_type_ : SignalType
        Detected or specified source signal type
    is_percent_ : bool
        Whether source was in percent (requires /100)

    Examples
    --------
    >>> from nirs4all.operators.transforms.signal_conversion import ToAbsorbance
    >>> transformer = ToAbsorbance(source_type="reflectance")
    >>> R = np.array([[0.5, 0.4, 0.3], [0.6, 0.5, 0.4]])
    >>> A = transformer.fit_transform(R)
    >>> # A ≈ [[0.301, 0.398, 0.523], [0.222, 0.301, 0.398]]
    """

    _webapp_meta = {
        "category": "signal-conversion",
        "tier": "standard",
        "tags": ["signal-conversion", "absorbance", "reflectance", "transmittance", "log-transform"],
    }

    _stateless = True

    def __init__(
        self,
        source_type: SignalTypeInput = "reflectance",
        epsilon: float = 1e-10,
        clip_negative: bool = True
    ):
        self.source_type = source_type
        self.epsilon = epsilon
        self.clip_negative = clip_negative

    def fit(self, X, y=None):
        """
        Fit the transformer.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input spectral data
        y : None
            Ignored

        Returns
        -------
        self
        """
        if not np.isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("epsilon must be finite and positive")
        self.source_type_ = normalize_signal_type(self.source_type)

        # Validate source type
        valid_sources = [
            SignalType.REFLECTANCE, SignalType.REFLECTANCE_PERCENT,
            SignalType.TRANSMITTANCE, SignalType.TRANSMITTANCE_PERCENT
        ]
        if self.source_type_ not in valid_sources:
            raise ValueError(
                f"source_type must be one of {[s.value for s in valid_sources]}, "
                f"got '{self.source_type_.value}'"
            )

        self.is_percent_ = self.source_type_.is_percent
        return self

    def transform(self, X, y=None):
        """
        Transform reflectance/transmittance to absorbance.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input spectral data

        Returns
        -------
        X_transformed : ndarray of shape (n_samples, n_features)
            Absorbance values
        """
        X = np.asarray(X, dtype=np.float64)

        # Convert percent to fraction if needed
        if self.is_percent_:
            X = X / 100.0

        # Handle edge cases
        if self.clip_negative:
            X = np.clip(X, self.epsilon, None)
        elif np.any(X <= 0):
            raise ValueError("Non-positive reflectance/transmittance requires clip_negative=True")

        # Apply log transform: A = -log10(X) = log10(1/X)
        A = -np.log10(X)

        return A

    def inverse_transform(self, X, y=None):
        """
        Convert absorbance back to reflectance/transmittance.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Absorbance values

        Returns
        -------
        X_original : ndarray of shape (n_samples, n_features)
            Reflectance or transmittance values
        """
        X = np.asarray(X, dtype=np.float64)

        # Inverse of A = -log10(R) is R = 10^(-A)
        R_or_T = np.power(10.0, -X)

        # Convert back to percent if original was percent
        if self.is_percent_:
            R_or_T = R_or_T * 100.0

        return R_or_T
