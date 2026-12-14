import numpy as np
import scipy.interpolate as interpolate
from sklearn.base import BaseEstimator, TransformerMixin


class Spline_X_Perturbations(TransformerMixin, BaseEstimator):
    """
    Class to apply a perturbation to a 1D signal using B-spline interpolation.

    Optimized implementation with pre-generated random parameters.

    Parameters
    ----------
    spline_degree : int, optional
        Degree of the spline. Default is 3 (cubic).
    perturbation_density : float, optional
        Density of perturbation points relative to data size. Default is 0.05.
    perturbation_range : tuple, optional
        Range of perturbation values (min, max). Default is (-10, 10).
    random_state : int or None, optional
        Seed for the random number generator.
    """

    _webapp_meta = {
        "category": "spline",
        "tier": "advanced",
        "tags": ["spline", "x-perturbation", "wavelength-axis", "augmentation"],
    }

    def __init__(self, spline_degree=3, perturbation_density=0.05, perturbation_range=(-10, 10), random_state=None):
        self.spline_degree = spline_degree
        self.perturbation_density = perturbation_density
        self.perturbation_range = perturbation_range
        self.random_state = random_state

    def fit(self, X, y=None, **kwargs):
        self._rng = np.random.default_rng(self.random_state)
        return self

    def transform(self, X, **kwargs):
        """
        Apply a perturbation using B-spline interpolation.

        Optimized with pre-allocated arrays and batch random generation.

        Parameters
        ----------
        X : ndarray
            Input data to be transformed.

        Returns
        -------
        ndarray
            Transformed data.
        """
        if not 0 <= self.perturbation_density <= 1:
            raise ValueError("Perturbation density must be between 0 and 1")

        rng = getattr(self, '_rng', np.random.default_rng(self.random_state))

        n_samples, n_features = X.shape
        x_range = np.arange(n_features)
        result = np.empty_like(X)

        # Get spline representation for first sample to determine perturbation size
        t, c, k = interpolate.splrep(x_range, X[0], s=0, k=self.spline_degree)
        delta_x_size = max(int(np.around(len(t) * self.perturbation_density)), 2)
        delta_x = np.linspace(np.min(x_range), np.max(x_range), delta_x_size)

        # Pre-generate all random perturbations at once
        all_delta_y = rng.uniform(
            self.perturbation_range[0], self.perturbation_range[1],
            size=(n_samples, delta_x_size)
        )

        for i in range(n_samples):
            t_i, c_i, k_i = interpolate.splrep(x_range, X[i], s=0, k=self.spline_degree)
            delta = np.interp(t_i, delta_x, all_delta_y[i])
            t_perturbed = t_i + delta
            perturbed_spline = interpolate.BSpline(t_perturbed, c_i, k_i, extrapolate=True)
            result[i] = perturbed_spline(x_range)

        return result
