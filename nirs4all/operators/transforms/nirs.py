
import numpy as np
import scipy
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils import check_array
from sklearn.utils.validation import check_is_fitted


def savgol(
    spectra: np.ndarray,
    window_length: int = 11,
    polyorder: int = 3,
    deriv: int = 0,
    delta: float = 1.0,
) -> np.ndarray:
    """
    Perform Savitzky–Golay filtering on the data (also calculates derivatives).
    Methods owns the filter; the last-axis and dtype conventions match SciPy.

    Args:
        spectra (numpy.ndarray): NIRS data matrix.
        window_length (int): Size of the filter window in samples (default 11).
        polyorder (int): Order of the polynomial estimation (default 3).
        deriv (int): Order of the derivation (default 0).
        delta (float): Sampling distance of the data.

    Returns:
        numpy.ndarray: NIRS data smoothed with Savitzky-Golay filtering.
    """
    from n4m.transform.smoothing import SavitzkyGolay as MethodsSavitzkyGolay

    spectra = np.asarray(spectra)
    if window_length > spectra.shape[-1]:
        raise ValueError("If mode is 'interp', window_length must be less than or equal to the size of x.")
    result = MethodsSavitzkyGolay(
        window_length=window_length, polyorder=polyorder, deriv=deriv,
        delta=delta, mode="interp", cval=0.0,
    ).transform(spectra.reshape(-1, spectra.shape[-1]))
    dtype = np.float32 if spectra.dtype == np.float32 else np.float64
    return np.asarray(result, dtype=dtype).reshape(spectra.shape)

class SavitzkyGolay(TransformerMixin, BaseEstimator):
    """
    A class for smoothing and differentiating data using the Savitzky-Golay filter.

    Parameters:
    -----------
    window_length : int, optional (default=11)
        The length of the window used for smoothing.
    polyorder : int, optional (default=3)
        The order of the polynomial used for fitting the samples within the window.
    deriv : int, optional (default=0)
        The order of the derivative to compute.
    delta : float, optional (default=1.0)
        The sampling distance of the data.
    copy : bool, optional (default=True)
        Whether to copy the input data.

    Methods:
    --------
    fit(X, y=None)
        Fits the transformer to the data X.
    transform(X, copy=None)
        Applies the Savitzky-Golay filter to the data X.
    """

    _webapp_meta = {
        "category": "smoothing",
        "tier": "core",
        "tags": ["smoothing", "derivatives", "noise-reduction", "savitzky-golay"],
    }

    _stateless = True

    def __init__(
        self,
        window_length: int = 11,
        polyorder: int = 3,
        deriv: int = 0,
        delta: float = 1.0,
        *,
        copy: bool = True
    ):
        self.copy = copy
        self.window_length = window_length
        self.polyorder = polyorder
        self.deriv = deriv
        self.delta = delta

    def _reset(self):
        pass

    def fit(self, X, y=None):
        """
        Verify the X data compliance with Savitzky-Golay filter.

        Parameters
        ----------
        X : array-like
            The data to transform.
        y : None
            Ignored.

        Raises
        ------
        ValueError
            If the input X is a sparse matrix.

        Returns
        -------
        SavitzkyGolay
            The fitted object.
        """
        if scipy.sparse.issparse(X):
            raise ValueError("SavitzkyGolay does not support scipy.sparse input")
        return self

    def transform(self, X, copy=None):
        """
        Apply the Savitzky-Golay filter to the data X.

        Parameters
        ----------
        X : array-like
            The data to transform.
        copy : bool or None, optional
            Whether to copy the input data.

        Returns
        -------
        numpy.ndarray
            The transformed data.
        """
        if scipy.sparse.issparse(X):
            raise ValueError('Sparse matrices not supported!"')

        # X = self._validate_data(
        #     X, reset=False, copy=self.copy, dtype=FLOAT_DTYPES, estimator=self
        # )

        return savgol(
            X,
            window_length=self.window_length,
            polyorder=self.polyorder,
            deriv=self.deriv,
            delta=self.delta,
        )

    def _more_tags(self):
        return {"allow_nan": False}


class ExtendedMultiplicativeScatterCorrection(TransformerMixin, BaseEstimator):
    """
    Extended Multiplicative Scatter Correction (EMSC).

    EMSC extends MSC by including polynomial terms to model chemical
    and physical light scattering effects.

    Parameters
    ----------
    degree : int, default=2
        Degree of polynomial for modeling interference.
    scale : bool, default=True
        Retained for parameter compatibility. Correction uses raw spectra
        for both settings, as column centering would destroy the reference.
    copy : bool, default=True
        Whether to copy input data.
    """

    _webapp_meta = {
        "category": "scatter-correction",
        "tier": "standard",
        "tags": ["scatter-correction", "emsc", "baseline", "polynomial"],
    }

    def __init__(self, degree: int = 2, scale: bool = True, *, copy: bool = True):
        self.copy = copy
        self.scale = scale
        self.degree = degree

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


# =============================================================================
# PyBaselines Wrapper - General baseline correction
# =============================================================================

# Registry of available pybaselines methods organized by category
PYBASELINES_METHODS = {
    # Whittaker-based methods
    'asls': ('whittaker', 'asls'),           # Asymmetric Least Squares
    'iasls': ('whittaker', 'iasls'),         # Improved Asymmetric Least Squares
    'airpls': ('whittaker', 'airpls'),       # Adaptive Iteratively Reweighted PLS
    'arpls': ('whittaker', 'arpls'),         # Asymmetrically Reweighted PLS
    'drpls': ('whittaker', 'drpls'),         # Doubly Reweighted PLS
    'iarpls': ('whittaker', 'iarpls'),       # Improved ARPLS
    'aspls': ('whittaker', 'aspls'),         # Adaptive Smoothness PLS
    'psalsa': ('whittaker', 'psalsa'),       # Peaked Signal's Asymmetric Least Squares
    'derpsalsa': ('whittaker', 'derpsalsa'), # Derivative PSALSA

    # Polynomial methods
    'poly': ('polynomial', 'poly'),           # Regular polynomial
    'modpoly': ('polynomial', 'modpoly'),     # Modified polynomial
    'imodpoly': ('polynomial', 'imodpoly'),   # Improved modified polynomial
    'penalized_poly': ('polynomial', 'penalized_poly'),  # Penalized polynomial
    'loess': ('polynomial', 'loess'),         # Locally estimated scatterplot smoothing
    'quant_reg': ('polynomial', 'quant_reg'), # Quantile regression

    # Morphological methods
    'mor': ('morphological', 'mor'),           # Morphological
    'imor': ('morphological', 'imor'),         # Improved morphological
    'mormol': ('morphological', 'mormol'),     # Morphological and mollified
    'amormol': ('morphological', 'amormol'),   # Averaging morphological and mollified
    'rolling_ball': ('morphological', 'rolling_ball'),  # Rolling ball
    'mwmv': ('morphological', 'mwmv'),         # Moving window minimum value
    'tophat': ('morphological', 'tophat'),     # Top-hat transform
    'mpspline': ('morphological', 'mpspline'), # Morphological penalized spline
    'jbcd': ('morphological', 'jbcd'),         # Joint baseline correction and denoising

    # Spline methods
    'mixture_model': ('spline', 'mixture_model'),  # Mixture model
    'irsqr': ('spline', 'irsqr'),                  # Iteratively reweighted spline quantile regression
    'corner_cutting': ('spline', 'corner_cutting'),  # Corner-cutting
    'pspline_asls': ('spline', 'pspline_asls'),    # Penalized spline ASLS
    'pspline_iasls': ('spline', 'pspline_iasls'),  # Penalized spline IASLS
    'pspline_airpls': ('spline', 'pspline_airpls'),  # Penalized spline airPLS
    'pspline_arpls': ('spline', 'pspline_arpls'),  # Penalized spline arPLS
    'pspline_drpls': ('spline', 'pspline_drpls'),  # Penalized spline drPLS
    'pspline_iarpls': ('spline', 'pspline_iarpls'),  # Penalized spline iarPLS
    'pspline_aspls': ('spline', 'pspline_aspls'),  # Penalized spline asPLS
    'pspline_psalsa': ('spline', 'pspline_psalsa'),  # Penalized spline PSALSA
    'pspline_derpsalsa': ('spline', 'pspline_derpsalsa'),  # Penalized spline derPSALSA

    # Smooth methods
    'noise_median': ('smooth', 'noise_median'),    # Noise median
    'snip': ('smooth', 'snip'),                    # Statistics-sensitive Non-linear Iterative Peak-clipping
    'swima': ('smooth', 'swima'),                  # Small-Window Moving Average
    'ipsa': ('smooth', 'ipsa'),                    # Iterative Polynomial Smoothing Algorithm

    # Classification methods (require training data or special handling)
    'dietrich': ('classification', 'dietrich'),    # Dietrich's method
    'golotvin': ('classification', 'golotvin'),    # Golotvin's method
    'std_distribution': ('classification', 'std_distribution'),  # Standard distribution
    'fastchrom': ('classification', 'fastchrom'),  # FastChrom
    'cwt_br': ('classification', 'cwt_br'),        # Continuous wavelet transform

    # Optimizers (iterative methods)
    'collab_pls': ('optimizers', 'collab_pls'),            # Collaborative PLS
    'optimize_extended_range': ('optimizers', 'optimize_extended_range'),
    'adaptive_minmax': ('optimizers', 'adaptive_minmax'),  # Adaptive min-max

    # Misc methods
    'interp_pts': ('misc', 'interp_pts'),          # Interpolation between points
    'beads': ('misc', 'beads'),                    # Baseline estimation and denoising with sparsity
}

def pybaseline_correction(
    spectra: np.ndarray,
    method: str = 'asls',
    **kwargs
) -> np.ndarray:
    """
    Apply baseline correction using pybaselines library.

    This is a general wrapper for all pybaselines methods, allowing
    flexible baseline correction with various algorithms.

    Args:
        spectra (numpy.ndarray): NIRS data matrix (n_samples, n_features).
        method (str): Baseline correction method. Available methods:
            Whittaker: 'asls', 'iasls', 'airpls', 'arpls', 'drpls', 'iarpls',
                      'aspls', 'psalsa', 'derpsalsa'
            Polynomial: 'poly', 'modpoly', 'imodpoly', 'penalized_poly', 'loess', 'quant_reg'
            Morphological: 'mor', 'imor', 'mormol', 'amormol', 'rolling_ball',
                          'mwmv', 'tophat', 'mpspline', 'jbcd'
            Spline: 'mixture_model', 'irsqr', 'corner_cutting', 'pspline_asls', etc.
            Smooth: 'noise_median', 'snip', 'swima', 'ipsa'
            Classification: 'dietrich', 'golotvin', 'std_distribution', 'fastchrom', 'cwt_br'
            Optimizers: 'collab_pls', 'optimize_extended_range', 'adaptive_minmax'
            Misc: 'interp_pts', 'beads'
        **kwargs: Additional parameters passed to the specific baseline method.

    Returns:
        numpy.ndarray: Baseline-corrected spectra with same shape as input.

    Raises:
        ImportError: If pybaselines is not installed.
        ValueError: If an unknown method is specified.

    Examples
    --------
    >>> from nirs4all.operators.transforms.nirs import pybaseline_correction
    >>> corrected = pybaseline_correction(spectra, method='airpls', lam=1e5)
    >>> corrected = pybaseline_correction(spectra, method='imodpoly', poly_order=3)
    >>> corrected = pybaseline_correction(spectra, method='snip', max_half_window=30)
    """
    try:
        import pybaselines
    except ImportError as e:
        raise ImportError(
            "pybaselines is required for baseline correction. "
            "Install it with: pip install pybaselines"
        ) from e

    method_lower = method.lower()
    if method_lower not in PYBASELINES_METHODS:
        available = ', '.join(sorted(PYBASELINES_METHODS.keys()))
        raise ValueError(
            f"Unknown baseline method '{method}'. "
            f"Available methods: {available}"
        )

    module_name, func_name = PYBASELINES_METHODS[method_lower]

    # Import the specific module and function
    module = getattr(pybaselines, module_name)
    baseline_func = getattr(module, func_name)

    corrected = np.empty_like(spectra)
    for i in range(spectra.shape[0]):
        baseline, _ = baseline_func(spectra[i], **kwargs)
        corrected[i] = spectra[i] - baseline

    return corrected

class PyBaselineCorrection(TransformerMixin, BaseEstimator):
    """
    General baseline correction using pybaselines library.

    A flexible wrapper for the pybaselines library that provides access to
    numerous baseline correction algorithms. This transformer allows easy
    integration of any pybaselines method into sklearn pipelines.

    Parameters
    ----------
    method : str, default='asls'
        The baseline correction method to use. Available methods by category:

        **Whittaker-based** (smooth baselines with asymmetric weighting):
            - 'asls': Asymmetric Least Squares
            - 'iasls': Improved Asymmetric Least Squares
            - 'airpls': Adaptive Iteratively Reweighted PLS
            - 'arpls': Asymmetrically Reweighted PLS
            - 'drpls': Doubly Reweighted PLS
            - 'iarpls': Improved ARPLS
            - 'aspls': Adaptive Smoothness PLS
            - 'psalsa': Peaked Signal's Asymmetric Least Squares
            - 'derpsalsa': Derivative PSALSA

        **Polynomial** (polynomial fitting):
            - 'poly': Regular polynomial
            - 'modpoly': Modified polynomial
            - 'imodpoly': Improved modified polynomial
            - 'penalized_poly': Penalized polynomial
            - 'loess': Locally estimated scatterplot smoothing
            - 'quant_reg': Quantile regression

        **Morphological** (morphological operations):
            - 'mor': Morphological
            - 'imor': Improved morphological
            - 'mormol': Morphological and mollified
            - 'amormol': Averaging morphological and mollified
            - 'rolling_ball': Rolling ball algorithm
            - 'mwmv': Moving window minimum value
            - 'tophat': Top-hat transform
            - 'mpspline': Morphological penalized spline
            - 'jbcd': Joint baseline correction and denoising

        **Spline** (spline-based methods):
            - 'mixture_model': Mixture model
            - 'irsqr': Iteratively reweighted spline quantile regression
            - 'corner_cutting': Corner-cutting
            - 'pspline_asls', 'pspline_iasls', 'pspline_airpls', etc.

        **Smooth** (smoothing-based):
            - 'noise_median': Noise median
            - 'snip': Statistics-sensitive Non-linear Iterative Peak-clipping
            - 'swima': Small-Window Moving Average
            - 'ipsa': Iterative Polynomial Smoothing Algorithm

        **Misc**:
            - 'beads': Baseline estimation and denoising with sparsity
            - 'interp_pts': Interpolation between points

    copy : bool, default=True
        Whether to copy input data.
    **method_params : dict
        Additional parameters passed to the specific baseline method.
        Common parameters include:
        - lam (float): Smoothness parameter for Whittaker methods
        - p (float): Asymmetry parameter for ASLS-type methods
        - poly_order (int): Polynomial order for polynomial methods
        - max_half_window (int): Window size for morphological/smooth methods
        - max_iter (int): Maximum iterations
        - tol (float): Convergence tolerance

    Attributes
    ----------
    n_features_in_ : int
        Number of features seen during fit.

    Examples
    --------
    >>> from nirs4all.operators.transforms.nirs import PyBaselineCorrection
    >>> import numpy as np

    Basic usage with ASLS:
    >>> transformer = PyBaselineCorrection(method='asls', lam=1e6, p=0.01)
    >>> corrected = transformer.fit_transform(spectra)

    Using airPLS:
    >>> transformer = PyBaselineCorrection(method='airpls', lam=1e5)
    >>> corrected = transformer.fit_transform(spectra)

    Using improved modified polynomial:
    >>> transformer = PyBaselineCorrection(method='imodpoly', poly_order=3)
    >>> corrected = transformer.fit_transform(spectra)

    Using SNIP for Raman-like data:
    >>> transformer = PyBaselineCorrection(method='snip', max_half_window=40)
    >>> corrected = transformer.fit_transform(spectra)

    Using rolling ball:
    >>> transformer = PyBaselineCorrection(method='rolling_ball', half_window=50)
    >>> corrected = transformer.fit_transform(spectra)

    In a pipeline:
    >>> from sklearn.pipeline import Pipeline
    >>> from sklearn.preprocessing import StandardScaler
    >>> pipeline = Pipeline([
    ...     ('baseline', PyBaselineCorrection(method='airpls', lam=1e5)),
    ...     ('scale', StandardScaler()),
    ... ])

    References
    ----------
    pybaselines documentation: https://pybaselines.readthedocs.io/
    """

    _webapp_meta = {
        "category": "baseline",
        "tier": "standard",
        "tags": ["baseline-correction", "pybaselines", "flexible", "multi-method"],
    }

    def __init__(
        self,
        method: str = 'asls',
        *,
        copy: bool = True,
        **method_params
    ):
        self.method = method
        self.copy = copy
        self.method_params = method_params

    def _reset(self):
        if hasattr(self, 'n_features_in_'):
            del self.n_features_in_

    def fit(self, X, y=None):
        """
        Fit the transformer (validates method and stores number of features).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : None
            Ignored.

        Returns
        -------
        self : PyBaselineCorrection
            Fitted transformer.
        """
        if scipy.sparse.issparse(X):
            raise ValueError("PyBaselineCorrection does not support scipy.sparse input")

        # Validate method
        method_lower = self.method.lower()
        if method_lower not in PYBASELINES_METHODS:
            available = ', '.join(sorted(PYBASELINES_METHODS.keys()))
            raise ValueError(
                f"Unknown baseline method '{self.method}'. "
                f"Available methods: {available}"
            )

        self._reset()
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X, copy=None):
        """
        Apply baseline correction to the data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input spectra.
        copy : bool or None, optional
            Whether to copy the input data.

        Returns
        -------
        X_corrected : ndarray of shape (n_samples, n_features)
            Baseline-corrected spectra.
        """
        check_is_fitted(self, 'n_features_in_')

        if scipy.sparse.issparse(X):
            raise ValueError('Sparse matrices not supported!')

        X_out = X.copy() if self.copy else X

        return pybaseline_correction(X_out, method=self.method, **self.method_params)

    def get_params(self, deep=True):
        """Get parameters for this estimator."""
        params = {
            'method': self.method,
            'copy': self.copy,
        }
        params.update(self.method_params)
        return params

    def set_params(self, **params):
        """Set parameters for this estimator."""
        method = params.pop('method', None)
        copy = params.pop('copy', None)

        if method is not None:
            self.method = method
        if copy is not None:
            self.copy = copy

        self.method_params.update(params)
        return self

    def _more_tags(self):
        return {"allow_nan": False}

    @staticmethod
    def list_methods():
        """
        List all available baseline correction methods.

        Returns
        -------
        dict
            Dictionary with method categories as keys and list of methods as values.
        """
        categories = {}
        for method, (module, _) in PYBASELINES_METHODS.items():
            if module not in categories:
                categories[module] = []
            categories[module].append(method)
        return categories


# Convenience aliases for common methods
