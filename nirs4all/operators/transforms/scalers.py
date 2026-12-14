
import numpy as np
import scipy
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import FunctionTransformer
from sklearn.utils.validation import FLOAT_DTYPES, check_array

IdentityTransformer = FunctionTransformer

class StandardNormalVariate(TransformerMixin, BaseEstimator):
    """Standard Normal Variate (SNV) transformation.

    SNV is a row-wise normalization technique commonly used in spectroscopy
    to remove scatter effects. Each sample (row) is centered and scaled
    independently.

    For each sample: SNV = (X - mean(X)) / std(X)

    Parameters
    ----------
    axis : int, default=1
        Axis along which to compute mean and standard deviation.
        - axis=1: Row-wise (default, standard SNV behavior for spectroscopy)
        - axis=0: Column-wise statistics recomputed within each transform batch.
          Fit is stateless: unlike a train-fitted StandardScaler, results depend
          on prediction batch composition. A single-row batch centers to zero.

    with_mean : bool, default=True
        If True, center the data before scaling.

    with_std : bool, default=True
        If True, scale the data to unit variance.

    ddof : int, default=0
        Delta Degrees of Freedom for standard deviation calculation.

    copy : bool, default=True
        If False, try to avoid a copy and do inplace scaling instead.

    Examples
    --------
    >>> from nirs4all.operators.transforms import StandardNormalVariate
    >>> import numpy as np
    >>> X = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=float)
    >>> snv = StandardNormalVariate()
    >>> X_transformed = snv.fit_transform(X)
    """

    _webapp_meta = {
        "category": "scatter-correction",
        "tier": "core",
        "tags": ["scatter-correction", "snv", "normalization", "row-wise"],
    }

    _stateless = True

    def __init__(self, axis=1, with_mean=True, with_std=True, ddof=0, copy=True):
        self.axis = axis
        self.with_mean = with_mean
        self.with_std = with_std
        self.ddof = ddof
        self.copy = copy

    def fit(self, X, y=None):
        """Fit the StandardNormalVariate transformer.

        For SNV, this is a no-op as the transformation is computed
        within each transform batch along the configured axis.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The training data.

        y : None
            Ignored variable.

        Returns
        -------
        self : object
            Returns the instance itself.
        """
        if scipy.sparse.issparse(X):
            raise TypeError("StandardNormalVariate does not support scipy.sparse input")

        # Validate input
        X = check_array(X, dtype=FLOAT_DTYPES, copy=False)

        # SNV is computed per sample, so no fitting is needed
        # But we validate the axis parameter
        if self.axis not in [0, 1]:
            raise ValueError(f"axis must be 0 or 1, got {self.axis}")

        # A fitted sklearn pipeline slice checks its last transformer even
        # when normalization itself stores no training statistics.
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        """Perform SNV transformation.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input data to be transformed.

        Returns
        -------
        X_transformed : ndarray of shape (n_samples, n_features)
            The transformed data.
        """
        if scipy.sparse.issparse(X):
            raise TypeError("StandardNormalVariate does not support scipy.sparse input")

        X = check_array(X, dtype=FLOAT_DTYPES, copy=self.copy)

        if self.axis not in [0, 1]:
            raise ValueError(f"axis must be 0 or 1, got {self.axis}")
        # Keep undefined scaling explicit even with an older owner runtime.
        if self.with_std and self.ddof >= X.shape[self.axis]:
            raise ValueError("ddof must be smaller than the normalization width when with_std=True")

        from n4m.transform.scatter import SNV as MethodsSNV

        result = MethodsSNV(
            with_mean=bool(self.with_mean), with_std=bool(self.with_std), ddof=self.ddof,
        ).transform(X.T if self.axis == 0 else X)
        if not self.with_mean and not self.with_std:
            # The existing no-op returns the validated buffer, including its
            # alias when copy=False. Active normalization never mutates X.
            return X
        return np.asarray(result.T if self.axis == 0 else result, dtype=X.dtype)

    def fit_transform(self, X, y=None):
        """Fit to data, then transform it.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input data.

        y : None
            Ignored variable.

        Returns
        -------
        X_transformed : ndarray of shape (n_samples, n_features)
            The transformed data.
        """
        return self.fit(X, y).transform(X)

    def _more_tags(self):
        return {"allow_nan": False, "stateless": True}


class RobustStandardNormalVariate(TransformerMixin, BaseEstimator):
    """Robust Standard Normal Variate (RSNV).

    Per-sample robust centering and scaling using median and MAD:
        med = median(X, axis=1, keepdims=True)
        mad = median(|X - med|, axis=1, keepdims=True)
        X'  = (X - med) / (k * mad)

    Parameters
    ----------
    axis : int, default=1
        1 for row-wise (spectroscopy default). 0 for column-wise statistics
        recomputed within each transform batch; fit does not retain calibration
        statistics and a single-row centered batch becomes zero.
    with_center : bool, default=True
        If True, subtract median.
    with_scale : bool, default=True
        If True, divide by k * MAD.
    k : float, default=1.4826
        Consistency constant to make MAD a robust estimator of std
        for Gaussian data.
    copy : bool, default=True
        If False, try in-place.

    Notes
    -----
    - MAD==0 → divide by 1 to avoid NaN.
    """

    _webapp_meta = {
        "category": "scatter-correction",
        "tier": "advanced",
        "tags": ["scatter-correction", "snv", "robust", "median", "mad"],
    }

    _stateless = True

    def __init__(self, axis=1, with_center=True, with_scale=True, k=1.4826, copy=True):
        self.axis = axis
        self.with_center = with_center
        self.with_scale = with_scale
        self.k = k
        self.copy = copy

    def fit(self, X, y=None):
        if scipy.sparse.issparse(X):
            raise TypeError("RSNV does not support scipy.sparse input")

        X = check_array(X, dtype=FLOAT_DTYPES, copy=False)
        if self.axis not in (0, 1):
            raise ValueError("axis must be 0 or 1")
        return self

    def transform(self, X):
        if scipy.sparse.issparse(X):
            raise TypeError("RSNV does not support scipy.sparse input")

        X = check_array(X, dtype=FLOAT_DTYPES, copy=self.copy)

        # choose axis and keepdims for broadcasting
        keep = {"axis": self.axis, "keepdims": True}

        if self.with_center:
            med = np.median(X, **keep)
            X = X - med

        if self.with_scale:
            mad = np.median(np.abs(X), **keep)
            scale = self.k * mad
            scale[scale == 0] = 1.0
            X = X / scale

        return X

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)

    def _more_tags(self):
        return {"allow_nan": False, "stateless": True}


class Derivate(TransformerMixin, BaseEstimator):
    """Finite-difference spectral derivative along wavelengths (axis=1).

    Set axis=0 explicitly for a derivative along samples. That mode depends
    on sample order and batch composition and requires at least two samples.
    delta is the spacing on the selected axis; input arrays are not mutated.
    """

    _webapp_meta = {
        "category": "derivatives",
        "tier": "standard",
        "tags": ["derivative", "gradient", "spectral-math"],
    }

    _stateless = True

    def __init__(self, order=1, delta=1, copy=True, axis=1):
        self.copy = copy
        self.order = order
        self.delta = delta
        self.axis = axis

    def _reset(self):
        pass

    def fit(self, X, y=None):
        if scipy.sparse.issparse(X):
            raise ValueError("SavitzkyGolay does not support scipy.sparse input")
        return self

    def transform(self, X, copy=None):
        if scipy.sparse.issparse(X):
            raise ValueError('Sparse matrices not supported!"')

        X = check_array(X, dtype=FLOAT_DTYPES, copy=self.copy if copy is None else copy)
        if self.axis not in (0, 1):
            raise ValueError("axis must be 0 or 1")
        if not isinstance(self.order, (int, np.integer)) or self.order < 0:
            raise ValueError("order must be a non-negative integer")
        for _ in range(self.order):
            X = np.gradient(X, self.delta, axis=self.axis)
        return X

    def _more_tags(self):
        return {"allow_nan": False}

def derivate(spectra, order=1, delta=1, axis=1):
    """
    Computes Nth order derivatives with the desired spacing using numpy.gradient.

    Parameters
    ----------
    spectra : numpy.ndarray
        NIRS data matrix.
    order : int, optional
        Order of the derivation, by default 1.
    delta : int, optional
        Spacing along the selected axis, by default 1.
    axis : int, default=1
        Wavelength axis (1), or explicit sample-axis derivative (0).

    Returns
    -------
    spectra : numpy.ndarray
        Derived NIR spectra.
    """
    return Derivate(order=order, delta=delta, axis=axis).fit_transform(spectra)
