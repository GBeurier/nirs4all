"""Operators that fail as told in one fold. Before that they draw from the global generator, as a network does."""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.linear_model import Ridge


def _fail(how, step):
    np.random.random(7)
    if how == step:
        raise ValueError(f"no {step} today.\nSecond line")
    if how == "runtime":
        raise RuntimeError("no fit today")
    if how == "import":
        import a_package_that_is_not_installed  # noqa: F401
    if how == "memory":
        raise MemoryError("no memory")


class FailingModel(RegressorMixin, BaseEstimator):
    """A Ridge that knows the answers. ``without`` is the target of a row: it fails only if its training lacks this row."""

    def __init__(self, how="fit", without=None, alpha=1e-6):
        self.how = how
        self.without = without
        self.alpha = alpha

    def fit(self, X, y):
        self.fails_ = self.without is None or self.without not in np.asarray(y)
        if self.fails_ and self.how in ("fit", "runtime", "import", "memory"):
            _fail(self.how, "fit")
        self.model_ = Ridge(self.alpha).fit(X, y)
        return self

    def predict(self, X):
        if self.fails_:
            _fail(self.how, "predict")
        found = np.asarray(self.model_.predict(X), dtype=float)
        if self.fails_ and self.how in ("nan", "inf"):
            found[0] = float(self.how)
        return found


class FailingTransform(TransformerMixin, BaseEstimator):
    """The identity, for spectra or targets."""

    def __init__(self, how="fit"):
        self.how = how

    def fit(self, X, y=None):
        self.n_features_in_ = np.shape(X)[1]
        _fail(self.how, "fit")
        return self

    def transform(self, X):
        _fail(self.how, "transform")
        return X

    def inverse_transform(self, X):
        _fail(self.how, "inverse_transform")
        return X
