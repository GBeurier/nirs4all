"""SNV with the output type of nirs4all 1.10, for tests that compare a run with a measurement of 1.10 or with the old engine."""

from typing import Any

import numpy as np
from n4m import roles
from sklearn.base import BaseEstimator, TransformerMixin


class HistoricalSNV(TransformerMixin, BaseEstimator):
    """``roles.SNV``, rounded to the type of its input. Those measurements were made on float32 spectra."""

    _stateless = True

    def fit(self, X: Any, y: Any = None) -> "HistoricalSNV":  # noqa: ARG002
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X: Any) -> np.ndarray:
        return roles.SNV().fit_transform(X).astype(np.asarray(X).dtype)
