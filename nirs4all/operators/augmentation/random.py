import operator

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class Random_X_Operation(TransformerMixin, BaseEstimator):
    """
    Class for applying random operation on data augmentation.

    Parameters
    ----------
    operator_func : function, optional
        Operator function to be applied. Default is operator.mul.
    operator_range : tuple, optional
        Range for generating random values for the operator. Default is (0.97, 1.03).
    random_state : int or None, optional
        Random seed for reproducibility. Default is None.
    """

    _webapp_meta = {
        "category": "random",
        "tier": "standard",
        "tags": ["random", "operation", "multiplicative", "augmentation"],
    }

    def __init__(self, operator_func=operator.mul, operator_range=(0.97, 1.03), random_state=None):
        self.operator_func = operator_func
        self.operator_range = operator_range
        self.random_state = random_state

    def fit(self, X, y=None, **kwargs):
        self._rng = np.random.default_rng(self.random_state)
        return self

    def transform(self, X, **kwargs):
        """
        Transform the data by applying random operation.

        Parameters
        ----------
        X : ndarray
            Input data to be transformed.

        Returns
        -------
        ndarray
            Transformed data.
        """
        rng = getattr(self, '_rng', np.random.default_rng(self.random_state))
        min_val = self.operator_range[0]
        interval = self.operator_range[1] - self.operator_range[0]

        increment = rng.random(X.shape) * interval + min_val

        new_X = self.operator_func(X, increment)
        # Clip the augmented data within the float32 range
        new_X = np.clip(new_X, -np.finfo(np.float32).max, np.finfo(np.float32).max)

        return new_X
