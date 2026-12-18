"""A fixed one-pass scikit-learn controller with a prediction-only state codec."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import numpy as np
from sklearn.linear_model import SGDRegressor

if TYPE_CHECKING:
    from nirs4all.pipeline.dagml._model_process import Features


class StreamingController:
    """Own one framework instance for exactly one fold, REFIT or hydration."""

    def __init__(self, params: dict[str, Any], schema: dict[str, Any]) -> None:
        if params != {} or schema["representation_id"] != "signal_1d":
            raise ValueError("Expected fixed SGD on a one-dimensional spectrum")
        self.width = schema["shape"][1]
        self.model = SGDRegressor(penalty=None, shuffle=False, random_state=17, learning_rate="constant", eta0=0.001)

    def fit(self, x: Features, y: np.ndarray) -> None:
        """Run one epoch in the signed training order, including the final short batch."""
        if hasattr(self.model, "coef_"):
            raise ValueError("A fitted or restored controller cannot resume training")
        for start in range(0, len(x.sample_ids), 7):
            batch = slice(start, start + 7)
            self.model.partial_fit(np.asarray(x.values[batch], dtype=np.float64), np.asarray(y[batch], dtype=np.float64))

    def predict(self, x: Features) -> dict[str, float]:
        """Key predictions by the supplied IDs, including unseen populations."""
        values = self.model.predict(np.asarray(x.values, dtype=np.float64))
        return dict(zip(x.sample_ids, values.tolist(), strict=True))

    def export_state(self) -> bytes:
        """Save prediction parameters only. Optimizer state is deliberately absent."""
        state = {"coef": self.model.coef_.tolist(), "intercept": self.model.intercept_.item()}
        return json.dumps(state, allow_nan=False, separators=(",", ":")).encode()

    def restore_state(self, state: bytes) -> None:
        """Restore the fitted attributes needed by SGDRegressor.predict without fitting."""
        data = json.loads(state)
        if (hasattr(self.model, "coef_") or not isinstance(data, dict) or set(data) != {"coef", "intercept"}
                or not isinstance(data["coef"], list) or len(data["coef"]) != self.width
                or any(type(value) is not float or not np.isfinite(value) for value in [*data["coef"], data["intercept"]])):
            raise ValueError("Invalid prediction state for this SGD controller")
        self.model.n_features_in_ = self.width
        self.model.coef_ = np.asarray(data["coef"])
        self.model.intercept_ = np.asarray([data["intercept"]])

    def close(self) -> None:
        """Release the estimator on success or failure."""
        del self.model
