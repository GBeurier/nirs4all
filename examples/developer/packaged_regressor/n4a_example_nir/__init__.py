"""A short-lived model for one fit or one RAW hydration."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

    from nirs4all.pipeline.dagml._model_process import Features


class NirRidge:
    """Ridge on one complete NIR spectrum per sample and a single target y."""

    def __init__(self, params: dict[str, Any], schema: dict[str, Any]) -> None:
        from n4m.roles import Ridge

        alpha = params.get("alpha")
        if set(params) != {"alpha"} or not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("Expected one finite positive alpha")
        if schema["representation_id"] != "signal_1d":
            raise ValueError("Expected a one-dimensional spectrum")
        self.width = schema["shape"][1]
        self.model = Ridge(alpha=alpha)

    def fit(self, x: Features, y: np.ndarray) -> None:
        self.model.fit(x.values, y)

    def predict(self, x: Features) -> dict[str, float]:
        values = self.model.predict(x.values).ravel().tolist()
        return dict(zip(x.sample_ids, values, strict=True))

    def export_state(self) -> bytes:
        return bytes(self.model.to_n4me())

    def restore_state(self, state: bytes) -> None:
        from n4m.roles import Ridge

        restored = Ridge.from_n4me(state)
        if (not isinstance(restored, Ridge) or restored.get_params() != self.model.get_params()
                or restored.n_features_in_ != self.width or restored.n_outputs_ != 1):
            raise ValueError("N4ME state does not match the declared Ridge model")
        self.model = restored

    def close(self) -> None:
        # The Methods role owns the native handle and releases it on destruction.
        del self.model
