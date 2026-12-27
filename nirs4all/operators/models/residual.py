"""A model, and a second one that learns what the first leaves.

DAG-ML predicts the base out of fold, trains the learner on `y - base`, and predicts `base + lam * gate * learner`.

Example:
    >>> from nirs4all.operators.models import ResidualModel
    >>> pipeline = [KFold(5), {"model": ResidualModel(base=PLSRegression(10), learner=RandomForestRegressor())}]

The same step as text can search both stages::

    {"residual": {"base": {"_or_": [PLSRegression(10), Ridge()]}, "learner": RandomForestRegressor()}}
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from sklearn.base import BaseEstimator


class ResidualModel(BaseEstimator):
    """A base model and a learner of its residuals, of any library.

    Args:
        base: The first model.
        learner: The model of the out-of-fold residuals.
        lam: The weight of the learner.
        gate: `"auto"` computes a second weight from 0 to 1 on the out-of-fold residuals. A number fixes it, and False means 1.
        rli_threshold: With `gate="auto"`, the learner has no weight when it explains less of the residuals than this.
        train_params: Training options of the learner, such as `{"epochs": 50}` for a network.
        name: The name of the model in the results.
    """

    def __init__(
        self, base: Any, learner: Any, lam: float = 1.0, gate: Any = "auto", rli_threshold: float = 0.0,
        train_params: dict[str, Any] | None = None, name: str | None = None,
    ) -> None:
        self.base = base
        self.learner = learner
        self.lam = lam
        self.gate = gate
        self.rli_threshold = rli_threshold
        self.train_params = train_params
        self.name = name

    def recipe_steps(self, before: list[Any], step: Mapping[str, Any]) -> list[Any]:
        """Write this model in the language of the recipes: the steps before it, then a `residual` step."""
        if set(step) - {"model", "residual", "name"}:
            raise ValueError("a residual model has no search of its own; write the choices of its base and of its learner with `_or_` in a `residual` step")
        options = {key: getattr(self, key) for key in ("base", "learner", "lam", "gate", "rli_threshold", "train_params")}
        name = step.get("name") or self.name
        if name is None and not isinstance(self.base, Mapping) and not isinstance(self.learner, Mapping):
            name = f"Residual_{type(self.base).__name__}+{type(self.learner).__name__}"
        # Core names each choice of `_or_` after its own models.
        return [*before, {"residual": options | ({"name": name} if name else {})}]
