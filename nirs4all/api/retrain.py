"""Train the recipe of a model again."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from nirs4all_core import FittedModel, NativePipeline, RunResult

from .core_model import core_model
from .core_model import retrain as retrain_on_core


def retrain(source: RunResult | NativePipeline | FittedModel | Mapping[str, Any] | str | Path, data: Any, *, mode: str = "full", new_model: Any = None, **options: Any) -> RunResult | FittedModel:
    """Train the recipe of a model on new data.

    Args:
        source: The result of :func:`nirs4all.run`, one of its rows, or its ``.n4a`` file.
        data: The new training data, as for :func:`nirs4all.run`.
        mode: ``"full"`` runs the complete recipe again, with its folds, variants and search. ``"transfer"`` keeps the fitted steps
            before the model, and fits the model on all the rows, without scores.
        new_model: Another model for ``"transfer"``.
        **options: ``random_state``, the seed of the new run. A transfer draws nothing and refuses it.

    Returns:
        A ``RunResult`` for a full training. A transfer gives the model, with ``predict`` and ``export``.

    Example:
        >>> again = nirs4all.retrain("model.n4a", (X_new, y_new))
    """
    if isinstance(source, (str, Path)) and not Path(source).exists():
        raise FileNotFoundError(f"There is no model file `{source}`.")
    fitted = core_model(source)
    if fitted is None:
        raise ValueError("`retrain` reads the result of `nirs4all.run`, one of its rows, or a `.n4a` file of `result.export` of nirs4all 1.11 or later.")
    return retrain_on_core(fitted, data, options, mode=mode, new_model=new_model)
