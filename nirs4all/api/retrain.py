"""Train the recipe of a model again."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from nirs4all_core import FittedModel, NativePipeline, RunResult, retrain_model

from nirs4all.hosts import PythonHost

from .core_model import core_model, refuse
from .core_run import in_text, item_of, methods_library


def retrain(source: RunResult | NativePipeline | FittedModel | Mapping[str, Any] | str | Path, data: Any, *, mode: str = "full", new_model: Any = None, random_state: int | None = None, **options: Any) -> RunResult | FittedModel:
    """Train the recipe of a model on new data.

    Args:
        source: The result of :func:`nirs4all.run`, one of its rows, or its ``.n4a`` file.
        data: The new training data. A full run keeps its folds, repetition and aggregation as in :func:`nirs4all.run`.
        mode: ``"full"`` runs the complete recipe again, with its folds, variants and search. ``"transfer"`` keeps the fitted steps
            before the model, and fits the model on all the rows, without scores.
        new_model: Another model for ``"transfer"``.
        random_state: The seed of the new run. A transfer draws nothing and refuses it.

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
    refuse(options)
    item = item_of(data)
    record = in_text(item.pop("dataset"))
    if mode == "full" and new_model is None and isinstance(fitted, NativePipeline):
        return RunResult(fitted.retrain(record, random_state=random_state, **item))
    return retrain_model(fitted, record, mode, new_model, random_state=random_state, methods_library_path=methods_library(), host=PythonHost())
