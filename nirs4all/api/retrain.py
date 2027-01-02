"""Train the recipe of a model again."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from nirs4all_core._models import Model
from nirs4all_core._results import Results

from .core_model import fitted_model, refuse


def retrain(
    source: Results | Model | str | Path,
    data: Any,
    *,
    mode: str = "full",
    new_model: Any = None,
    random_state: int | None = None,
    **options: Any,
) -> Results | Model:
    """Train the recipe of a model on new data.

    Args:
        source: The result of :func:`nirs4all.run`, one of its models, or its ``.n4a`` file.
        data: The new training data. A full run keeps its folds, repetition and aggregation as in :func:`nirs4all.run`.
        mode: ``"full"`` runs the complete recipe again, with its folds, variants and search. ``"transfer"`` keeps the fitted steps
            before the model, and fits the model on all the rows, without scores.
        new_model: Another model for ``"transfer"``.
        random_state: The seed of the new run. A transfer draws nothing and refuses it.

    Returns:
        The `Results` of a full training, or the `Model` of a transfer.

    Example:
        >>> again = nirs4all.retrain("model.n4a", (X_new, y_new))
    """
    refuse(options)
    return fitted_model(source, "retrain").retrain(data, mode, new_model, random_state)
