"""The columns of new rows that hold the bands of a training."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ._models import Model
from ._native_pipeline import _invoke, _record, _warned, in_frames, lent
from ._results import Results


def _sources(data: Any) -> Any:
    """A dataset, or the list of its sources without their values."""
    return data if isinstance(data, list) else _record(data)


def training_columns(data: Any, trained: Model | Results | Any) -> list[np.ndarray]:
    """For each source of `data`, the columns that hold the bands of `trained`, in its order.

    `trained` is a model, some results or the dataset of a training. A dataset can also be the list of its sources without their values:
    `name`, `axes`, `shape`, `feature_names`, `axis_units` and `axis_coordinates`. `Model.predict` does this itself with a dataset. Use this
    function to read a matrix as the model does: ``x[:, training_columns(data, model)[0]]``. The bands are found by their
    coordinates or names. A band that `data` lacks is refused, and a warning counts the columns that are left out.
    """
    request = {"given": _sources(data)}
    if isinstance(trained, Results):
        trained = trained._shortcut
    if isinstance(trained, Model):
        text, datasets = in_frames(request)
        answer = json.loads(trained._fitted.training_columns(text, lent(datasets)))
    else:
        named = isinstance(trained, (str, Path)) and not str(trained).lstrip().startswith("{")
        answer = _invoke(None, "training_columns", {**request, "trained": str(Path(trained).resolve()) if named else _sources(trained)})
    return [np.asarray(columns, dtype=int) for columns in _warned(answer)["columns"]]
