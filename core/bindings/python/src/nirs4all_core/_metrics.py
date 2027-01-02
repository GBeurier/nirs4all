"""The metrics of the user: a function, a scorer of scikit-learn, a metric of PyTorch or of Keras, or an object with `score`."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from functools import partial
from typing import Any


def name_of(metric: Any) -> str:
    """The name of a metric in the results: the one of its function, or of its class."""
    function = getattr(metric, "_score_func", metric)
    function = getattr(function, "func", function)
    name = getattr(function, "__name__", None) or type(function).__name__
    return name if name.isidentifier() else "metric"  # A `lambda` has no name.


def made(metric: Any, params: Mapping[str, Any]) -> Any:
    """The metric with the parameters that the recipe gives: a class makes its object."""
    return metric(**params) if isinstance(metric, type) else partial(metric, **params) if params else metric


def value_of(metric: Any, rows: Mapping[str, Any], predicted: bytes, measured: bytes) -> float | None:
    """What a metric gives for these rows, or None when it is no finite number.

    A function takes the measured values, then the predicted ones. With one target they have one dimension. Classes are
    their names when `rows` has `class_names`, else whole numbers.
    """
    import numpy as np

    x, y = (np.frombuffer(block, dtype="=f8").reshape(rows[name]) for name, block in (("x", predicted), ("y", measured)))
    if names := rows.get("class_names"):
        x, y = _named(x, names), _named(y, names)
    given = _call(metric, y, x)
    given = np.asarray(given.detach().cpu() if hasattr(given, "detach") else given, dtype=float)
    if given.size != 1:
        raise ValueError(f"the metric `{name_of(metric)}` gave {given.size} values: it must give one number")
    value = float(given.reshape(-1)[0])
    return value if math.isfinite(value) else None


def _named(codes: Any, names: Sequence[Sequence[str]]) -> Any:
    import numpy as np

    return np.column_stack([np.asarray(own, dtype=object)[codes[:, at].astype(int)] for at, own in enumerate(names)])


def _call(metric: Any, measured: Any, predicted: Any) -> Any:
    """Call a metric in the way of its library."""
    if hasattr(metric, "update_state") and hasattr(metric, "result"):  # Keras reads a table, also for one target.
        metric.reset_state()
        metric.update_state(measured, predicted)
        return metric.result()
    if measured.shape[1] == 1:
        measured, predicted = measured[:, 0], predicted[:, 0]
    if hasattr(metric, "_score_func"):  # A scorer of scikit-learn calls a model, and the run already has its predictions.
        reads = getattr(metric, "_response_method", "predict")
        if "predict" not in (reads if isinstance(reads, (list, tuple)) else (reads,)) and reads not in (None, "default"):
            raise ValueError(f"the scorer `{name_of(metric)}` reads `{reads}`, and a metric receives the predictions: use a scorer of `predict`")
        return metric._sign * metric._score_func(measured, predicted, **metric._kwargs)
    if any(base.__name__ == "Module" and base.__module__.startswith("torch.") for base in type(metric).__mro__):
        import torch

        # Both blocks are read-only, which a tensor is not.
        predicted, measured = (torch.from_numpy(values.copy()) for values in (predicted, measured))
        if hasattr(metric, "compute"):
            metric.reset()
            metric.update(predicted, measured)
            return metric.compute()
        return metric(predicted, measured)
    return metric.score(measured, predicted) if hasattr(metric, "score") else metric(measured, predicted)
