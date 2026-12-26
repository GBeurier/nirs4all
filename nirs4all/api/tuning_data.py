"""What a user gives to the option `tuning`: a linear recipe with named steps, and rows from arrays or datasets."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from importlib import import_module
from typing import Any, NamedTuple

import numpy as np
from nirs4all_core.methods import UnsupportedRecipe
from sklearn.pipeline import Pipeline

from nirs4all.data.bands import SourceBands, align_new_data, dataset_bands
from nirs4all.data.inputs import read_dataset

from ._model_rows import labelled_rows, metadata_column

ARRAYS = ("X", "y", "sample_ids", "groups", "metadata")
DATASET = ("dataset", "selector", "sample_id_column", "group_column", "metadata_columns")


class Rows(NamedTuple):
    """Spectra with their targets, and what the user says about each row."""

    X: Any
    y: Any
    sample_ids: Sequence[Any] | None = None
    groups: Sequence[Any] | None = None
    metadata: Any = None


def named_steps(pipeline: Any) -> list[tuple[str, Any]]:
    """The steps of a linear recipe with their names. A step without a name is `step_<position>`, and the last one `model`."""
    if isinstance(pipeline, Mapping) and {"pipeline", "steps"} & pipeline.keys():
        pipeline = pipeline.get("pipeline", pipeline.get("steps"))
    items = list(pipeline) if isinstance(pipeline, (list, tuple)) and not _is_named(pipeline) else [pipeline]
    if len(items) == 1 and isinstance(items[0], Mapping) and isinstance(items[0].get("model"), Pipeline):
        items = [items[0]["model"]]
    if len(items) == 1 and isinstance(items[0], Pipeline):
        items = items[0].steps
    steps = [_named(item, "model" if position == len(items) - 1 else f"step_{position}") for position, item in enumerate(items)]
    if not steps or not hasattr(steps[-1][1], "predict"):
        raise ValueError("`tuning` needs a recipe that ends with a model.")
    names = [name for name, _ in steps]
    if repeated := [name for name in names if names.count(name) > 1 or name == "model" and name is not names[-1]]:
        raise ValueError(f"The steps of a recipe with `tuning` have different names, and `model` is the last one. Rename `{repeated[0]}`.")
    return [(name, step) for name, step in steps if step is not None]


def _is_named(item: Any) -> bool:
    return isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str)


def _named(item: Any, name: str) -> tuple[str, Any]:
    params = None
    if _is_named(item):
        name, item = item
    if isinstance(item, Mapping) and item.keys() == {"kind"} and item["kind"] == "passthrough":
        item = None
    if isinstance(item, Mapping):
        keyword = next((key for key in ("model", "transform", "class") if key in item), "")
        if not keyword or item.keys() - {keyword, "name", "params"}:
            raise UnsupportedRecipe("`tuning` searches a list of transforms that ends with a model. For another recipe, write the choices in it, or `finetune_params` in its model step.")
        name, params, item = item.get("name") or name, item.get("params"), item[keyword]
    if isinstance(item, str) and item != "passthrough":
        module, _, attribute = item.rpartition(".")
        item = getattr(import_module(module), attribute)(**(params or {}))
    elif params:
        raise ValueError(f"The step `{name}` has an object and `params`: give the parameters to the object.")
    return name, None if isinstance(item, str) else item


def rows_of(data: Any, label: str, bands: list[SourceBands] | None = None) -> tuple[Rows, list[SourceBands] | None]:
    """The rows of `data`, and the bands of their dataset. A dataset takes the `bands` of the training data.

    Args:
        data: `(X, y, sample_ids, groups, metadata)`, where the last three can be absent, a mapping with these names, or a mapping
            that names a `dataset` and the `selector` of its rows.
        label: The name of this data in messages.
        bands: The bands of the training data.
    """
    if isinstance(data, (tuple, list)) and 2 <= len(data) <= len(ARRAYS):
        data = dict(zip(ARRAYS, data, strict=False))
    known = DATASET if isinstance(data, Mapping) and "dataset" in data else ARRAYS
    if not isinstance(data, Mapping) or not {"X", "y"} <= data.keys() and not {"dataset", "selector"} <= data.keys():
        raise ValueError(f"The {label} of `tuning` is (X, y), a mapping with X and y, or {{'dataset': data, 'selector': {{'partition': 'train'}}}}.")
    if unknown := sorted(data.keys() - set(known)):
        raise ValueError(f"The {label} of `tuning` does not take `{unknown[0]}`. It takes: {', '.join(known)}.")
    if known is ARRAYS:
        rows = Rows(**{key: value for key, value in data.items() if value is not None})
        if wrong := [key for key in ARRAYS[:4] if getattr(rows, key) is not None and len(getattr(rows, key)) != len(rows.X)]:
            raise ValueError(f"The {label} of `tuning` has {len(rows.X)} rows of X and {len(getattr(rows, wrong[0]))} of `{wrong[0]}`.")
        return rows, None
    dataset = read_dataset(data["dataset"])
    if bands is not None:
        dataset = align_new_data(bands, dataset)
    read = labelled_rows(dataset, data["selector"])
    ids, group = (None if data.get(key) is None else metadata_column(read, data[key]) for key in ("sample_id_column", "group_column"))
    columns = data.get("metadata_columns") or []
    metadata = {name: metadata_column(read, name) for name in ([columns] if isinstance(columns, str) else columns)}
    return Rows(read.X, np.asarray(read.y), ids, group, metadata or None), dataset_bands(dataset)
