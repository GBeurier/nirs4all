"""The rows of a ``SpectroDataset`` in the public dataset record that Core reads for its charts."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from nirs4all.data._features.feature_constants import parse_numeric_headers

if TYPE_CHECKING:
    from nirs4all.data.dataset import SpectroDataset

_UNITS = ("cm-1", "nm")


def _array(values: Any) -> dict[str, Any]:
    """An array of the record. A missing number is null."""
    array = np.asarray(values)
    if array.dtype.kind not in "fiu":
        array = array.astype(str)
        return {"dtype": f"<U{max(1, array.dtype.itemsize // 4)}", "shape": list(array.shape), "values": array.tolist()}
    kind = "float64" if array.dtype.kind == "f" else "int64"
    values = np.where(np.isnan(array), None, array) if kind == "float64" and np.isnan(array).any() else array.astype(kind)
    return {"dtype": kind, "shape": list(array.shape), "values": values.tolist()}


def _axis(headers: list[str] | None, width: int) -> list[float] | None:
    """The headers as coordinates, when they are numbers in one direction."""
    axis = parse_numeric_headers(headers)
    if axis is None or len(axis) != width:
        return None
    steps = np.diff(axis)
    return axis.tolist() if (steps > 0).all() or (steps < 0).all() else None


def core_dataset(dataset: SpectroDataset, *, include_excluded: bool = False) -> dict[str, Any]:
    """Convert a dataset to a ``nirs4all.dataset.v1`` record. Each processing of each source is a source of the record."""
    rows = {"include_augmented": True, "include_excluded": include_excluded}
    samples = [int(sample) for sample in dataset._indexer.x_indices({}, **rows)]  # noqa: SLF001
    partitions = dict(dataset._indexer.df.select("sample", "partition").iter_rows())  # noqa: SLF001
    ids = [str(sample) for sample in samples]
    blocks = dataset.x({}, "3d", False, **rows)
    sources = []
    for number, block in enumerate(blocks if isinstance(blocks, list) else [blocks]):
        coordinates, unit = _axis(dataset.headers(number), block.shape[2]), dataset.header_unit(number)
        for at, name in enumerate(dataset.features_processings(number)):
            sources.append({
                "name": f"source {number}, {name}" if dataset.is_multi_source() else name,
                "sample_ids": ids, "representation_id": "signal_1d", "axes": ["sample", "wavelength"], "feature_names": None,
                "axis_units": {"wavelength": unit} if unit in _UNITS else {},
                "axis_coordinates": {} if coordinates is None else {"wavelength": coordinates},
                "array": _array(block[:, at, :].astype(np.float64)),
            })
    target = np.asarray(dataset.y({}, **rows)).reshape(len(ids), -1)
    classes = dataset.is_classification
    target = target.astype(np.int64) if classes and not np.isnan(target).any() and (target == np.floor(target)).all() else target
    measured = None
    if target.dtype.kind == "f" and np.isnan(target).any():
        target, measured = np.nan_to_num(target), ~np.isnan(target)
    return {
        "schema": "nirs4all.dataset.v1", "schema_version": 1, "fold_ids": [None] * len(ids),
        "origin_ids": [str(dataset._indexer.get_origin_for_sample(sample)) for sample in samples],  # noqa: SLF001
        "dataset": {
            "schema": "nirs4all.multimodal-dataset", "schema_version": 1, "name": dataset.name or "dataset", "sample_ids": ids,
            "sources": sources, "y": _array(target), "groups": None, "target_mask": None if measured is None else {"dtype": "bool", "shape": list(measured.shape), "values": measured.tolist()}, "partitions": _array([partitions[sample] for sample in samples]),
            "target_names": ["y"] if target.shape[1] == 1 else [f"y{at}" for at in range(target.shape[1])],
            "task_type": "classification" if classes else "regression",
        },
    }


def core_folds(folds: list[tuple[list[int], list[int]]]) -> dict[str, Any]:
    """The folds of a dataset where Core reads those of a run."""
    sides = ("train_sample_ids", "validation_sample_ids")
    named = [{side: [str(int(row)) for row in rows] for side, rows in zip(sides, fold, strict=True)} for fold in folds]
    return {"training_outcome": {"effective_plan": {"fold_set": {"folds": named}}}}
