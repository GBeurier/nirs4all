"""The option `tuning` of `nirs4all.run`: a search of Core over the parameters and the choices of the steps.

DAG-ML reads the names of `space`, and Core joins the rows of `score_data` and `calibration_data` and keeps the file of the trials. This
module gives them the arrays and the options of the user.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pandas as pd
from nirs4all_core.methods import UnsupportedRecipe
from nirs4all_io import dataset_item, parent_of_rows

from nirs4all.data.inputs import array_rows, read_dataset

from .core_run import record_of

#: What a group of rows can have, in the order of a tuple.
ROWS = ("X", "y", "sample_ids", "groups", "metadata")
#: How to read a group of rows in a dataset.
SELECTION = {"dataset", "selector", "sample_id_column", "group_column", "metadata_columns", "sample_ids", "groups", "metadata"}


class SearchStopped(RuntimeError):
    """`progress_callback` stopped a search. The trials that finished are in its `storage`."""


class Tuning:
    """One search, as Core reads it: its options, and the rows that it has beside the dataset of the run."""

    def __init__(self, tuning: Any) -> None:
        given = tuning.to_dict() if hasattr(tuning, "to_dict") else tuning
        if not isinstance(given, Mapping):
            raise TypeError("`tuning` is a mapping of options.")
        given = {key: value for key, value in given.items() if value is not None}
        self._callback = given.pop("progress_callback", None)
        if self._callback is not None and not callable(self._callback):
            raise TypeError("`progress_callback` of `tuning` must be a function.")
        self._beside = {part: given.pop(part) for part in ("score_data", "calibration_data") if part in given}
        self.options = given

    def rows_beside(self, item: Mapping[str, Any]) -> dict[str, Any]:
        """The records of `score_data` and `calibration_data`, for a run on the dataset `item`."""
        return {part: _record(f"tuning.{part}", rows, item["dataset"]["dataset"]) for part, rows in self._beside.items()}

    @property
    def follow(self) -> Callable[[dict[str, Any]], None] | None:
        """What Core calls after each trial. The function of the user stops the search when it returns False."""
        callback = self._callback
        if callback is None:
            return None

        def told(checkpoint: dict[str, Any]) -> None:
            if callback({"checkpoint": checkpoint}) is False:
                raise SearchStopped(f"`progress_callback` returned False, so the search is cancelled between trials, after {len(checkpoint['trials'])} of them.")

        return told


def _known(given: Mapping[str, Any], known: set[str], place: str) -> None:
    if other := sorted(set(given) - known):
        raise UnsupportedRecipe(f"Core does not take the option `{other[0]}` of `{place}`. It reads: {', '.join(sorted(known))}.")


def searched_steps(steps: list[Any]) -> list[Any]:
    """The steps under the names that `space` uses. A step of a scikit-learn pipeline is a name and an object."""
    return [{"name": step[0], "step": step[1]} if isinstance(step, tuple) and len(step) == 2 and isinstance(step[0], str) else step for step in steps]


def _record(place: str, data: Any, trained: Mapping[str, Any]) -> dict[str, Any]:
    """The rows of an option as a record, from arrays or from some rows of a dataset. The models decide the task.
    IO joins the measured targets to those of the training rows and Core checks their identity."""
    if isinstance(data, (tuple, list)):
        data = dict(zip(ROWS, data, strict=False)) if 2 <= len(data) <= len(ROWS) else {}
    if not (isinstance(data, Mapping) and ("X" in data or "selector" in data)):
        raise ValueError(f"`{place}` takes arrays, as `(X, y)` or a mapping with `X` and `y`, or `{{'dataset': ..., 'selector': ...}}`.")
    sources, origin = None, {}
    if "dataset" in data:
        _known(data, SELECTION, place)
        dataset, selector = read_dataset(data["dataset"]), dict(data["selector"])
        sources = dataset.declared()[0]["sources"]
        request = {key: data[key] for key in ("sample_id_column", "group_column") if data.get(key) is not None}
        if data.get("sample_ids") is not None:
            request["sample_ids"] = list(map(str, data["sample_ids"]))
        if (columns := data.get("metadata_columns")) is not None:
            request["metadata_columns"] = [columns] if isinstance(columns, str) else list(columns)
        selected = dataset._view.ask("measured_rows", {"selector": dataset._selector(selector), **request})
        parent = parent_of_rows(record_of(dataset), selected.get("original_ids", selected["sample_ids"]))
        origin = {"parent": parent, "numbered_rows": selected["numbered_rows"]}
        data = {
            "X": dataset.x(selector, concat_source=False, include_augmented=False),
            "y": dataset.y({**selector, "y": "raw"}, include_augmented=False),
            **{name: selected[name] for name in ("sample_ids", "groups", "metadata") if name in selected},
            **{name: data[name] for name in ("groups", "metadata") if data.get(name) is not None},
        }
    _known(data, set(ROWS), place)
    if data.get("X") is None or data.get("y") is None:
        raise UnsupportedRecipe(f"`{place}` needs its features `X` and its target `y`: Core computes the scores itself.")
    given = {name: data.get(name) for name in ("sample_ids", "groups", "metadata")}
    if isinstance(given["metadata"], (list, tuple)):  # One mapping for each row.
        given["metadata"] = pd.DataFrame(given["metadata"], dtype=object)
    several = isinstance(data["X"], list) and np.ndim(data["X"][0]) == 2
    rows, matrices = array_rows(data["X"] if several else np.asarray(data["X"], dtype=float), data["y"], name="dataset", **given)
    if sources is not None:  # The trained model checks the bands of new rows.
        rows["sources"] = [{**source, "shape": matrix.shape} for source, matrix in zip(sources, matrices, strict=True)]
    return {**dataset_item(rows, matrices)["dataset"], **origin}
