"""The option `tuning` of `nirs4all.run`: a search of Core over the parameters and the choices of the steps.

DAG-ML reads the names of `space`, and Core joins the rows of `score_data` and `calibration_data` and keeps the file of the trials. This
module gives them the arrays and the options of the user.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import pandas as pd
from nirs4all_core._native import UnsupportedRecipe
from nirs4all_io import Dataset, typed_metadata
from nirs4all_io.frame import write_message

from nirs4all.data.inputs import read_dataset

from .core_run import dataset_of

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

    def rows_beside(self) -> dict[str, Any]:
        """The datasets of `score_data` and `calibration_data`."""
        return {part: _rows(f"tuning.{part}", rows) for part, rows in self._beside.items()}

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
    """The steps under the names that `space` uses, in the branches and the choices too. A step of a scikit-learn pipeline is a name and an object."""
    def written(step: Any) -> Any:
        if isinstance(step, tuple) and len(step) == 2 and isinstance(step[0], str):
            return {"name": step[0], "step": step[1]}
        if isinstance(step, list):
            return [written(part) for part in step]
        return {key: inside(key, part) for key, part in step.items()} if isinstance(step, dict) else step

    def inside(key: str, part: Any) -> Any:
        if key in ("_or_", "steps", "branch") and isinstance(part, list):
            return written(part)
        if key == "steps" and isinstance(part, dict) or key == "branch" and isinstance(part, dict) and "steps" not in part:
            return {name: written(chain) if isinstance(chain, list) else chain for name, chain in part.items()}
        return written(part) if key == "branch" else part

    return [written(step) for step in steps]


def _rows(place: str, data: Any) -> Dataset:
    """The rows of an option, from arrays or from some rows of a dataset. The models decide the task.
    IO joins the measured targets to those of the training rows and Core checks their identity."""
    if isinstance(data, (tuple, list)):
        data = dict(zip(ROWS, data, strict=False)) if 2 <= len(data) <= len(ROWS) else {}
    if not (isinstance(data, Mapping) and ("X" in data or "selector" in data)):
        raise ValueError(f"`{place}` takes arrays, as `(X, y)` or a mapping with `X` and `y`, or `{{'dataset': ..., 'selector': ...}}`.")
    if "dataset" in data:
        _known(data, SELECTION, place)
        dataset, selector = read_dataset(data["dataset"]), dict(data["selector"])
        fields, lists = dataset._chosen(selector)
        request = {key: data[key] for key in ("sample_id_column", "group_column") if data.get(key) is not None}
        if data.get("sample_ids") is not None:
            lists["sample_ids"] = list(map(str, data["sample_ids"]))
        if (columns := data.get("metadata_columns")) is not None:
            request["metadata_columns"] = [columns] if isinstance(columns, str) else list(columns)
        if data.get("groups") is not None:
            lists["groups"] = typed_metadata({"groups": data["groups"]})["groups"]
        if (metadata := data.get("metadata")) is not None:
            lists.update({f"metadata.{name}": cells for name, cells in typed_metadata(pd.DataFrame(metadata, dtype=object)).items()})
        return dataset.declared().selected(dataset._view, write_message({"selector": fields, **request}, lists))
    if data.get("X") is None or data.get("y") is None:
        raise UnsupportedRecipe(f"`{place}` needs its features `X` and its target `y`: Core computes the scores itself.")
    return dataset_of(data)
