"""The option `tuning` of `nirs4all.run`: a search of Core over the parameters and the choices of the steps.

DAG-ML reads the names of `space`, and Core joins the rows of `score_data` and `calibration_data` and keeps the file of the trials. This
module gives them the steps, the arrays and the options of the user.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from nirs4all_core.methods import UnsupportedRecipe
from nirs4all_io import dataset_item

from nirs4all.data.inputs import array_rows, names_in_metadata, read_dataset

#: The options that the recipe language has under the same name.
SEARCH = ("engine", "sampler", "pruner", "seed", "metric", "coverage", "direction", "n_trials", "phases", "force_params", "space")
#: The options of the file of the trials.
STUDY = ("storage", "study_name", "resume")
#: What a group of rows can have, in the order of a tuple.
ROWS = ("X", "y", "sample_ids", "groups", "metadata")
#: How to read a group of rows in a dataset.
SELECTION = {"dataset", "selector", "sample_id_column", "group_column", "metadata_columns", "sample_ids", "groups", "metadata"}


class SearchStopped(RuntimeError):
    """`progress_callback` stopped a search. The trials that finished are in its `storage`."""


class Tuning:
    """One search, as Core reads it: its steps, its options, its rows and the file of its trials.

    `rows` is None when the user gave a dataset without more rows, which `run` reads as always.
    """

    def __init__(self, pipeline: Any, data: Any, tuning: Any) -> None:
        given = tuning.to_dict() if hasattr(tuning, "to_dict") else tuning
        if not isinstance(given, Mapping):
            raise TypeError("`tuning` is a mapping of options.")
        given = {key: value for key, value in given.items() if value is not None and not (key == "n_jobs" and value == 1)}
        self._callback = given.pop("progress_callback", None)
        if self._callback is not None and not callable(self._callback):
            raise TypeError("`progress_callback` of `tuning` must be a function.")
        _known(given, {*SEARCH, *STUDY, "score_data", "calibration_data"}, "tuning")
        self.steps = _named(pipeline)
        self.options = {key: given[key] for key in SEARCH if key in given}
        parts = {"train": data} | {part: given[f"{part}_data"] for part in ("score", "calibration") if given.get(f"{part}_data") is not None}
        self.rows = _records(parts) if len(parts) > 1 or _is_rows(data) else None
        if given.get("resume") and "storage" not in given:
            raise ValueError("`resume` needs `storage`, the folder of the trials to continue.")
        self.checkpoint = {"search_checkpoint": {key: given[key] for key in STUDY if key in given}} if "storage" in given else {}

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


def _named(pipeline: Any) -> list[Any]:
    """The steps of the user. A step of a scikit-learn pipeline is a name and an object."""
    from .core_run import steps_of

    steps = pipeline.steps if hasattr(pipeline, "named_steps") else steps_of(pipeline if isinstance(pipeline, (list, Mapping, str)) else [pipeline])
    steps = [{"name": step[0], "step": step[1]} if isinstance(step, tuple) and len(step) == 2 and isinstance(step[0], str) else step for step in steps]
    return [step for step in steps if not (isinstance(step, Mapping) and step.get("step", "") in (None, "passthrough"))]


def _is_rows(data: Any) -> bool:
    return isinstance(data, (tuple, list)) or isinstance(data, Mapping) and ("X" in data or "selector" in data)


def _rows(part: str, data: Any, as_written: bool = False) -> dict[str, Any]:
    """The rows of the training or of the score as a dataset of Core, from arrays or from some rows of a dataset. The models decide the task.
    The targets of a dataset for a regression are numbers, or `as_written`."""
    from .core_run import item_of

    place = {"train": "dataset", "score": "tuning.score_data", "calibration": "tuning.calibration_data"}[part]
    if part == "train" and (not _is_rows(data) or isinstance(data, tuple) and len(data) == 3 and isinstance(data[2], Mapping)):
        return item_of(data)
    if isinstance(data, (tuple, list)):
        data = dict(zip(ROWS, data, strict=False)) if 2 <= len(data) <= len(ROWS) else {}
    if not _is_rows(data):
        raise ValueError(f"`{place}` takes arrays, as `(X, y)` or a mapping with `X` and `y`, or `{{'dataset': ..., 'selector': ...}}`.")
    sources = None
    if "dataset" in data:
        _known(data, SELECTION, place)
        dataset, selector = read_dataset(data["dataset"]), dict(data["selector"])
        columns, sources = data.get("metadata_columns") or [], dataset.declared()[0]["sources"]
        data = {
            "X": dataset.x(selector, concat_source=False), "y": dataset.y({**selector, "y": "raw" if as_written or dataset.is_classification else "numeric"}),
            **{name: dataset.metadata_column(data[column], selector) for name, column in (("sample_ids", "sample_id_column"), ("groups", "group_column")) if data.get(column)},
            **({"metadata": dataset.metadata(selector, columns=[columns] if isinstance(columns, str) else list(columns))} if columns else {}),
            **{name: data[name] for name in ("sample_ids", "groups", "metadata") if data.get(name) is not None},
        }
    _known(data, set(ROWS), place)
    if data.get("X") is None or data.get("y") is None:
        raise UnsupportedRecipe(f"`{place}` needs its features `X` and its target `y`: Core computes the scores itself.")
    given = {name: data.get(name) for name in ("sample_ids", "groups", "metadata")}
    if given["metadata"] is not None:  # Columns, or one mapping for each row.
        given["metadata"] = pd.DataFrame(given["metadata"], index=range(len(data["y"])), dtype=object)
    if given["sample_ids"] is None:
        given["sample_ids"] = names_in_metadata(given["metadata"], len(data["y"]))
    several = isinstance(data["X"], list) and np.ndim(data["X"][0]) == 2
    rows, matrices = array_rows(data["X"] if several else np.asarray(data["X"], dtype=float), data["y"], name="dataset", **given)
    if sources is not None:  # The trained model checks the bands of new rows.
        rows["sources"] = [{**source, "shape": matrix.shape} for source, matrix in zip(sources, matrices, strict=True)]
    item: dict[str, Any] = dataset_item(rows, matrices)
    return item


def _records(given: dict[str, Any]) -> dict[str, Any]:
    """The rows of the training, of the score and of the calibration, as an item of Core."""
    item = _rows("train", given["train"])
    targets = item["dataset"]["dataset"]["y"]
    as_written = targets is not None and targets["dtype"].startswith("<U")
    others = {f"{part}_data": _rows(part, rows, as_written)["dataset"] for part, rows in given.items() if part != "train"}
    return {**item, **others}
