"""The option `tuning` of `nirs4all.run`: a search of Core over the parameters and the choices of the steps.

DAG-ML reads the names of `space`, and Core joins the rows of `score_data` and `calibration_data` and keeps the file of the trials. This
module gives them the arrays and the options of the user.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import suppress
from typing import Any

import numpy as np
import pandas as pd
from nirs4all_core.methods import UnsupportedRecipe
from nirs4all_io import dataset_item, row_names

from nirs4all.data.inputs import array_rows, read_dataset

from .core_run import item_of

#: The options that the recipe language has under the same name.
SEARCH = ("engine", "sampler", "pruner", "seed", "metric", "coverage", "direction", "n_trials", "phases", "force_params", "space", "storage", "study_name", "resume")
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
        given = {key: value for key, value in given.items() if value is not None and not (key == "n_jobs" and value == 1 and value is not True)}
        self._callback = given.pop("progress_callback", None)
        if self._callback is not None and not callable(self._callback):
            raise TypeError("`progress_callback` of `tuning` must be a function.")
        _known(given, {*SEARCH, "score_data", "calibration_data"}, "tuning")
        self.options = {key: given[key] for key in SEARCH if key in given}
        self._beside = {part: given[part] for part in ("score_data", "calibration_data") if part in given}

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
    steps = [{"name": step[0], "step": step[1]} if isinstance(step, tuple) and len(step) == 2 and isinstance(step[0], str) else step for step in steps]
    skipped = (None, "passthrough", {"kind": "passthrough"})
    return [step for step in steps if not (isinstance(step, Mapping) and any(step.get(key, "") in skipped for key in ("step", "transform")))]


def _record(place: str, data: Any, trained: Mapping[str, Any]) -> dict[str, Any]:
    """The rows of an option as a record, from arrays or from some rows of a dataset. The models decide the task.
    The targets are numbers when those of the dataset `trained` are. Its own rows keep their numbers, which IO then knows."""
    as_written = trained["y"] is None or not trained["y"]["dtype"].startswith("float")
    if isinstance(data, (tuple, list)):
        data = dict(zip(ROWS, data, strict=False)) if 2 <= len(data) <= len(ROWS) else {}
    if not (isinstance(data, Mapping) and ("X" in data or "selector" in data)):
        raise ValueError(f"`{place}` takes arrays, as `(X, y)` or a mapping with `X` and `y`, or `{{'dataset': ..., 'selector': ...}}`.")
    sources, numbers = None, None
    if "dataset" in data:
        _known(data, SELECTION, place)
        dataset, selector = read_dataset(data["dataset"]), dict(data["selector"])
        columns, declared, measured = data.get("metadata_columns") or [], dataset.declared()[0], {"include_augmented": False}
        sources, (names, named) = declared["sources"], row_names(declared)
        own = dict(zip(dataset.index_column("sample"), names, strict=False))  # A copy has no name here.
        chosen = [own[sample] for sample in dataset.index_column("sample", selector) if sample in own]
        trains = _same_spectra(item_of(dataset)["dataset"]["dataset"], trained)
        numbers = chosen if trains and not named else None
        data = {
            "X": dataset.x(selector, concat_source=False, **measured), "y": dataset.y({**selector, "y": "raw" if as_written or dataset.is_classification else "numeric"}, **measured),
            **({"sample_ids": chosen} if named else {}),
            **{name: dataset.metadata_column(data[column], selector, **measured) for name, column in (("sample_ids", "sample_id_column"), ("groups", "group_column")) if data.get(column) is not None},
            **({"metadata": dataset.metadata(selector, columns=[columns] if isinstance(columns, str) else list(columns), **measured)} if columns else {}),
            **{name: data[name] for name in ("sample_ids", "groups", "metadata") if data.get(name) is not None},
            **({"sample_ids": chosen} if trains else {}),
        }
    _known(data, set(ROWS), place)
    if data.get("X") is None or data.get("y") is None:
        raise UnsupportedRecipe(f"`{place}` needs its features `X` and its target `y`: Core computes the scores itself.")
    targets = data["y"]
    if not as_written:
        with suppress(TypeError, ValueError):  # Core refuses words.
            targets = np.asarray(targets, dtype=float)
    given = {name: data.get(name) for name in ("sample_ids", "groups", "metadata")}
    if isinstance(given["metadata"], (list, tuple)):  # One mapping for each row.
        given["metadata"] = pd.DataFrame(given["metadata"], dtype=object)
    several = isinstance(data["X"], list) and np.ndim(data["X"][0]) == 2
    rows, matrices = array_rows(data["X"] if several else np.asarray(data["X"], dtype=float), targets, name="dataset", **given)
    if sources is not None:  # The trained model checks the bands of new rows.
        rows["sources"] = [{**source, "shape": matrix.shape} for source, matrix in zip(sources, matrices, strict=True)]
    record: dict[str, Any] = dataset_item(rows, matrices)["dataset"]
    return {**record, "numbered_rows": numbers} if numbers else record


def _same_spectra(one: Mapping[str, Any], other: Mapping[str, Any]) -> bool:
    """Whether two datasets have the same rows, whatever object holds them."""
    tables = [[np.asarray(source["array"]["values"]) for source in dataset["sources"]] for dataset in (one, other)]
    return len(tables[0]) == len(tables[1]) and all(np.array_equal(*pair, equal_nan=True) for pair in zip(*tables, strict=True))
