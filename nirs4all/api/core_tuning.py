"""The option `tuning` of `nirs4all.run`: a search of Core over the parameters and the choices of the steps.

DAG-ML reads the names of `space` and the rows of `score_data`, and Core keeps the file of the trials. This module
gives them the steps, the arrays and the options of the user.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from nirs4all_core import dataset as io_dataset
from nirs4all_core import training_columns
from nirs4all_core.methods import UnsupportedRecipe

#: The options that the recipe language has under the same name.
SEARCH = ("engine", "sampler", "pruner", "seed", "metric", "direction", "n_trials", "phases", "force_params", "space")
#: The options of the file of the trials.
STUDY = ("storage", "study_name", "resume")
#: What a group of rows can have, in the order of a tuple.
ROWS = ("X", "y", "sample_ids", "groups", "metadata")
#: How to read a group of rows in a dataset.
SELECTION = {"dataset", "selector", "sample_id_column", "group_column", "metadata_columns", "sample_ids", "groups", "metadata"}
#: What `winner` says beside its rows.
WINNER = {"score", "metric", "dataset_name", "model_name", "task_type"}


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
        winner = dict(given.get("winner") or {})
        _known(given, {*SEARCH, *STUDY, "score_data", "winner"}, "tuning")
        self.steps = _named(pipeline, winner.get("model_name"))
        self.options = {key: given[key] for key in SEARCH if key in given}
        self._winner_score = winner.pop("score", None)
        parts = {"train": data, "score": given.get("score_data"), "test": {key: value for key, value in winner.items() if key not in WINNER}}
        parts = {part: rows for part, rows in parts.items() if part == "train" or rows}
        self.rows = self._record(parts) if len(parts) > 1 or _is_rows(data) else None
        if given.get("resume") and "storage" not in given:
            raise ValueError("`resume` needs `storage`, the folder of the trials to continue.")
        self.checkpoint = {"search_checkpoint": {key: given[key] for key in STUDY if key in given}} if "storage" in given else {}

    def _record(self, given: dict[str, Any]) -> dict[str, Any]:
        """The rows of all the parts as one dataset. The rows of `score_data` are training rows that no model learns from."""
        from .core_run import _metadata, bands_of, source_bands, target_values

        first = _dataset(given["train"])
        parts = [_rows(part, rows, first) for part, rows in given.items()]
        counts = [len(part["X"]) for part in parts]
        names = [part["sample_ids"] or [f"{name}:{row}" for row in range(count)] for name, part, count in zip(given, parts, counts, strict=True)]
        targets = [np.asarray(part["y"]).reshape(len(part["y"]), -1) for part in parts]
        bands = [] if first is None else source_bands(first)  # The trained model checks the bands of new rows.
        tables = [pd.DataFrame(part["metadata"], index=range(count), dtype=object) for part, count in zip(parts, counts, strict=True)]
        groups = None  # A row without a group is a group of its own: `score_data` seldom has some.
        if any(part["groups"] is not None for part in parts):
            groups = [str(group) for part, own in zip(parts, names, strict=True) for group in (part["groups"] or [f"sample {name}" for name in own])]
        record = io_dataset(
            {"spectra": np.concatenate([np.asarray(part["X"], dtype=float) for part in parts])},
            sample_ids=[name for part in names for name in part], name="dataset",
            partitions=np.repeat(["test" if name == "test" else "train" for name in given], counts).tolist(),
            groups=groups,
            **target_values(np.concatenate(targets), None),  # The models decide the task.
            metadata=_metadata(pd.concat(tables, ignore_index=True)) or None, representations={"spectra": "tabular_numeric"}, **bands_of(bands if len(bands) == 1 else []),
        )
        if "score" in given:
            self.options["score_sample_ids"] = names[list(given).index("score")]
        return {"dataset": dict(record.to_dict())}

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

    def check(self, best_score: float) -> None:
        """Warn when the user gave a score of the winner that its predictions do not have."""
        given = self._winner_score
        if given is not None and not np.isclose(float(given), best_score):
            warnings.warn(f"`winner` gives the score {float(given):.6g}, and the predictions of its `X` have {best_score:.6g}. The result has the second one.", UserWarning, stacklevel=3)


def _known(given: Mapping[str, Any], known: set[str], place: str) -> None:
    if other := sorted(set(given) - known):
        raise UnsupportedRecipe(f"Core does not take the option `{other[0]}` of `{place}`. It reads: {', '.join(sorted(known))}.")


def _named(pipeline: Any, shown: str | None) -> list[Any]:
    """The steps of the user. A step of a scikit-learn pipeline is a name and an object. `shown` names the model."""
    from .core_run import steps_of

    steps = pipeline.steps if hasattr(pipeline, "named_steps") else steps_of(pipeline if isinstance(pipeline, (list, Mapping, str)) else [pipeline])
    steps = [{"name": step[0], "step": step[1]} if isinstance(step, tuple) and len(step) == 2 and isinstance(step[0], str) else step for step in steps]
    steps = [step for step in steps if not (isinstance(step, Mapping) and step.get("step", "") in (None, "passthrough"))]
    if shown is not None:
        last = steps[-1] if isinstance(steps[-1], Mapping) else {"step": steps[-1]}
        if last.get("name", shown) != shown:
            warnings.warn(f"`model_name` of `winner` is not used: the pipeline names its model `{last['name']}`.", UserWarning, stacklevel=4)
        steps[-1] = {"name": shown, **last}
    return steps


def _is_rows(data: Any) -> bool:
    return isinstance(data, (tuple, list)) or isinstance(data, Mapping) and ("X" in data or "selector" in data)


def _dataset(data: Any) -> Any:
    """The dataset of `{"dataset": ..., "selector": ...}`, or None for arrays."""
    from .core_run import materialized

    return materialized(data["dataset"]) if isinstance(data, Mapping) and "dataset" in data else None


def _rows(part: str, data: Any, first: Any) -> dict[str, Any]:
    """`X`, `y`, the names, the groups and the metadata of some rows, from arrays or from a dataset with the bands of the `first`."""
    from .core_run import source_bands

    place = {"train": "dataset", "score": "tuning.score_data", "test": "tuning.winner"}[part]
    if isinstance(data, (tuple, list)):
        data = dict(zip(ROWS, data, strict=False)) if 2 <= len(data) <= len(ROWS) else {}
    if not _is_rows(data):
        raise ValueError(f"`{place}` takes arrays, as `(X, y)` or a mapping with `X` and `{'y_true' if part == 'test' else 'y'}`, or `{{'dataset': ..., 'selector': ...}}`.")
    if part == "test" and "X" in data:
        data = {("y" if key == "y_true" else key): value for key, value in data.items()}
    if (dataset := _dataset(data)) is not None:
        _known(data, SELECTION, place)
        selector = dict(data["selector"])
        blocks = dataset.x(selector, layout="2d", concat_source=False)
        blocks = blocks if isinstance(blocks, list) else [blocks]
        if first is not None and dataset is not first:
            columns = training_columns(source_bands(dataset), source_bands(first))
            blocks = [block[:, kept] for block, kept in zip(blocks, columns, strict=True)]
        columns = data.get("metadata_columns") or []
        data = {
            "X": np.concatenate(blocks, axis=1), "y": dataset.y({**selector, "y": "raw" if dataset.is_classification else "numeric"}),
            **{name: dataset.metadata_column(data[column], selector) for name, column in (("sample_ids", "sample_id_column"), ("groups", "group_column")) if data.get(column)},
            **({"metadata": dataset.metadata(selector, columns=[columns] if isinstance(columns, str) else list(columns)).to_dict("records")} if columns else {}),
            **{name: data[name] for name in ("sample_ids", "groups", "metadata") if data.get(name) is not None},
        }
    _known(data, set(ROWS), place)
    if data.get("X") is None or data.get("y") is None:
        raise UnsupportedRecipe(f"`{place}` needs its features `X` and its target `{'y_true' if part == 'test' else 'y'}`: Core computes the scores itself.")
    names, groups = data.get("sample_ids"), data.get("groups")
    return {**dict.fromkeys(ROWS), **data, "sample_ids": None if names is None else [str(name) for name in names], "groups": None if groups is None else _sequence(groups)}


def _sequence(values: Any) -> Any:
    return np.asarray(values, dtype=object).tolist()
