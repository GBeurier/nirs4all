"""What the tests read of results, through the public functions."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from nirs4all_core._recipe import as_read

import nirs4all
from nirs4all import Model, Models, Predictions, Results, open_workspace
from nirs4all.api.core_run import dataset_of

#: The ways to put the predictions of the folds together, as `lines` names them.
TOGETHER = ("folds", "average", "weighted_average")


def predict_stored(workspace: str | Path, run_id: str, data: Any) -> Predictions:
    """Predict with the model that a workspace keeps of a run."""
    with open_workspace(workspace) as opened:
        return nirs4all.predict(opened.results(run=run_id).best, data)


def record_of(data: Any) -> dict[str, Any]:
    """The written form of a dataset of the user, as a run reads it."""
    return dataset_of(data).to_dict()


def numbers(values: Any) -> np.ndarray:
    """Classes that are numbers, such as ``"1"``, as numbers. Other classes stay names."""
    values = np.asarray(values)
    if values.dtype.kind not in "OUb":
        return values
    try:
        return values.astype(float)
    except ValueError:
        return values


def chosen(results: Results) -> list[Model]:
    """The model that each run chose, in the order of the runs. A run without folds has one model."""
    runs = results.runs
    return [results.models.get(best) if best else results.models.filter(run=run)[0] for run, best in zip(runs["run"], runs["best"], strict=True)]


def lines(results: Results | Models, **wanted: Any) -> list[dict[str, Any]]:
    """One line for each model, partition and predictor of `results`, the base models of a stack included.

    ``fold`` is the name of a fold, ``refit``, or ``average`` and ``weighted_average`` for the mean predictions of the folds. ``folds`` puts
    the predictions of all the folds together, on ``cv`` and ``validation``. ``sample_ids`` names each row, and each scan of a sample with several. ``score`` is the metric of the run on these rows, and ``rows`` the
    `Predictions` of the line. `wanted` keeps
    the lines whose fields have these values. The training rows of the folds are there for a run with ``keep_predictions="all"``, or when `wanted`
    asks for them: a run that did not keep them then refuses.
    """
    of_model = {name: wanted[name] for name in wanted.keys() & {"id", "name", "branch", "variant", "dataset", "run"}}
    models = (results.models if isinstance(results, Results) else results).filter(role=["candidate", "input"])
    table = models.table(columns=["id", "branch", "variant"])
    found = []
    for model, branch, variant in zip(models, table["branch"], table["variant"], strict=True):
        branch = branch if isinstance(branch, str) else None  # pandas writes an empty cell of a column of texts as NaN.
        about = {"model": model, "id": model.id, "name": model.name, "branch": branch, "variant": variant, "dataset": model.dataset, "run": model.run}
        if all(about[name] == value for name, value in of_model.items()):
            found += [about | line for line in _lines_of(model, {name: value for name, value in wanted.items() if name not in of_model})]
    return found


def _lines_of(model: Model, wanted: dict[str, Any]) -> list[dict[str, Any]]:
    found: dict[tuple[str, str], dict[str, Any]] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # The scores of the training rows have a note.
        scores = model.scores(each="fold")
        folds = scores["fold"] if "fold" in scores else [None] * len(scores["basis"])
        for partition, basis, fold in zip(scores["partition"], scores["basis"], folds, strict=True):
            if basis not in ("pooled", "average", "weighted_average"):
                continue
            together = "folds" if partition in ("cv", "validation") else "refit"
            name = fold if isinstance(fold, str) else together if basis == "pooled" else basis
            if (partition, name) in found or any({"partition": partition, "fold": name}.get(field, value) != value for field, value in wanted.items()):
                continue
            rows = model.predictions(partition, None if name == "folds" else name)
            if partition == "train" and name != "refit" and wanted.get("partition") != "train" and not _kept(rows):
                continue
            found[partition, name] = {
                "partition": partition, "fold": name, "sample_ids": rows.sample_ids if rows.scan_ids is None else rows.scan_ids, "positions": rows.positions, "measured": numbers(rows.measured),
                "predicted": numbers(rows.predicted), "probabilities": rows.probabilities, "score": rows.score(), "rows": rows,
            }
    return list(found.values())


def _kept(rows: Predictions) -> bool:
    """Whether the run kept the training rows of its folds."""
    try:
        return len(rows) > 0
    except ValueError as error:
        if "the run did not keep these predictions" not in str(error):
            raise
        return False


def trial_params(table: Any, line: dict[str, Any]) -> dict[str, Any]:
    """The parameters of a trial as a model takes them: the table writes lists as texts, and whole numbers beside an empty cell as decimals."""
    found = {}
    for name in table:
        value = line[name]
        if not name.startswith("params.") or value is None or value != value:
            continue
        if isinstance(value, str) and value[:1] == "[":
            value = as_read(json.loads(value))
        elif isinstance(value, float) and value.is_integer() and table[name].isna().any():
            value = int(value)
        found[name.removeprefix("params.")] = value
    return found


def searches(results: Results) -> list[dict[str, Any]]:
    """Each search of a run: one for each fold with its name, then that of the refit, or one for the whole run.

    ``params`` and ``score`` are those of the best of its ``trials``.
    """
    table = results.searches
    found: dict[tuple[Any, ...], dict[str, Any]] = {}
    for line in table.to_dict("records"):
        params = trial_params(table, line)
        own = found.setdefault((line["run"], line["fold"], line["fold"] and line["model"]), {**line, "params": {}, "score": None, "trials": []})
        own["trials"].append({"params": params, "score": line["score"], "state": line["state"], "error": line["error"]})
        if line["best"]:
            own.update(params=params, score=line["score"])
    return list(found.values())


def fit_seeds(results: Results) -> list[dict[str, Any]]:
    """The seed of each fit that a library of Python did, with the name of its ``fold``, or None for the final fit."""
    fits: list[dict[str, Any]] = results._facts["runs"][0]["random_state"]["fits"]
    return fits


class Interval(NamedTuple):
    lower: np.ndarray
    upper: np.ndarray


def interval(predictions: Predictions, coverage: float) -> Interval:
    """The limits of one coverage, with one column for each target when there are several."""
    table = predictions.intervals
    table = table[table["coverage"] == coverage]
    assert len(table), f"no interval of coverage {coverage}"
    of_targets = [table[table["target"] == target["name"]] for target in predictions.targets]
    return Interval(*(np.squeeze(np.column_stack([own[side] for own in of_targets]), axis=1) if len(of_targets) == 1 else np.column_stack([own[side] for own in of_targets])
                      for side in Interval._fields))


def assert_validation_rows(result: Results) -> None:
    """The cross-validation gave a score, and each of its rows a finite prediction."""
    assert np.isfinite(result.best.score())
    rows = lines(result, partition="cv")
    assert rows
    for row in rows:
        predicted, measured = np.asarray(row["predicted"], float), np.asarray(row["measured"], float)
        assert len(row["positions"]) == len(predicted) == len(measured) > 0
        assert np.isfinite(predicted).all() and np.isfinite(measured).all()
