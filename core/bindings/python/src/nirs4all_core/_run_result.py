"""The result of recipe runs. Core selects, ranks and describes; this module only names."""

from __future__ import annotations

import json
import math
import pickle
from collections.abc import Iterable, Mapping, Sequence
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import _states
from ._native_pipeline import NativePipeline, PipelineRuns, _invoke
from ._step_rows import StepRows

if TYPE_CHECKING:
    from ._results import Experiment
    from ._workspace import Workspace


def _model_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Only the names that select a model, without the arrays of the row."""
    return {name: row.get(name) for name in ("run_id", "variant_id", "model_id", "model_name", "fold_id")}


_ARRAYS = ("y_true", "y_pred", "y_proba")


class ResultRow(dict[str, Any]):
    """One row of a result. `run` is the run that made it, whose model can predict."""

    run: NativePipeline | Experiment | Workspace | None = None

    def __reduce__(self) -> tuple[type, tuple[dict[str, Any]]]:
        return dict, (dict(self),)


def _numbers(value: Any) -> Any:
    """Copy the search values, restoring the numbers and the tuples that JSON cannot write."""
    if isinstance(value, list):
        return [_numbers(item) for item in value]
    if isinstance(value, dict):
        if value.keys() == {"float"} and value["float"] in ("nan", "inf", "-inf"):
            return float(value["float"])
        if value.keys() == {"tuple"} and isinstance(value["tuple"], list):
            return tuple(_numbers(value["tuple"]))
        return {key: _numbers(item) for key, item in value.items()}
    return value


def _same_columns(schema: dict[str, Any], names: list[str]) -> bool:
    """Whether these are the columns of a model, by their names or by the positions of its bands."""
    bands = schema["axis_coordinates"].get("feature")
    if bands is None:
        return schema["feature_names"] in (None, names)
    try:
        return [float(name) for name in names] == bands
    except ValueError:
        return False


def _shaped(row: dict[str, Any]) -> dict[str, Any]:
    """Give the arrays of a row their shape. The values of one target are a vector."""
    if row.get("best_params"):
        row["best_params"] = _numbers(row["best_params"])
    if "y_pred" in row:
        import numpy as np

        for name in _ARRAYS:
            row[name] = np.asarray(row[name], dtype=float).reshape(row[f"{name}_shape"] or (0,))
        if (mask := row.get("y_true_mask")) is not None:  # A row without a target.
            row["y_true"][~np.reshape(mask, row["y_true"].shape)] = np.nan
        for name in ("y_true", "y_pred"):
            if row[name].shape[1:] == (1,):
                row[name] = row[name][:, 0]
        row["sample_indices"] = np.asarray(row["sample_indices"], dtype=int)
    return row


class Predictions:
    """The scored rows of one or several runs, or of a stored experiment.

    One row is one model of one variant on one fold and one partition: `train`,
    `val` or `test`. `fold_id` is a fold, `avg` or `w_avg` for the averages over
    folds, or `final` for the refitted model. `weights` of a `w_avg` row on the train or the test
    rows gives the part of each fold, and the other rows have none. A run with `aggregate` has a second row
    with one prediction for each sample: its `fold_id` ends in `_agg`.
    """

    def __init__(
        self, results: Mapping[str, Any] | Sequence[Mapping[str, Any]], cli: str | Path | None = None, runs: Mapping[str, NativePipeline | Experiment | Workspace] | None = None
    ) -> None:
        self._results = [results] if isinstance(results, Mapping) else list(results)
        self._cli = cli
        self._runs = runs or {}

    @cached_property
    def _reader(self) -> Any:
        """Core reads the results once, for all the questions."""
        from ._native import ResultsReader

        return ResultsReader(json.dumps(self._results))

    def __getstate__(self) -> dict[str, Any]:
        """A copy makes its own reader."""
        return {name: value for name, value in self.__dict__.items() if name != "_reader"}

    def _answers(self, name: str, **request: Any) -> Any:
        request = {"name": name, **request}
        if self._cli is None:
            return json.loads(self._reader.read(json.dumps(request)))
        return _invoke(self._cli, "results", {"results": self._results, "request": request})["rows"]

    def _ask(self, name: str, **request: Any) -> list[dict[str, Any]]:
        return [self._row(row) for row in self._answers(name, **request)]

    def _row(self, row: dict[str, Any]) -> ResultRow:
        shown = ResultRow(_shaped(row))
        shown.run = self._runs.get(str(row.get("run_id")))
        return shown

    def best(self, metric: str | None = None, **filters: str) -> dict[str, dict[str, Any] | None]:
        """`final`, the refitted model that cross-validation selected, and `cv`, the best
        model in cross-validation. The test scores take no part."""
        return {scope: row and self._row(row) for scope, row in self._answers("best", metric=metric, filters=filters).items()}

    def filter_predictions(self, *, load_arrays: bool = True, **filters: str) -> list[dict[str, Any]]:
        """Rows that have every given value.

        The names are `dataset`, `variant_id`, `model_name`, `branch_name`, `partition`,
        `fold_id`, `refit_context`, `sample_id`, `target_name` and `task_type`: `regression`,
        `classification`, `binary` or `multiclass`.
        """
        return self._ask("query", filters=filters, arrays=load_arrays)

    def top(
        self,
        n: int | None = 5,
        rank_metric: str | None = None,
        rank_partition: str = "val",
        *,
        score_scope: str = "cv",
        ascending: bool | None = None,
        group_by: str | Sequence[str] | None = None,
        stack_inputs: bool = False,
        aggregated: bool = False,
        by_repetition: bool | str | None = None,
        repetition_method: str | None = None,
        repetition_exclude_outliers: bool | None = None,
        load_arrays: bool = True,
        **filters: str,
    ) -> list[dict[str, Any]]:
        """The best rows, by the validation score unless `rank_partition` says otherwise. The arrays of a
        row are those of this partition. A row that has no such score is left out.

        `score_scope` is `cv` for one row per model (its average over the folds), `folds`
        for the single folds, or `refit` for the refitted models. The direction comes
        from the metric. With `group_by`, `n` rows for each value of these fields.
        A ranking of errors over several datasets has a `rank_notice` in each row:
        `group_by="dataset"` ranks inside each one. Runs that do not predict the same rows
        of a dataset, whatever the reason, are ranked on the rows that all of them predict, and `rank_notice` gives their
        number. `rank_score_common` is the score on these rows, which gave the order, and `rank_score` counts
        every row of the run. A run that shares fewer than half of them is not ranked: `rank_warning` names it.
        `aggregated` ranks the scores by sample of a run with `aggregate`. `by_repetition`
        makes these scores now: `True` joins the repetitions that the dataset declares, and a
        name joins the rows with one value in this metadata column. `repetition_method` is
        `mean`, `median` or `vote`: by default the one that the dataset declares, or the mean.
        """
        return self._ask(
            "top",
            n=n,
            metric=rank_metric or None,
            partition=rank_partition,
            scope=score_scope,
            ascending=ascending,
            group_by=group_by or (),
            stack_inputs=stack_inputs,
            aggregated=aggregated,
            by_repetition=by_repetition,
            repetition_method=repetition_method,
            repetition_exclude_outliers=repetition_exclude_outliers,
            arrays=load_arrays,
            filters=filters,
        )

    def report(self, naming: str = "nirs") -> list[dict[str, Any]]:
        """The rows of the report table, one for each model, the best CV score first.

        `names` of a row has the title of each score, such as RMSECV and RMSEP. With
        `naming="ml"`, they are the words of machine learning.
        """
        return self._ask("report", naming=naming)

    def models(self) -> list[dict[str, Any]]:
        """For each `model_name` in a run: `cv_entry`, its best row in cross-validation, `final_entry`, the
        row of its final model when it has one, their scores and their `metric`."""
        entries = self._answers("models")
        return [{**entry, **{name: entry[name] and self._row(entry[name]) for name in ("cv_entry", "final_entry")}} for entry in entries]

    def compare(
        self,
        *rows: Mapping[str, str],
        metric: str | None = None,
        partition: str = "val",
        by_repetition: bool | str | None = None,
        repetition_method: str | None = None,
        repetition_exclude_outliers: bool | None = None,
    ) -> list[dict[str, Any]]:
        """Compare each pair of `rows` on the samples that both predict.

        A row is a mapping of filters that names it: `{"branch_name": "snv"}`. Without
        `fold_id`, it is the average over the folds, or the final model on another
        `partition`. Each answer has `first`, `second`, their scores on the common samples,
        their `difference` (first minus second), which one is `better`, `n_rows`, and
        `n_units`, the number of independent samples. `by_repetition` is that of `top`.
        """
        return self._answers(
            "compare", rows=[dict(row) for row in rows], metric=metric, partition=partition,
            by_repetition=by_repetition, repetition_method=repetition_method, repetition_exclude_outliers=repetition_exclude_outliers,
        )

    def score_summary(
        self, by: str | Sequence[str] = "branch_name", metrics: Sequence[str] = (), *, partition: str = "val", score_scope: str = "folds", **filters: str
    ) -> list[dict[str, Any]]:
        """The mean and the spread of the scores of each branch, the best mean first.

        `by` names the row fields that make a group. `scores` of each answer has the `count`,
        `mean`, `sd` (the population value), `min` and `max` of each metric over the rows of the group: the
        single folds, or those of another `score_scope`. The first metric ranks. `rank_notice` says when
        the runs have another target, whose scores do not compare, or when the order comes from the rows that all of
        them predict: `rank_score_common` is then the mean on these rows, as in `top`. Scores of folds rank before
        those of the declared validation rows, and a group with both ranks by its folds.
        """
        return self._answers("summary", by=by, metrics=metrics, partition=partition, scope=score_scope, filters=filters)

    def notes(self) -> dict[str, list[str]]:
        """`warnings`, and in `notices` what Core set and what limits the ranking of `best`."""
        return dict(self._answers("notes"))

    def validate(self) -> dict[str, Any]:
        """See `RunResult.validate`."""
        return dict(self._answers("validate"))

    @property
    def num_predictions(self) -> int:
        return self.validate()["total_count"]

    def __len__(self) -> int:
        return self.num_predictions

    def to_dicts(self, *, load_arrays: bool = True) -> list[dict[str, Any]]:
        return self.filter_predictions(load_arrays=load_arrays)

    def to_dataframe(self) -> Any:
        """The rows without their arrays, as a pandas table."""
        import pandas as pd

        return pd.DataFrame(self.to_dicts(load_arrays=False))

    def get_unique_values(self, field: str) -> list[Any]:
        """The values of a row field, in the order of the runs. A row without a value gives none."""
        return self._answers("unique", field=field)

    def get_datasets(self) -> list[str]:
        return self.get_unique_values("dataset")

    def get_models(self) -> list[str]:
        return self.get_unique_values("model_name")


class RunResult:
    """The predictions, scores and refitted models of the runs of recipes on datasets.

    `best` is the refitted model that cross-validation selected over all the runs. Test
    rows never take part in a ranking unless a call names them.
    """

    #: The library that runs the recipes.
    execution_engine = "dag-ml"

    def __init__(self, pipelines: NativePipeline | Iterable[NativePipeline]) -> None:
        self.pipelines = [pipelines] if isinstance(pipelines, NativePipeline) else list(pipelines)
        #: The recipes that failed in cross-validation, whose scores are absent: see `PipelineRuns.failed`.
        self.failed_recipes = pipelines.failed if isinstance(pipelines, PipelineRuns) else []
        self._failures = pipelines.warnings if isinstance(pipelines, PipelineRuns) else []
        if any("results" not in run._record for run in self.pipelines):
            raise ValueError("a recipe with `candidates` or `bases` has no table of scores: write its steps as a list")
        # `_record` and not `to_dict`: a copy of every array would serve nothing.
        self._runs = {run._record["results"]["manifest"]["run_id"]: run for run in self.pipelines}
        self.predictions = Predictions([run._record["results"] for run in self.pipelines], self.pipelines[0]._cli, self._runs)
        #: The workspace that keeps the runs, when they are saved in one.
        self.artifacts_path: Path | None = None

    def __enter__(self) -> RunResult:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Free the predictions and the models. The files that the runs wrote stay."""
        self.pipelines, self._runs, self.predictions = [], {}, Predictions([])
        self.__dict__.pop("_best", None)

    @property
    def run_id(self) -> str:
        """The identifier of the run of `best`."""
        return str(self.pipeline._record["results"]["manifest"]["run_id"])

    @property
    def pipeline(self) -> NativePipeline:
        """The run of `best`."""
        if not self.pipelines:
            raise ValueError("This result is closed: it has no model and no prediction any more. Predict or export before `close()`, and inside the `with` block.")
        return self.pipelines[0] if len(self.pipelines) == 1 else self._runs[self.best["run_id"]]

    @property
    def runs(self) -> list[RunResult]:
        """One result for each recipe on each dataset, in the order of the call."""
        return [RunResult(run) for run in self.pipelines]

    @property
    def per_dataset(self) -> dict[str, RunResult]:
        """The result of each dataset, by its name."""
        groups = self.predictions._answers("by_dataset")[0]
        return {name: RunResult(self.pipelines[i] for i in indices) for name, indices in groups.items()}

    @cached_property
    def _best(self) -> dict[str, Any]:
        answer = self.predictions._answers("best", with_scope=True)
        scope = answer.pop("scope")
        rows = {key: row and self.predictions._row(row) for key, row in answer.items()}
        return {**rows, "selected": rows[scope]}

    def top(self, n: int | None = 5, **options: Any) -> list[dict[str, Any]]:
        """See `Predictions.top`."""
        return self.predictions.top(n, **options)

    def compare(self, *rows: Mapping[str, str], **options: Any) -> list[dict[str, Any]]:
        """See `Predictions.compare`."""
        return self.predictions.compare(*rows, **options)

    def score_summary(self, by: str | Sequence[str] = "branch_name", metrics: Sequence[str] = (), **options: Any) -> list[dict[str, Any]]:
        """See `Predictions.score_summary`."""
        return self.predictions.score_summary(by, metrics, **options)

    def filter(self, **filters: Any) -> list[dict[str, Any]]:
        """See `Predictions.filter_predictions`."""
        return self.predictions.filter_predictions(**filters)

    def get_datasets(self) -> list[str]:
        return self.predictions.get_datasets()

    def get_models(self) -> list[str]:
        return self.predictions.get_models()

    @property
    def num_predictions(self) -> int:
        return len(self.predictions)

    @property
    def cv_best(self) -> dict[str, Any]:
        """The row of the best model in cross-validation, or an empty one."""
        return self._best["cv"] or {}

    @property
    def cv_best_score(self) -> float:
        return self._number(self.cv_best.get("rank_score"))

    @property
    def final(self) -> dict[str, Any] | None:
        """The row of the refitted model on the test rows, else on its training rows."""
        return self._best["final"]

    @property
    def best(self) -> dict[str, Any]:
        return self._best["selected"] or {}

    @property
    def _shown(self) -> dict[str, Any]:
        """`best` for a text, and an empty row when the scores of the runs do not compare."""
        try:
            return self.best
        except ValueError:
            return {}

    @staticmethod
    def _number(value: float | None) -> float:
        return math.nan if value is None else value

    def _tested(self, metric: str) -> float:
        return self._number(self.best.get("scores", {}).get("test", {}).get(metric))

    @property
    def best_score(self) -> float:
        """The test score of `best`; NaN without test rows."""
        return self._number(self.best.get("test_score"))

    @property
    def final_score(self) -> float:
        return self._number((self.final or {}).get("test_score"))

    @property
    def best_rmse(self) -> float:
        return self._tested("rmse")

    @property
    def best_r2(self) -> float:
        return self._tested("r2")

    @property
    def best_accuracy(self) -> float:
        return self._tested("accuracy")

    @property
    def models(self) -> dict[str, dict[str, Any]]:
        """The models by name, or by run ID for a name shared by several runs."""
        found = {}
        for entry in self.predictions.models():
            entry |= {score: self._number(entry[score]) for score in ("cv_score", "final_score")}
            del entry["model_name"]
            found[entry.pop("model_key")] = entry
        return found

    @property
    def searches(self) -> list[dict[str, Any]]:
        """The searches of every recipe: the one of `tuning`, or those of `finetune_params`.

        `finetune_params` has one search for each fold, then one without `fold_id` for the
        final model. Each has the `run_id` of its recipe, its `engine`, `sampler`, `seed`, `metric` and `direction`, the
        chosen `params` with their `score`, and its `trials`: `params`, `status`, `score`
        and `elapsed_ns`.
        """
        return _numbers(self.predictions._answers("searches"))

    @property
    def _search(self) -> dict[str, Any]:
        """The search of the final model of `best`, when there is one."""
        return _numbers(self.predictions._answers("searches", final_of=self.run_id)[0])

    @property
    def tuning_best_params(self) -> dict[str, Any]:
        """The parameters that the search chose for the final model; empty without a search."""
        return self._search.get("params") or {}

    @property
    def tuning_best_value(self) -> float:
        """The score of `tuning_best_params` in the search; NaN without a search."""
        return self._number(self._search.get("score"))

    @property
    def warnings(self) -> list[str]:
        return self._failures + self.predictions.notes()["warnings"]

    @property
    def notices(self) -> list[str]:
        """What Core set because the recipe did not, and what limits the ranking of `best`."""
        return self.predictions.notes()["notices"]

    @property
    def random_state(self) -> dict[str, Any]:
        """The seeds of the run of `best`: `seed`, `set_by` (`user` or `core`), the seed of
        each step in `steps`, and the seed of each fit of an operator of the host in `fits`."""
        return dict(self.pipeline._record["results"]["manifest"]["run"]["random_state"])

    @property
    def operators(self) -> dict[str, dict[str, Any]]:
        """For each step of `best` that a library of a language ran: its `operator`, the
        `library` and the `version` of the language, and the path of its `program`."""
        return dict(self.pipeline._record["results"]["manifest"]["run"].get("operators", {}))

    def report(self, naming: str = "nirs") -> list[dict[str, Any]]:
        """See `Predictions.report`."""
        return self.predictions.report(naming)

    def validate(self, *, raise_on_failure: bool = True) -> dict[str, Any]:
        """Look for runs without predictions and for scores that are not numbers."""
        found = self.predictions.validate()
        if found["issues"] and raise_on_failure:
            raise ValueError("; ".join(found["issues"]))
        return found

    def summary(self) -> str:
        """The datasets, the models and the scores of `best`, as text."""
        names = {"Datasets": self.predictions.get_datasets(), "Models": self.predictions.get_models()}
        lines = [f"RunResult: {self.num_predictions} predictions"]
        lines += [f"  Workspace: {self.artifacts_path}"] if self.artifacts_path else []
        lines += [f"  {title}: {', '.join(values)}" for title, values in names.items()]
        if best := self._shown:
            scores = best["scores"].get("test") or best["scores"].get("val") or {}
            lines.append(f"  Best: {best['model_name']}")
            lines += [f"    {name}: {score:.4f}" for name, score in scores.items() if score is not None]
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()

    def __repr__(self) -> str:
        return f"RunResult(predictions={self.num_predictions}, best_score={self._number(self._shown.get('test_score')):.4f})"

    def predict(self, x: Any = None, **options: Any) -> dict[str, Any]:
        return self.pipeline.predict(x, **options)

    def transform(self, x: Any = None, **options: Any) -> list[StepRows]:
        """New rows after the fitted steps of the model: see `NativePipeline.transform`."""
        return self.pipeline.transform(x, **options)

    def explain(self, x: Any = None, **options: Any) -> dict[str, Any]:
        """Explain the predictions of the model: see `NativePipeline.explain`."""
        return self.pipeline.explain(x, **options)

    def retrain(self, data: Any, **options: Any) -> RunResult:
        return RunResult(self.pipeline.retrain(data, **options))

    def model_of(self, row: Mapping[str, Any]) -> NativePipeline:
        """The final model of the pipeline that `row` names. The model of a group comes with those of the other groups.

        A model whose predictions another one reads, as a base model of a stack, keeps the complete recipe and answers alone.
        A row of one fold of several is refused: a run keeps no model of a fold.
        """
        owner = self._runs.get(str(row.get("run_id"))) or self.pipeline
        return owner.model_of(row)

    def export(self, path: str | Path, source: Mapping[str, Any] | None = None) -> Path:
        """Write the model of `source`, a row of this result, else the best one: see `NativePipeline.export`."""
        model = self.pipeline if source is None else self.model_of(source)
        return model.export(path)

    def export_model(self, path: str | Path, source: Mapping[str, Any] | None = None) -> Path:
        """Write the fitted model of `source`, else of `best`, alone: the object of its Python library, with joblib.

        It has no other step of the recipe, so it reads the rows as the last step left them. A model of
        Methods is refused: `export` writes the complete pipeline, which every language reads.
        """
        import joblib

        model = self.pipeline if source is None else self.model_of(source)
        joblib.dump(self._host_model(model), path)
        return Path(path)

    @staticmethod
    def _host_model(model: NativePipeline) -> Any:
        from ._native import host_model_state

        # The bytes come from the fit of this run, by the host of this process.
        states: list[bytes] = []
        text = _states.dumps(model._record, states)
        return pickle.loads(host_model_state(text, states))

    def _neural_pipeline(self, features: list[str], targets: list[str]) -> tuple[Any, Any]:
        """Get the entire single-source regression path for the host exporter."""
        model = self.pipeline
        package = model._record["package"]
        plan = package["effective_plan"]
        graph = plan["graph_plan"]["graph"]
        nodes = {node["id"]: node for node in graph["nodes"]}
        path = [nodes[key] for key in plan["graph_plan"]["topological_order"]]
        kinds = [node["kind"] for node in path]
        outputs = package["output_bindings"]
        if (kinds not in (["model"], ["transform", "model"]) or len(outputs) != 1
                or outputs[0]["node_id"] != path[-1]["id"] or outputs[0]["prediction_kind"] != "regression_point"
                or outputs[0]["prediction_source"] != "final_refit" or outputs[0]["target_space"] != "raw"):
            raise ValueError("neural export requires one final regression model with at most one input transform")
        meta = plan["campaign"]["metadata"]
        schema = meta["raw_source_schema"]
        if schema["axes"] != ["sample", "feature"] or schema["shape"][1] != len(features):
            raise ValueError(f"neural export needs one table, with a name for each of its {schema['shape'][1]} columns")
        if not _same_columns(schema, features):
            raise ValueError("feature_names must match the fitted columns in order")
        if not meta.get("unnamed_targets") and outputs[0]["target_names"] != targets:
            raise ValueError("target_names must match the fitted targets in order")
        fitted = self._host_model(model)
        if len(path) == 1:
            return fitted, None
        transform = model.fitted_step(path[0]["id"])
        if transform is None:
            raise ValueError("the input transform cannot be exported to ONNX")
        return fitted, transform

    def save(self, path: str | Path) -> dict[str, Any]:
        """Save the results and all refitted models of the run of `best` as an experiment."""
        destination = Path(path).resolve()
        return _invoke(self.pipeline._cli, "save_experiment", self.pipeline._record, destination=destination)
