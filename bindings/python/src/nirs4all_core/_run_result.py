"""The result of a recipe run. Core selects, ranks and describes; this module only names."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ._native_pipeline import NativePipeline
from ._workflow import _invoke

_ARRAYS = ("y_true", "y_pred", "y_proba")


def _row(row: dict[str, Any]) -> dict[str, Any]:
    """Give the arrays of a row their shape."""
    if "y_pred" in row:
        import numpy as np

        for name in _ARRAYS:
            row[name] = np.asarray(row[name], dtype=float).reshape(row[f"{name}_shape"] or (0,))
        row["sample_indices"] = np.asarray(row["sample_indices"], dtype=int)
    return row


class Predictions:
    """The scored rows of a run or of a stored experiment.

    One row is one model of one variant on one fold and one partition: `train`,
    `val` or `test`. `fold_id` is a fold, `avg` or `w_avg` for the averages over
    folds, or `final` for the refitted model. A run with `aggregate` has a second row
    with one prediction for each sample: its `fold_id` ends in `_agg`.
    """

    def __init__(self, results: Mapping[str, Any], cli: str | Path | None = None) -> None:
        self._results = results
        self._cli = cli

    def _ask(self, name: str, **request: Any) -> list[dict[str, Any]]:
        record = {"results": self._results, "request": {"name": name, **request}}
        return [_row(row) for row in _invoke(self._cli, "results-read", record)["rows"]]

    def filter_predictions(self, *, load_arrays: bool = True, **filters: str) -> list[dict[str, Any]]:
        """Rows that have every given value.

        The names are `dataset`, `variant_id`, `model_name`, `partition`, `fold_id`,
        `refit_context`, `sample_id` and `target_name`.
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
        group_by: str | Sequence[str] = (),
        stack_inputs: bool = False,
        aggregated: bool = False,
        load_arrays: bool = True,
        **filters: str,
    ) -> list[dict[str, Any]]:
        """The best rows, by the validation score unless `rank_partition` says otherwise.

        `score_scope` is `cv` for one row per model (its average over the folds), `folds`
        for the single folds, or `refit` for the refitted models. The direction comes
        from the metric. With `group_by`, `n` rows for each value of these fields.
        `aggregated` ranks the scores by sample of a run with `aggregate`.
        """
        return self._ask(
            "top",
            n=n,
            metric=rank_metric,
            partition=rank_partition,
            scope=score_scope,
            ascending=ascending,
            group_by=[group_by] if isinstance(group_by, str) else list(group_by),
            stack_inputs=stack_inputs,
            aggregated=aggregated,
            arrays=load_arrays,
            filters=filters,
        )

    def report(self) -> list[dict[str, Any]]:
        """The rows of the report table, one for each model, the best CV score first."""
        return self._ask("report")

    @property
    def num_predictions(self) -> int:
        return len(self._results["predictions"])

    def __len__(self) -> int:
        return self.num_predictions

    def _names(self, field: str) -> list[str]:
        return list(dict.fromkeys(row[field] for row in self._results["predictions"]))

    def get_datasets(self) -> list[str]:
        return self._names("dataset")

    def get_models(self) -> list[str]:
        return self._names("model_name")


class RunResult:
    """The predictions, scores and refitted model of one recipe run.

    `best` is the refitted model that cross-validation selected. Test rows never
    take part in a ranking unless a call names them.
    """

    def __init__(self, pipeline: NativePipeline) -> None:
        self.pipeline = pipeline
        self._results = pipeline.to_dict()["results"]
        self.predictions = Predictions(self._results, pipeline._cli)

    @property
    def _run(self) -> dict[str, Any]:
        return self._results["manifest"]["run"]

    def top(self, n: int | None = 5, **options: Any) -> list[dict[str, Any]]:
        """See `Predictions.top`."""
        return self.predictions.top(n, **options)

    def filter_predictions(self, **filters: Any) -> list[dict[str, Any]]:
        """See `Predictions.filter_predictions`."""
        return self.predictions.filter_predictions(**filters)

    @property
    def num_predictions(self) -> int:
        return len(self.predictions)

    @property
    def cv_best(self) -> dict[str, Any]:
        """The row of the best model in cross-validation, or an empty one."""
        return next(iter(self.top(1)), {})

    @property
    def cv_best_score(self) -> float:
        return self._number(self.cv_best.get("rank_score"))

    @property
    def final(self) -> dict[str, Any] | None:
        """The row of the refitted model on the test rows, else on its training rows."""
        # A run without validation has no score to rank its one model with.
        partition = "val" if self.cv_best else "train"
        rows = self.top(1, score_scope="refit", rank_partition=partition)
        return rows[0] if rows else None

    @property
    def best(self) -> dict[str, Any]:
        return self.final or self.cv_best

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
        """The best row of each model name, with its refitted row when it has one."""
        final = self.final or {}
        found = {}
        for row in self.top(1, group_by="model_name") or [final]:
            refitted = final if final.get("variant_id") == row["variant_id"] else {}
            refitted = refitted if refitted.get("model_id") == row["model_id"] else {}
            found[row["model_name"]] = {
                "cv_entry": row,
                "cv_score": self._number(row["val_score"]),
                "final_entry": refitted or None,
                "final_score": self._number(refitted.get("test_score")),
                "metric": row["metric"],
            }
        return found

    @property
    def searches(self) -> list[dict[str, Any]]:
        """The searches of the recipe: the one of `tuning`, or those of `finetune_params`.

        `finetune_params` has one search for each fold, then one without `fold_id` for the
        final model. Each has its `engine`, `sampler`, `seed`, `metric` and `direction`, the
        chosen `params` with their `score`, and its `trials`: `params`, `status`, `score`
        and `elapsed_ns`.
        """
        return list(self._run["searches"])

    @property
    def warnings(self) -> list[str]:
        return list(self._run["warnings"])

    @property
    def notices(self) -> list[str]:
        """What Core set because the recipe did not."""
        return list(self._run["notices"])

    @property
    def random_state(self) -> dict[str, Any]:
        """`seed` of the run, `set_by` (`user` or `core`), and the seed of each step in `steps`."""
        return dict(self._run["random_state"])

    def report(self) -> list[dict[str, Any]]:
        """See `Predictions.report`."""
        return self.predictions.report()

    def predict(self, x: Any, **options: Any) -> dict[str, Any]:
        return self.pipeline.predict(x, **options)

    def retrain(self, data: Any, **options: Any) -> RunResult:
        return RunResult(self.pipeline.retrain(data, **options))

    def export(self, path: str | Path) -> Path:
        """Write the model: see `NativePipeline.export`."""
        return self.pipeline.export(path)

    def save(self, path: str | Path) -> dict[str, Any]:
        """Save the results and the model as an experiment, which a workspace imports."""
        destination = Path(path).resolve()
        return _invoke(self.pipeline._cli, "pipeline-save", self.pipeline.to_dict(), destination=destination)
