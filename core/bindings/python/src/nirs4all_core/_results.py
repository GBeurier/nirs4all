"""The results of runs: what `run` returns, and what a folder, a file or a workspace holds."""

from __future__ import annotations

import json
import warnings
from collections.abc import Mapping, Sequence
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ._frame import write_frame
from ._models import Model, Models, model_of
from ._predictions import Predictions
from ._question import Question, given
from ._sdk import Sdk
from ._step_rows import RecipeRows, StepRows, recipe_rows

if TYPE_CHECKING:
    from ._native import ResultsHandle


class Results:
    """The models of one run or of several, with their scores and predictions.

    Example:
        >>> result = nirs4all.run(pipeline, dataset)
        >>> print(result)
        >>> result.models.sort("test.rmse").table()
        >>> result.best.predictions("test").table()
        >>> result.predict(X_new).predicted
        >>> result.save("wheat")
        >>> nirs4all.open_results("wheat").best.score("test.rmse")
    """

    def __init__(self, handle: ResultsHandle, sdk: Sdk) -> None:
        self._open: Question | None = Question(handle, sdk)

    @property
    def _question(self) -> Question:
        if self._open is None:
            raise ValueError("These results are closed.")
        return self._open

    @property
    def models(self) -> Models:
        """All the models, without the base models of a stack."""
        return Models(self._question)

    @cached_property
    def best(self) -> Model:
        """The model that the run chose. Results that were put together have no choice: take ``models.top(1)[0]``."""
        return model_of(self._question, self._question.ask("best").record["models"][0])

    @property
    def runs(self) -> Any:
        """A table with one line for each run."""
        return self._question.table("runs")

    @property
    def datasets(self) -> Any:
        """A table with one line for each dataset, with its best model."""
        return self._question.table("datasets")

    @property
    def failures(self) -> Any:
        """A table of what failed, at which stage and why."""
        return self._question.table("failures")

    @property
    def searches(self) -> Any:
        """A table of the trials of the searches."""
        return self._question.table("searches")

    @property
    def choices(self) -> Any:
        """A table of what the methods chose inside each fit."""
        return self._question.table("choices")

    @property
    def fold_samples(self) -> Any:
        """A table of the samples that each fold learned and predicted."""
        return self._question.table("fold_samples")

    @cached_property
    def _facts(self) -> dict[str, Any]:
        facts = dict(self._question.ask("facts").record)
        if facts["runs"] or not self._transformed:
            return facts
        said = {name: [text for run in self._transformed for text in run[name]] for name in ("warnings", "notices")}
        return {**facts, **said, "runs": [{"random_state": run["config"].get("random_state")} for run in self._transformed]}

    @cached_property
    def _transformed(self) -> list[dict[str, Any]]:
        """The records of the runs of a recipe without a score."""
        text = self._question.handle.rows()
        if text is None:
            return []
        record = json.loads(text)
        return list(record.get("runs", [record]))

    @property
    def warnings(self) -> list[str]:
        """What to know before these results are used."""
        return list(self._facts["warnings"])

    @property
    def notices(self) -> list[str]:
        """What Core set because the recipe did not."""
        return list(self._facts["notices"])

    @property
    def random_state(self) -> int | None:
        """The seed of the run, which Core draws when the recipe has none."""
        runs = self._facts["runs"]
        seed = runs[0]["random_state"] if runs else None
        return seed["seed"] if isinstance(seed, Mapping) else seed

    @property
    def transformed(self) -> list[Any] | None:
        """The rows after the steps of a recipe without a model: one `RecipeRows` for each table that they give.

        Several runs have one list each. None for a recipe with a model. With ``prediction_names``, the predictions of each fold, then
        those of the final model.
        """
        tables: list[list[RecipeRows]] = [[recipe_rows(block) for block in run.get("blocks", [])] for run in self._transformed]
        return None if not tables else tables[0] if len(tables) == 1 else tables

    def join(self, others: Results | Sequence[Results]) -> Results:
        """One `Results` from several ones, to rank and compare their models together."""
        from ._native import ResultsHandle

        every = [self, *([others] if isinstance(others, Results) else others)]
        return Results(ResultsHandle.join([one._question.handle for one in every]), self._question.sdk)

    def add(self, predictions: Predictions | None, name: str | None = None, partition: str | None = None, dataset: str | None = None,
            scores: Mapping[str, float] | None = None) -> Results:
        """New results with the predictions of another program beside the run.

        They are joined by the names of the samples, then scored, ranked and drawn as the other models.

        Args:
            predictions: What `predictions` makes, or None with `scores`.
            name: The name of the model.
            partition: ``test`` by default when there are measured values.
            dataset: The dataset of these samples, when the results have several.
            scores: Published scores without predictions, as ``{"test.rmse": 0.31}``.

        Example:
            >>> both = result.add(nirs4all.predictions(y_pred, names), name="my network")
            >>> both.models.sort("test.rmse").table()
        """
        from ._native import ResultsHandle

        said = given(name=name, partition=partition, dataset=dataset, scores=None if scores is None else {title: float(value) for title, value in scores.items()})
        handle = ResultsHandle.predictions(write_frame(None, said)) if predictions is None else predictions._alone()
        return Results(self._question.handle.add(handle, json.dumps(said)), self._question.sdk)

    def validate(self, threshold: float = 0.0, raise_on_failure: bool = False) -> dict[str, Any]:
        """Check that the runs are complete. `threshold` is the share of missing predictions that is accepted.

        The answer has ``valid`` and ``checks``. With `raise_on_failure`, a check that fails is a `ValueError`.
        """
        report = dict(self._question.ask("validate", threshold=threshold).record)
        if raise_on_failure and not report["valid"]:
            raise ValueError("; ".join(check["message"] for check in report["checks"] if not check["valid"]))
        return report

    def text(self) -> str:
        """What a person reads first."""
        return self._question.text()

    def __repr__(self) -> str:
        return "Results (closed)" if self._open is None else self.text()

    def save(self, path: str | Path) -> Path:
        """Write the results and the models in a new folder, or in one file with the suffix ``.zip``. `open_results` reads both.

        With the suffix ``.html`` it is a page to read: the report and its charts.
        """
        self._question.handle.save(Path(path).resolve())
        return Path(path)

    def close(self) -> None:
        """Free the memory. The results cannot be used again."""
        self._open = None
        for name in ("best", "_shortcut", "_transformed"):
            self.__dict__.pop(name, None)

    def __enter__(self) -> Results:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @cached_property
    def _shortcut(self) -> Model:
        """The model that `predict` and the other functions of a model use."""
        question = self._question
        fitted = question.handle.model()
        if not question.ask("facts").record["runs"]:  # A recipe without a score, or a file without results.
            return Model(question.sdk, fitted=fitted)
        record = question.ask("best").record
        chosen, effective = record["models"][0], record["effective"]
        if effective in (None, chosen["id"]):
            return model_of(question, chosen, fitted=fitted)
        warnings.warn(f"The refit of the best model {chosen['name']} failed: the next refitted model, {effective}, answers.", UserWarning, stacklevel=4)
        return model_of(question, self.models.get(effective)._about, fitted=fitted)

    def predict(self, data: Any, sample_ids: Any = None, predictor: str | None = None) -> Predictions:
        """Predict new rows with the best model: see `Model.predict`."""
        return self._shortcut.predict(data, sample_ids, predictor)

    def transform(self, data: Any, step: str | None = None, sample_ids: Any = None) -> list[StepRows]:
        """New rows after the fitted steps of the best model: see `Model.transform`."""
        return self._shortcut.transform(data, step, sample_ids)

    def explain(self, data: Any, **options: Any) -> Any:
        """Explain the predictions of the best model. The options are those of the function `explain`."""
        return self._shortcut.explain(data, **options)

    def retrain(self, data: Any, mode: str = "full", new_model: Any = None, random_state: int | None = None) -> Results | Model:
        """Train the best model again on new data: see `Model.retrain`."""
        return self._shortcut.retrain(data, mode, new_model, random_state)

    def calibrate(self, data: Any, **options: Any) -> dict[str, Any]:
        """Calibrate the intervals or the class sets of the best model. The options are those of the function `calibrate`."""
        return self._shortcut.calibrate(data, **options)

    def robustness(self, data: Any, scenarios: Sequence[Mapping[str, Any]] = (), **options: Any) -> dict[str, Any]:
        """Score the best model when its spectra change. The options are those of the function `robustness`."""
        return self._shortcut.robustness(data, scenarios, **options)

    def export(self, path: str | Path, contents: Any = "model") -> Path:
        """Write the `.n4a` file of the best model: see `Model.export`."""
        return self._shortcut.export(path, contents)

    def export_model(self, path: str | Path, fold: str | None = None) -> Path:
        """Write the best fitted model alone, in the format of its library: see `Model.export_model`."""
        return self._shortcut.export_model(path, fold)


def open_results(path: str | Path, sdk: Sdk | None = None) -> Results:
    """Open what `Results.save` wrote, a folder or a zip file, or a `.n4a` file that holds results.

    Example:
        >>> open_results("wheat").models.table()
    """
    from ._native import ResultsHandle

    return Results(ResultsHandle.open(Path(path).resolve()), sdk or Sdk())
