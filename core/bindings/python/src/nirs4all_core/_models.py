"""The models of some results, and one model with its fitted state."""

from __future__ import annotations

import json
import warnings
from collections.abc import Iterator, Mapping, Sequence
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, overload

from ._exported_model import unpickled, write_model
from ._frame import placed, read_frame, shown
from ._native_pipeline import plain
from ._predictions import Predictions
from ._question import Question, given
from ._recipe import as_read
from ._step_rows import StepRows, step_rows

if TYPE_CHECKING:
    from ._native import ModelHandle
    from ._results import Results
    from ._sdk import Sdk


class Models:
    """A selection of models.

    `filter`, `sort`, `top`, `score_on` and `average_scans` give a new selection, and apply in the order of the calls. Core
    answers when a table, a model or the length is read.

    Example:
        >>> result.models.filter(preprocessings="SNV*").sort("test.rmse").table()
        >>> [model.score("test.rmse") for model in result.models.top(3)]
    """

    def __init__(self, question: Question) -> None:
        self._question = question

    def filter(self, **conditions: Any) -> Models:
        """Keep the models whose fields have these values.

        A condition is a value, a list of accepted values, a pattern such as ``SNV*``, limits ``{"min": 0.1, "max": 0.3}``, or None for a
        field without a value. ``params``, ``choices`` and ``scores`` take a mapping by name.

        Example:
            >>> result.models.filter(dataset="corn", params={"n_components": {"max": 10}})
        """
        return Models(self._question.then("filter", where=conditions))

    def sort(self, by: str | None = None, descending: bool | None = None) -> Models:
        """Order the models by a score, the best one first. Without `by`, by the score that chose."""
        return Models(self._question.then("sort", **given(by=by, descending=descending)))

    def top(self, n: int, by: str | None = None, each: str | Sequence[str] | None = None) -> Models:
        """The `n` best models, or the `n` best for each value of the fields `each`."""
        return Models(self._question.then("top", **given(n=n, by=by, each=each)))

    def get(self, model: str | int) -> Model:
        """The model with this id or at this place."""
        return Models(self._question.then("get", models=[model]))[0]

    def score_on(self, unit: str | None = None, target: str | None = None, output: str | None = None) -> Models:
        """Count the next scores by ``scan`` or by ``sample``, on one target, or on one output of the models."""
        return Models(self._question.then("score_on", **given(unit=unit, target=target, output=output)))

    def average_scans(self, by: str | Sequence[str] | None = None, method: str | None = None, exclude_outliers: bool | None = None,
                      outlier_level: float | None = None, weights: str | None = None) -> Models:
        """Join the scans of each sample before the scores.

        Args:
            by: The metadata columns that name a sample. Those that the run declares, when absent.
            method: ``mean``, ``median`` or ``vote``.
            exclude_outliers: Leave out the scans that are far from the others of their sample.
            outlier_level: The level of this test.
            weights: The metadata column that says how much each scan counts in a mean.
        """
        fields = given(by=by, method=method, exclude_outliers=exclude_outliers, outlier_level=outlier_level, weights=weights)
        return Models(self._question.then("average_scans", **fields))

    @cached_property
    def _models(self) -> list[Model]:
        answer = self._question.ask("models").record
        if answer["notes"]:
            warnings.warn("\n".join(answer["notes"]), UserWarning, stacklevel=4)
        # A model keeps how its selection counts the scores.
        scoring = tuple(one for one in self._question.select if one["op"] in ("score_on", "average_scans"))
        return [model_of(self._question, described, scoring) for described in answer["models"]]

    def __len__(self) -> int:
        return len(self._models)

    def __iter__(self) -> Iterator[Model]:
        return iter(self._models)

    @overload
    def __getitem__(self, place: int) -> Model: ...

    @overload
    def __getitem__(self, place: slice) -> list[Model]: ...

    def __getitem__(self, place: int | slice) -> Model | list[Model]:
        return self._models[place]

    def table(self, columns: Sequence[str] | None = None, offset: int = 0, limit: int | None = None) -> Any:
        """One line for each model. `columns` names fields of a model and scores, as ``["name", "test.rmse"]``."""
        return self._question.table("table", columns=columns, offset=offset, limit=limit)

    def predictions(self, partition: str | Sequence[str] | None = None, predictor: str | None = None) -> Predictions:
        """The predictions of these models. Without `partition`, those that chose the model."""
        return Predictions(self._question, given(partition=partition, predictor=predictor))

    def sample_errors(self, partition: str | None = None) -> Any:
        """The errors of the models on each sample."""
        return self._question.table("sample_errors", partition=partition)

    def scores(self, each: str | Sequence[str] | None = None) -> Any:
        """All the scores. `each` adds a line for each ``target``, ``class`` or ``fold``."""
        return self._question.table("scores", each=each)

    def folds(self) -> Any:
        """One line for each fold of each model."""
        return self._question.table("folds")

    def compare(self, reference: str | None = None, score: str | None = None, test: str | None = None, adjust: str | None = None,
                group: str | None = None, level: float | None = None, random_state: int | None = None) -> Any:
        """Compare models with a reference on the samples that they share.

        Args:
            reference: The id of a model, or ``all`` for each pair. The best model, when absent.
            score: The score to compare.
            test: ``bootstrap``, ``t``, ``wilcoxon``, ``corrected_t``, ``mcnemar`` or ``friedman``.
            adjust: ``holm``, ``bh`` or ``none``, for several comparisons.
            group: The metadata column of the independent groups.
            level: The level of the intervals.
            random_state: The seed of the bootstrap.
        """
        return self._question.table("compare", reference=reference, score=score, test=test, adjust=adjust, group=group, level=level, random_state=random_state)

    def summary(self, each: str | Sequence[str] | None = None, scores: str | Sequence[str] | None = None, folds: bool = False, level: float | None = None) -> Any:
        """Count, mean, deviation, quartiles and limits of the scores for each group of models."""
        return self._question.table("summary", each=each, scores=scores, folds=folds, level=level)

    def consensus(self, by: str | None = None, over: str | None = None, method: str | None = None) -> Any:
        """One rank of the recipes over several datasets. `method` is ``borda``, ``copeland`` or ``geometric_mean``."""
        return self._question.table("consensus", by=by, over=over, method=method)

    def report(self, vocabulary: str | None = None) -> Any:
        """The usual table of a calibration, in the words of ``nirs`` or of ``ml``."""
        return self._question.table("report", vocabulary=vocabulary)

    def top_preprocessings(self, n: int | None = None, by: str | None = None, exclude: str | Sequence[str] | None = None) -> list[Any]:
        """The best different chains of preprocessing, as steps for a recipe.

        Example:
            >>> chains = result.models.top_preprocessings(3)
            >>> nirs4all.run([{"_or_": chains}, {"model": PLSRegression(8)}], dataset)
        """
        return list(self._question.ask("top_preprocessings", n=n, by=by, exclude=exclude).record["steps"])

    def timings(self) -> Any:
        """The seconds of each step and fold."""
        return self._question.table("timings")

    def provenance(self) -> Any:
        """Where each model comes from, and the versions."""
        return self._question.table("provenance")

    def chart(self, name: str, file: str | Path | None = None, **options: Any) -> Any:
        """A chart of these models, which is also written in `file`.

        Example:
            >>> result.models.chart("score_heatmap", x="name", y="preprocessings")
        """
        return self._question.chart(name, file, options)

    def save(self, path: str | Path, what: str = "table", caption: str | None = None, label: str | None = None, digits: int | None = None, **options: Any) -> Path:
        """Write a table: ``table``, ``report``, ``summary``, ``compare``, ``consensus``, ``scores`` or ``folds``.

        The suffix gives the format: ``csv``, ``parquet``, ``md``, ``tex``, ``html`` or ``json``. The options are those of the method.

        Example:
            >>> result.models.save("models.tex", "compare", caption="Differences with the best model", reference="all")
        """
        return self._question.save(path, {"what": what, **given(**options)}, caption=caption, label=label, digits=digits)

    def text(self) -> str:
        """What a person reads first."""
        return self._question.text()

    def __repr__(self) -> str:
        return self.text()


class _Field:
    """A field of the description of a model. It is None for a file without results."""

    def __init__(self, help: str) -> None:
        self.__doc__ = help

    def __set_name__(self, owner: type, name: str) -> None:
        self._name = name

    def __get__(self, model: Model | None, owner: type) -> Any:
        return self if model is None else as_read(model._about.get(self._name))


class Model:
    """One model: of a run, or of its file.

    A model of a run that is not refitted has scores and predictions, and cannot predict new rows. A file has the scores when it
    was written with them.

    Example:
        >>> model = result.best
        >>> model.score("test.rmse"), model.params
        >>> model.predict(X_new).predicted
        >>> model.export("model.n4a")
        >>> nirs4all.load_model("model.n4a").predict(X_new)
    """

    id = _Field("The identifier of the model.")
    name = _Field("The name of the model.")
    operator = _Field("The class of the model.")
    preprocessings = _Field("The steps before the model, as one text.")
    branch = _Field("The branch of the recipe.")
    source = _Field("The source of the data, when the model reads one of several.")
    group = _Field("The group of samples of a model that is fitted for each group.")
    params = _Field("The parameters, with those that a search found.")
    refit_params = _Field("The parameters of the refit alone.")
    choices = _Field("The choices of the recipe that made this variant.")
    dataset = _Field("The name of the dataset.")
    run = _Field("The identifier of the run.")
    recipe_id = _Field("The identifier of the recipe.")
    task = _Field("``regression`` or ``classification``.")
    role = _Field("What the model is for: a candidate, or the input of another one.")
    input_of = _Field("The stacks that read this model.")
    targets = _Field("The ``name``, the ``unit`` and the ``classes`` of each target.")
    refitted = _Field("Whether the model was fitted on all the training rows.")
    chosen = _Field("Whether the run chose this model.")
    selected_by = _Field("The criterion that refitted the model.")
    metric = _Field("The metric of the selection, as `rmse`.")
    state = _Field("Whether the fits are complete.")
    error = _Field("Why a fit failed.")
    seconds = _Field("The duration of the fits.")
    n_features = _Field("The number of columns that the model reads.")
    n_train = _Field("The number of rows that the refit learned.")
    n_excluded = _Field("The number of training rows that the recipe left out.")
    seed = _Field("The random state of the model.")
    search = _Field("The search of the parameters: ``metric``, ``score``, ``params``, ``n_trials`` and ``engine``.")

    def __init__(self, sdk: Sdk, about: Mapping[str, Any] | None = None, question: Question | None = None, fitted: ModelHandle | None = None) -> None:
        self._sdk, self._described, self._results, self._given = sdk, about, question, fitted

    def __deepcopy__(self, memo: dict[int, Any]) -> Model:
        return self  # A model never changes.

    @cached_property
    def _about(self) -> Mapping[str, Any]:
        return self._facts if self._described is None else self._described

    @cached_property
    def _fitted(self) -> ModelHandle:
        """The fitted model. Core refuses a model without a refit."""
        return self._question.handle.model(self._about["id"]) if self._given is None else self._given

    @cached_property
    def _facts(self) -> dict[str, Any]:
        return dict(json.loads(self._fitted.facts()))

    @property
    def _question(self) -> Question:
        if self._results is None:
            raise ValueError("The file of this model has no results. Write them with `model.export(path, contents=\"results\")`.")
        return self._results

    @property
    def steps(self) -> list[dict[str, Any]]:
        """The steps before the model: ``name``, ``operator``, ``params`` and ``seed``."""
        found = self._about.get("steps")
        return list(as_read(self._fitted_steps if found is None else found))

    @cached_property
    def _fitted_steps(self) -> list[dict[str, Any]]:
        """The fitted steps, with the ``node``, the ``kind``, the ``branch`` and the ``sources`` of each one."""
        return list(json.loads(self._fitted.steps()))

    @property
    def classes(self) -> list[Any] | None:
        """The names of the classes, or None for a regression. One list for each target when there are several."""
        if "targets" not in self._about:
            return self._facts.get("class_names") or None
        found = [target["classes"] for target in self._about["targets"]]
        return (found[0] if len(found) == 1 else found) if any(found) else None

    @property
    def inputs(self) -> Models:
        """The base models of a stack."""
        question = self._question
        return Models(Question(question.handle, question.sdk).then("get", models=self._about["inputs"]))

    def score(self, score: Any = None, partition: str | None = None) -> float:
        """One score. Without a name, the score that chose the model. An error of your own metric comes to you.

        Args:
            score: A name, such as ``rmse`` or ``test.rmse``. Or your own metric: a function of the measured and of the predicted values, a
                scorer of scikit-learn, a metric of PyTorch or Keras, or an object with a method ``score``.
            partition: ``test``, ``cv``, ``cv_mean``, ``validation`` or ``train``.

        Example:
            >>> model.score("rmse", "test")
            >>> model.score(lambda measured, predicted: abs(measured - predicted).max(), "test")
        """
        return self._question.score(score, partition)

    def scores(self, each: str | Sequence[str] | None = None) -> Any:
        """All the scores of the model. `each` adds a line for each ``target``, ``class`` or ``fold``."""
        return self._question.table("scores", each=each)

    def predictions(self, partition: str | Sequence[str] | None = None, predictor: str | None = None) -> Predictions:
        """The predictions of the run. `predictor` is ``refit``, ``average``, ``weighted_average`` or a fold."""
        return Predictions(self._question, given(partition=partition, predictor=predictor))

    def folds(self) -> Any:
        """One line for each fold."""
        return self._question.table("folds")

    def timings(self) -> Any:
        """The seconds of each step and fold."""
        return self._question.table("timings")

    def report(self, vocabulary: str | None = None) -> dict[str, Any]:
        """Two tables, in the words of ``nirs`` or of ``ml``.

        ``scores`` is the line of this model in the usual table of a calibration. ``partitions`` has the scores of each partition, with
        the mean and the spread of its measured values.

        Example:
            >>> result.best.report()["partitions"]
        """
        scores, partitions = self._question.ask("report", vocabulary=vocabulary).tables
        return {"scores": shown(scores), "partitions": shown(partitions)}

    def score_on(self, unit: str | None = None, target: str | None = None, output: str | None = None) -> Model:
        """The same model with other scores: see `Models.score_on`."""
        return self._counting("score_on", given(unit=unit, target=target, output=output))

    def average_scans(self, by: str | Sequence[str] | None = None, method: str | None = None, exclude_outliers: bool | None = None,
                      outlier_level: float | None = None, weights: str | None = None) -> Model:
        """The same model with its scans joined by sample: see `Models.average_scans`."""
        return self._counting("average_scans", given(by=by, method=method, exclude_outliers=exclude_outliers, outlier_level=outlier_level, weights=weights))

    def _counting(self, op: str, fields: dict[str, Any]) -> Model:
        return Model(self._sdk, self._described, self._question.then(op, **fields), self._given)

    def chart(self, name: str, file: str | Path | None = None, **options: Any) -> Any:
        """A chart of this model, such as ``measured_predicted``, which is also written in `file`."""
        return self._question.chart(name, file, options)

    def text(self) -> str:
        """What a person reads first."""
        if self._results is None:
            return f"{self.name or 'A fitted model'}, without results"
        return self._results.text()

    def __repr__(self) -> str:
        return self.text()

    def predict(self, data: Any, sample_ids: Any = None, predictor: str | None = None) -> Predictions:
        """Predict new rows. A dataset with measured values gives the scores too.

        Args:
            data: An array, a table, or a dataset as for `run`.
            sample_ids: The names of the rows.
            predictor: ``refit``, or ``average``, ``weighted_average`` or the name of a fold for a run with ``keep_models="all"``.

        Example:
            >>> model.predict(X_new, sample_ids=names).table()
            >>> model.predict((X_new, y_new)).score("rmse")
        """
        handle = self._sdk.call(self._fitted.predictions, self._sdk.rows(data, sample_ids) | given(predictor=predictor))
        made = Predictions(Question(handle, self._sdk))
        _say(made.warnings)
        return made

    def transform(self, data: Any, step: str | None = None, sample_ids: Any = None) -> list[StepRows]:
        """New rows after the fitted steps.

        Without `step`, the rows as the model reads them: one table, or several for a stack and for the models of a branch. `step` is
        the name of a step: one that several branches or sources have gives one table for each of them.
        """
        frame = read_frame(self._sdk.call(self._fitted.transform, self._sdk.rows(data, sample_ids) | given(step=step)))
        answer = placed(frame.record, frame)
        _say(answer.get("warnings") or [])
        return step_rows(answer)

    def explain(self, data: Any, **options: Any) -> Any:
        """Explain the predictions. The options are those of the function `explain`."""
        return self._sdk.explain(self, data, **options)

    def _explanation(self, rows: Mapping[str, Any], options: Mapping[str, Any]) -> dict[str, Any]:
        """The record of an explanation, from the fields of new rows."""
        answer = json.loads(self._sdk.call(self._fitted.explain, {**rows, "options": options}))
        _say(answer.get("warnings") or [])
        return dict(answer)

    def retrain(self, data: Any, mode: str = "full", new_model: Any = None, random_state: int | None = None) -> Results | Model:
        """Train again on new data.

        Args:
            data: A dataset with its targets.
            mode: ``full`` runs the recipe with its variants, its search and its folds, and gives `Results`. ``model`` runs the steps and the
                parameters of this model alone with the folds, and gives `Results`. ``transfer`` keeps the fitted steps, fits the last
                model alone and gives a `Model`.
            new_model: The operator that replaces the last model of a transfer.
            random_state: The seed of a training with folds.
        """
        from ._results import Results

        recipe = None if new_model is None else self._sdk.recipe(new_model)
        request = {**self._sdk.training(data), "mode": mode, **given(new_model=recipe, random_state=random_state)}
        results, model, said = self._sdk.call(self._fitted.retrain, request)
        if results is None:
            _say(said)
            return Model(self._sdk, fitted=model)
        made = Results(results, self._sdk)
        _say(made.warnings)
        return made

    def calibrate(self, data: Any, **options: Any) -> dict[str, Any]:
        """Calibrate the intervals or the class sets on labelled rows. The options are those of the function `calibrate`."""
        return self._sdk.calibrate(self, data, **options)

    def robustness(self, data: Any, scenarios: Sequence[Mapping[str, Any]] = (), **options: Any) -> dict[str, Any]:
        """Score the model when its spectra change. The options are those of the function `robustness`."""
        return self._sdk.robustness(self, data, scenarios, **options)

    def _answer(self, command: str, request: dict[str, Any]) -> dict[str, Any]:
        """The answer to a request of `calibrate` or of `robustness`."""
        return dict(json.loads(self._sdk.call(getattr(self._fitted, command), request)))

    def export(self, path: str | Path, contents: Any = "model") -> Path:
        """Write the `.n4a` file of the model with its recipe.

        Args:
            path: The file. The suffix `.n4a` is added when it is absent.
            contents: ``model``, ``results`` or ``all``, a list of parts, or a mapping of parts with their options. With ``model`` the
                file holds no data of the laboratory.

        Example:
            >>> model.export("model.n4a", contents="results")
        """
        receipt = json.loads(self._fitted.export(Path(path).resolve(), json.dumps(contents, default=plain)))
        _say(receipt.get("warnings") or [])
        return Path(path).with_name(Path(receipt["path"]).name)

    def export_model(self, path: str | Path, fold: str | None = None) -> Path:
        """Write the fitted model alone, without the steps before it, in the format of its library.

        The suffix gives the format: ``.joblib`` or ``.pkl`` for any model, ``.keras`` or ``.h5``, ``.pt``, ``.n4me``, ``.json`` or ``.cbm``. A
        warning says what the file leaves out. `fold` names the model of one fold, which a run with ``keep_models="all"`` keeps.
        """
        path, classes = Path(path), self.classes or []
        # Core gives the model of a library of Python by itself, and the one of Methods by its node.
        node = self._about.get("node") if fold is None else None
        model = unpickled(self._fitted.fitted_model(fold) if node is None else self._fitted.fitted_step(node), lambda: classes)
        if model is None:
            raise ValueError(f"`{node}` keeps no fitted object. Write the whole recipe with `export(\"model.n4a\")`.")
        write_model(model, {step["kind"] for step in self._fitted_steps} | ({"model"} if self._about.get("inputs") else set()), classes, path)
        return path

    def fitted_step(self, step: str) -> Any:
        """The fitted object of a step: of its Python library, or an estimator of n4m. None for a step that learns nothing.

        `step` is its name, or its ``node`` when several branches or sources have this name.
        """
        nodes = [one["node"] for one in self._fitted_steps if step in (one["node"], one["name"])]
        if len(nodes) > 1:
            raise ValueError(f"Several steps have the name `{step}`. Give one of their nodes: {', '.join(nodes)}.")
        return unpickled(self._fitted.fitted_step(nodes[0] if nodes else step), lambda: self.classes or ())


def model_of(question: Question, described: Mapping[str, Any], scoring: tuple[Mapping[str, Any], ...] = (), fitted: ModelHandle | None = None) -> Model:
    """The model of a description of Core. `question` is one to the results that have it."""
    own = Question(question.handle, question.sdk, ({"op": "get", "models": [described["id"]]}, *scoring))
    return Model(question.sdk, described, own, fitted)


def load_model(path: str | Path, sdk: Sdk) -> Model:
    """Read the model of a `.n4a` or of an `.onnx`, with its scores when the file holds them."""
    from ._native import ModelHandle, ResultsHandle

    path = Path(path).resolve()
    fitted = ModelHandle.open(path)
    if (own := json.loads(fitted.facts()).get("id")) is not None:
        results = Question(ResultsHandle.open(path), sdk)
        for described in results.then("filter", where={"id": own}).ask("models").record["models"]:
            return model_of(results, described, fitted=fitted)
    return Model(sdk, fitted=fitted)


def _say(texts: Sequence[str]) -> None:
    """Show the warnings of Core, such as another version of the library of a model."""
    for text in texts:
        warnings.warn(text, UserWarning, stacklevel=3)
