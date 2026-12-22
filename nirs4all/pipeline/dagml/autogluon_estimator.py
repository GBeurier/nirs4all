"""Cloneable DAG host adapter for AutoGluon's directory-backed predictor."""

from __future__ import annotations

import io
import math
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from nirs4all.core.task_type import TaskType
from nirs4all.utils.backend import require_backend

_PROBLEM_TYPES = {
    TaskType.REGRESSION: "regression",
    TaskType.BINARY_CLASSIFICATION: "binary",
    TaskType.MULTICLASS_CLASSIFICATION: "multiclass",
}


def autogluon_step_estimator(step: dict[str, Any]) -> DagMLAutoGluonEstimator | None:
    """Adapt the explicit configurations routed to the legacy AutoGluon controller.

    Legacy reads constructor/fit options from the step's top-level ``params``
    and applies ``model_params`` as overrides. The nested ``model`` value is a
    framework selector; its own params are not used by that controller.
    """
    model = step.get("model")
    selected = (
        step.get("framework") == "autogluon"
        or isinstance(model, dict) and model.get("framework") == "autogluon"
        or getattr(type(model), "__module__", "").startswith("autogluon.")
        or isinstance(model, type) and model.__module__.startswith("autogluon.")
    )
    if not selected:
        return None
    params = dict(step.get("params") or {})
    params.update(step.get("model_params") or {})
    return DagMLAutoGluonEstimator(params=params)


def validate_autogluon_host_step(step: dict[str, Any]) -> None:
    """Admit fixed CPU LightGBM controls for a retained AutoGluon predictor."""
    refusal = "Measured AutoGluon requires fixed CPU GBM controls"
    if set(step) - {"model", "framework", "params", "model_params", "train_params", "refit_params", "name"}:
        raise ValueError(refusal)
    if step.get("framework", "autogluon") != "autogluon" or not isinstance(step.get("name", "AutoGluon"), str):
        raise ValueError(refusal)
    for key in ("params", "model_params", "train_params", "refit_params"):
        controls = step.get(key)
        if controls is None:
            continue
        if type(controls) is not dict or set(controls) - {"hyperparameters", "presets", "time_limit", "num_gpus", "num_cpus", "verbosity"}:
            raise ValueError(refusal)
        if "hyperparameters" in controls:
            models = controls["hyperparameters"]
            if type(models) is not dict or set(models) != {"GBM"}:
                raise ValueError(refusal)
            gbm = models["GBM"]
            if type(gbm) is not dict or set(gbm) - {"num_boost_round"}:
                raise ValueError(refusal)
            rounds = gbm.get("num_boost_round", 1)
            if type(rounds) is not int or rounds < 1:
                raise ValueError(refusal)
        if controls.get("presets", "medium_quality") != "medium_quality":
            raise ValueError(refusal)
        seconds = controls.get("time_limit", 1)
        cores = controls.get("num_cpus", 1)
        gpus = controls.get("num_gpus", 0)
        verbosity = controls.get("verbosity", 0)
        if (type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0
                or type(cores) is not int or cores < 1 or type(gpus) is not int or gpus != 0
                or type(verbosity) is not int or not 0 <= verbosity <= 4):
            raise ValueError(refusal)
    if not any("hyperparameters" in (step.get(key) or {}) for key in ("params", "model_params", "train_params")):
        raise ValueError(refusal)


class DagMLAutoGluonEstimator(BaseEstimator):
    """Fit one AutoGluon predictor per DAG fold and keep its artifact replayable."""

    def __init__(
        self, params: dict[str, Any] | None = None, fit_params: dict[str, Any] | None = None,
        task_type: str | None = None,
    ) -> None:
        self.params = params
        self.fit_params = fit_params
        self.task_type = task_type

    @property
    def _estimator_type(self) -> str | None:
        task = getattr(self, "task_type", None)
        if task is None:
            return None
        return "classifier" if TaskType(task).is_classification else "regressor"

    def __sklearn_tags__(self) -> Any:
        from sklearn.utils import ClassifierTags, RegressorTags

        tags = super().__sklearn_tags__()
        tags.estimator_type = self._estimator_type
        tags.target_tags.required = True
        if tags.estimator_type == "classifier":
            tags.classifier_tags = ClassifierTags()
        elif tags.estimator_type == "regressor":
            tags.regressor_tags = RegressorTags()
        return tags

    def fit(self, X: Any, y: Any) -> DagMLAutoGluonEstimator:
        require_backend("autogluon", feature="AutoGluon AutoML")
        from autogluon.tabular import TabularPredictor

        values = np.asarray(y)
        if values.ndim > 1 and values.shape[1] != 1:
            raise ValueError("AutoGluon TabularPredictor requires one target column")
        labels = values.reshape(-1)
        if self.task_type is None:
            raise ValueError("AutoGluon requires a declared dataset task before fitting")
        problem_type = _PROBLEM_TYPES[TaskType(self.task_type)]
        if problem_type != "regression":
            self.classes_ = np.unique(labels)
        options = dict(self.params or {})
        random_state = options.pop("random_state", None)
        predictor_options = {
            "label": "__target__",
            "path": tempfile.mkdtemp(prefix="nirs4all_autogluon_"),
            "problem_type": problem_type,
            "verbosity": options.pop("verbosity", 0),
        }
        if "eval_metric" in options:
            predictor_options["eval_metric"] = options.pop("eval_metric")
        fit_options = {"presets": "medium_quality", **options, **(self.fit_params or {})}
        if random_state is not None:
            fit_options["ag_args_fit"] = {**fit_options.get("ag_args_fit", {}), "random_seed": random_state}
        train = pd.DataFrame(np.asarray(X))
        train["__target__"] = labels
        self.predictor_ = TabularPredictor(**predictor_options)
        self.predictor_.fit(train, **fit_options)
        if problem_type == "regression":
            self.__dict__.pop("classes_", None)
        self._validate_class_axis()
        self.n_features_in_ = train.shape[1] - 1
        return self

    def predict(self, X: Any) -> np.ndarray:
        if not hasattr(self, "predictor_"):
            raise ValueError("AutoGluon predictor is not fitted")
        output = np.asarray(self.predictor_.predict(pd.DataFrame(np.asarray(X))))
        return output.reshape(-1, 1) if output.ndim == 1 else output

    def predict_proba(self, X: Any) -> np.ndarray:
        if not hasattr(self, "predictor_"):
            raise ValueError("AutoGluon predictor is not fitted")
        if not hasattr(self, "classes_"):
            raise ValueError("AutoGluon regression does not produce class probabilities")
        probabilities = self.predictor_.predict_proba(pd.DataFrame(np.asarray(X)))
        if not np.array_equal(probabilities.columns, self.classes_):
            raise ValueError("AutoGluon probability columns differ from the fitted class order")
        return np.asarray(probabilities)

    def _validate_class_axis(self) -> None:
        if hasattr(self, "classes_") and not np.array_equal(self.predictor_.class_labels, self.classes_):
            raise ValueError("AutoGluon predictor labels differ from the fitted class order")

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        predictor = state.pop("predictor_", None)
        state.pop("_external_directory_owner", None)
        if state.get("_external_artifact_id") is not None:
            return state
        if predictor is not None:
            directory = Path(predictor.path)
            payload = io.BytesIO()
            with zipfile.ZipFile(payload, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for file in sorted(directory.rglob("*")):
                    if file.is_file():
                        archive.write(file, file.relative_to(directory))
            state["_predictor_directory"] = payload.getvalue()
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        directory_bytes = state.pop("_predictor_directory", None)
        self.task_type = None  # Not saved by nirs4all 1.10 and older.
        self.__dict__.update(state)
        if directory_bytes is not None:
            require_backend("autogluon", feature="AutoGluon archive replay")
            from autogluon.tabular import TabularPredictor

            directory = Path(tempfile.mkdtemp(prefix="nirs4all_autogluon_replay_"))
            with zipfile.ZipFile(io.BytesIO(directory_bytes)) as archive:
                for member in archive.infolist():
                    destination = (directory / member.filename).resolve()
                    if not destination.is_relative_to(directory.resolve()):
                        raise ValueError("AutoGluon artifact contains a path outside its model directory")
                    archive.extract(member, directory)
            self.predictor_ = TabularPredictor.load(str(directory))
            self._validate_class_axis()

    def load_external_directory(self, directory: Path) -> None:
        """Load a verified sidecar after the enclosing archive has been checked."""
        require_backend("autogluon", feature="AutoGluon archive replay")
        from autogluon.tabular import TabularPredictor

        self.predictor_ = TabularPredictor.load(str(directory))
        self._validate_class_axis()
        self.__dict__.pop("_external_artifact_id", None)
