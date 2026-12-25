"""Target-output transforms attached only to captured host artifacts.

Training and native scoring operate in the model's declared numeric target space.
Exported predictors additionally need to restore the labels supplied by the
user. Keeping that decoder outside the runtime ``y_processing`` transform
prevents decoded labels from leaking back into DAG score blocks.
"""

from __future__ import annotations

import copy
import warnings
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, TransformerMixin, clone, is_classifier, is_regressor
from sklearn.model_selection._search import BaseSearchCV
from sklearn.pipeline import Pipeline

from .errors import DagMlUnsupported


class CapturedTargetTransform(TransformerMixin, BaseEstimator):
    """Compose an optional model-target transform with a fitted label decoder."""

    def __init__(self, transformer: Any, decoder: Any) -> None:
        self.transformer = transformer
        self.decoder = decoder

    def fit(self, y: Any, *_args: Any, **_kwargs: Any) -> CapturedTargetTransform:
        if self.transformer is not None:
            self.transformer.fit(y)
        return self

    def fit_transform(self, y: Any, *_args: Any, **_kwargs: Any) -> Any:
        if self.transformer is None:
            return np.asarray(y)
        return self.transformer.fit_transform(y)

    def transform(self, y: Any) -> Any:
        if self.transformer is None:
            return np.asarray(y)
        return self.transformer.transform(y)

    def inverse_numeric(self, y: Any) -> Any:
        """Restore numeric target space without decoding labels."""
        if self.transformer is None:
            return np.asarray(y)
        return self.transformer.inverse_transform(y)

    def decode(self, y: Any) -> Any:
        """Decode numeric targets to the labels supplied by the user."""
        return self.decoder.inverse_transform(y)

    def inverse_transform(self, y: Any) -> Any:
        return self.decode(self.inverse_numeric(y))

    @property
    def classes_(self) -> Any:
        """Expose the captured public class axis when the decoder has one."""
        classes = getattr(self.decoder, "classes_", None)
        if classes is not None:
            return classes
        columns = getattr(self.decoder, "column_transformers", None)
        if isinstance(columns, dict) and len(columns) == 1:
            member = next(iter(columns.values()))
            classes = getattr(member, "classes_", None)
            if classes is not None:
                return classes
        raise AttributeError("captured target decoder has no single class axis")


class TwoClassRegressor(ClassifierMixin, BaseEstimator):
    """A regressor on the numbers 0 and 1 of two classes that predicts the nearest class: PLS-DA for a PLS regression."""

    def __init__(self, regressor: Any) -> None:
        self.regressor = regressor

    def fit(self, X: Any, y: Any, **options: Any) -> TwoClassRegressor:
        self.classes_ = np.unique(y)
        self.regressor_ = clone(self.regressor).fit(X, y, **options)
        return self

    def predict(self, X: Any) -> np.ndarray:
        values = np.asarray(self.regressor_.predict(X), dtype=float).ravel()
        return np.asarray(np.where(values >= self.classes_.mean(), self.classes_[-1], self.classes_[0]))


def declares_task(estimator: Any, task: str) -> bool:
    """Whether a model says that it is a regressor or a classifier.

    scikit-learn reads tags. ``class M(BaseEstimator, RegressorMixin)``, the usual order before
    scikit-learn 1.7, hides the tag of its mixin, and a class without ``BaseEstimator`` has no tags.
    The mixins count only then: a classifier built on ``PLSRegression`` inherits ``RegressorMixin`` too.
    """
    mixin, is_task = (ClassifierMixin, is_classifier) if task == "classification" else (RegressorMixin, is_regressor)
    while isinstance(estimator, Pipeline):
        estimator = estimator.steps[-1][1]
    if isinstance(estimator, ClassifierMixin) and isinstance(estimator, RegressorMixin):  # class PLSDA(PLSRegression, ClassifierMixin)
        return task == "classification"
    try:
        if is_classifier(estimator) or is_regressor(estimator):
            return bool(is_task(estimator))
    except (AttributeError, TypeError):
        pass
    return isinstance(estimator, mixin)


def _held_models(candidate: Any) -> list[Any]:
    """The models that do the task of the object. The ``estimator`` of a class of the user can have the other task."""
    names = ("model", "_model", "_final_estimator", "estimator") if isinstance(candidate, BaseSearchCV) else ("model", "_model", "_final_estimator")
    return [getattr(candidate, name, None) for name in names]


def _predicts_encoded_classes(estimator: Any) -> bool:
    """Whether a fitted estimator's ``predict`` output is a class index."""
    candidates = [estimator]
    seen: set[int] = set()
    while candidates:
        candidate = candidates.pop()
        if candidate is None or id(candidate) in seen:
            continue
        seen.add(id(candidate))
        # A network of the SDK declares its task, not scikit-learn tags.
        if declares_task(candidate, "classification") or "classification" in str(getattr(candidate, "task_type", None)):
            return True
        if not declares_task(candidate, "regression"):
            candidates.extend(_held_models(candidate))
    return False


def captured_target_transform(transformer: Any, decoder: Any, estimator: Any) -> Any:
    """Attach public label decoding only to estimators that emit class indices."""
    if (decoder is None or isinstance(transformer, (CapturedTargetTransform, CategoricalTargetTransform))
            or not _predicts_encoded_classes(estimator)):
        return transformer
    return CapturedTargetTransform(transformer, decoder)


class CategoricalTargetTransform(TransformerMixin, BaseEstimator):
    """A fitted target discretizer whose prediction domain is its class IDs.

    The learned transform remains available for fold-local score targets and
    replay, while class predictions never inverse-transform to bin centers.
    """

    def __init__(self, transformer: Any) -> None:
        self.transformer = transformer
        self.target_domain_policy_: dict[str, Any] | None = None
        self.target_domain_: dict[str, Any] | None = None
        self.input_transformer_: Any = None

    def fit(self, y: Any, *_args: Any, **_kwargs: Any) -> CategoricalTargetTransform:
        self.transformer.fit(y)
        return self

    def fit_transform(self, y: Any, *_args: Any, **_kwargs: Any) -> Any:
        return self.transformer.fit_transform(y)

    def transform(self, y: Any) -> Any:
        return self.transformer.transform(y)

    def inverse_transform(self, y: Any) -> np.ndarray:
        """Keep predictions in the categorical output domain."""
        return np.asarray(y)


def has_categorical_target_output(transformer: Any) -> bool:
    """Recognize owner-defined ordinal binning, including composed target chains."""
    from n4m import roles
    from sklearn.preprocessing import KBinsDiscretizer


    if isinstance(transformer, CategoricalTargetTransform):
        return True
    if isinstance(transformer, roles.RangeDiscretizer):
        return True
    if isinstance(transformer, roles.IntegerKBinsDiscretizer) and not transformer.return_centers:
        raise DagMlUnsupported("categorical target binning needs return_centers=True to preserve the fitted class domain")
    if isinstance(transformer, (KBinsDiscretizer, roles.IntegerKBinsDiscretizer)):
        return bool(transformer.encode == "ordinal")
    steps = getattr(transformer, "steps", None)
    if isinstance(steps, (list, tuple)) and steps:
        final = steps[-1]
        return has_categorical_target_output(final[1] if isinstance(final, tuple) else final)
    return False


def _contains_target_binning(operator: Any) -> bool:
    from nirs4all.pipeline.config.component_serialization import deserialize_component

    if isinstance(operator, (dict, str)):
        operator = deserialize_component(operator)
    if isinstance(operator, type):
        operator = operator()
    if isinstance(operator, list):
        return any(_contains_target_binning(member) for member in operator)
    steps = getattr(operator, "steps", None)
    if isinstance(steps, (list, tuple)):
        return any(_contains_target_binning(member[1] if isinstance(member, tuple) else member) for member in steps)
    return has_categorical_target_output(operator)


def _executable_steps(value: Any) -> Any:
    """Visit executable branch/list bodies without descending into operator parameters."""
    if isinstance(value, list):
        for member in value:
            yield from _executable_steps(member)
    elif isinstance(value, dict):
        if any(key in value for key in ("model", "y_processing", "preprocessing", "branch", "merge")):
            yield value
            if "branch" in value:
                yield from _executable_steps(value["branch"])
        elif "class" in value:
            from nirs4all.pipeline.config.component_serialization import deserialize_component

            component = deserialize_component(value)
            if callable(getattr(component, "fit", None)) and callable(getattr(component, "predict", None)):
                yield {"model": component}
        else:
            for member in value.values():
                yield from _executable_steps(member)
    elif callable(getattr(value, "fit", None)) and callable(getattr(value, "predict", None)):
        yield {"model": value}


def _model_task(model: Any) -> str | None:
    """The task of one model, or None when the model does not say it."""
    from nirs4all.operators.models.residual import ResidualModel
    from nirs4all.pipeline.config.component_serialization import deserialize_component
    from nirs4all.pipeline.config.pipeline_config import PipelineConfigs

    if isinstance(model, dict) and PipelineConfigs._has_gen_keys(model.get("params")):  # noqa: SLF001
        model = model["class"]
    if isinstance(model, (str, dict)):
        model = deserialize_component(model)
    if isinstance(model, type):
        try:
            model = model()
        except TypeError:
            return None
    if _predicts_encoded_classes(model):
        return "classification"
    candidates, seen = [model], set()
    while candidates:
        candidate = candidates.pop()
        if candidate is None or id(candidate) in seen:
            continue
        seen.add(id(candidate))
        if isinstance(candidate, ResidualModel) or declares_task(candidate, "regression"):
            return "regression"
        candidates.extend(_held_models(candidate))
    return None


def _declared_tasks(pipeline: list[Any]) -> list[set[str | None]]:
    """The tasks of each model step. ``{"model": {"_or_": [...]}}`` is one step with several models."""
    from .public_normalization import normalize_model_steps

    steps = normalize_model_steps(pipeline)
    models = [step["model"] for step in _executable_steps(steps) if "model" in step]
    if not models and steps and callable(getattr(type(steps[-1]), "predict", None)):  # StackingRegressor() has predict once it is fitted
        models = [steps[-1]]
    return [{_model_task(model) for model in (item["_or_"] if isinstance(item, dict) and "_or_" in item else [item])} for item in models]


def pipeline_task_type(pipeline: list[Any], fallback: str) -> str:
    """Resolve a homogeneous model task without mutating dataset targets.

    Public successive checkpoints are dispatched separately before this point.
    A single native graph has one task and cannot silently mix model tasks.
    A step that chooses between a regressor and a classifier is a classification
    on two classes, see :class:`TwoClassRegressor`.
    """
    two_classes = fallback.lower() == "binary_classification"
    if "classif" in fallback.lower():
        fallback = "classification"
    elif "regression" in fallback.lower():
        fallback = "regression"
    declared = _declared_tasks(pipeline)
    unknown_tasks = any(None in own for own in declared)
    tasks = {task or fallback for own in declared for task in ({"classification"} if two_classes and len(own) > 1 else own)}
    if (unknown_tasks or not tasks) and any(
        _contains_target_binning(step["y_processing"])
        for step in _executable_steps(pipeline) if "y_processing" in step
    ):
        raise DagMlUnsupported("Declare a recognized classifier or regressor task before target binning; dataset task fallback cannot define the model's class domain")
    if len(tasks) > 1:
        raise DagMlUnsupported(
            "One native graph cannot mix classification and regression target domains. "
            + ("With three classes or more, a regressor learns the class numbers as quantities. For PLS-DA, use a classifier: "
               "PLSDA of n4m.roles. "
               if fallback == "classification" and not two_classes else "")
            + "Run these models as separate pipelines; top-level successive checkpoints are dispatched separately."
        )
    return next(iter(tasks), fallback)


def validate_classification_target_domains(pipeline: list[Any], *, refit: bool = True, refit_top_k: int = 1) -> None:
    """Refuse pooled CV when learned bin maps can change class meaning by fold.

    One full-training fit has one domain and remains supported. Fixed explicit
    cut points also define one domain across CV folds. Learned fold maps require
    a native target-domain-aware selection/aggregation contract.
    """

    from n4m import roles

    from nirs4all.pipeline.config.component_serialization import deserialize_component

    from .steps import _split_pipeline

    _, splitter = _split_pipeline(pipeline)
    target_steps = [step["y_processing"] for step in _executable_steps(pipeline) if "y_processing" in step]

    for configured in target_steps:
        transformer = configured
        if isinstance(transformer, (dict, str)):
            transformer = deserialize_component(transformer)
        if isinstance(transformer, type):
            transformer = transformer()
        if not _contains_target_binning(transformer):
            continue
        top_level = any(isinstance(step, dict) and step.get("y_processing") is configured for step in pipeline)
        if len(target_steps) != 1 or not top_level or not has_categorical_target_output(transformer):
            raise DagMlUnsupported(
                "Classification target binning requires one top-level y_processing transform with categorical output; "
                "branch-local, repeated and post-binning continuous target transforms do not declare one class domain."
            )
        fixed_domain = (len(target_steps) == 1 and isinstance(transformer, roles.RangeDiscretizer)
                and top_level)
        if fixed_domain:
            continue
        if splitter is None:
            from .detect import _generation_kind

            if _generation_kind(pipeline) != "none":
                raise DagMlUnsupported("learned target bins without CV require one classifier fit; model comparisons require an explicitly fixed class domain")
            continue
        from sklearn.model_selection import KFold

        from .target_domains import fold_local_domains_available, learned_bin_transform

        split_operator = getattr(splitter, "splitter", splitter)
        if (learned_bin_transform(pipeline) is not None and isinstance(split_operator, KFold)
                and refit and refit_top_k == 1 and fold_local_domains_available()):
            continue
        raise DagMlUnsupported(
            "Classification cross-validation with learned target-bin boundaries requires "
            "partition-scoped target domains: fitting bins independently on each training fold "
            "changes class meaning, so pooled/ensemble scores cannot share one ground truth. "
            "Use explicitly declared fixed RangeDiscretizer cut points, or a single full-training "
            "fit without cross-validation. No target bins have been fitted on validation or test rows."
        )


def _separated_number(columns: np.ndarray) -> str | None:
    """Return a cell of the first text column that holds only numbers written with commas or spaces."""
    from nirs4all.data._targets.converters import read_numbers

    for column in columns.T:
        cells = [str(cell) for cell in column[read_numbers(column)[1]]]
        if cells and not read_numbers(np.array(["".join(cell.replace(",", " ").split()) for cell in cells]))[1].any():
            return cells[0]
    return None


def with_measured_targets(spectro: Any, pipeline: Any = None) -> Any:
    """Give the measured values to a regressor or a target binning, never label codes.

    A dataset reads integer targets and text as class labels and numbers them
    0, 1, 2... The recipe decides: a regression on moisture 28, 29, 31 learns
    these values, and so does a regression on "28.5", "29.1". A text cell that
    is no number is a missing target. Text without any number stays a label, but
    a regression refuses a column of numbers such as "1,234.5" or "1234,5".
    A step that chooses between a regressor and a classifier of two classes keeps the labels.
    Without a ``pipeline``, the caller declares a regression.
    Returns another dataset when the targets change, and ``spectro`` otherwise.
    """
    from nirs4all.core.task_detection import detect_task_type
    from nirs4all.core.task_type import TaskType
    from nirs4all.data._targets.converters import read_numbers
    from nirs4all.data.dataset import SpectroDataset
    from nirs4all.data.multimodal import MultimodalSpectroDataset

    if not isinstance(spectro, SpectroDataset) or not isinstance(pipeline, list | None) or spectro._targets.num_samples == 0:
        return spectro
    if pipeline is not None and spectro.task_type == TaskType.BINARY_CLASSIFICATION and any(
            "regression" in own and len(own) > 1 for own in _declared_tasks(pipeline)):
        chosen = copy.deepcopy(spectro)
        chosen._regressors_choose_class = True
        return chosen
    raw, numeric = (spectro._targets._data[name] for name in ("raw", "numeric"))
    fallback = "classification"
    if raw.dtype.kind in "OUS":
        values, _ = read_numbers(raw)
        if (labels := np.isnan(values).all(axis=0)).any():
            number = _separated_number(raw[:, labels])
            if number and not spectro._targets.task_type_forced and pipeline_task_type(pipeline or [], "regression" if pipeline is None else fallback) == "regression":
                raise ValueError(
                    f"The regression targets are numbers with a comma or a space, such as {number!r}, and would be read as labels. "
                    "Write a decimal point and no thousands separator, as in 1234.5."
                )
            if pipeline is None or any("regression" in own for own in _declared_tasks(pipeline)):
                names = sorted({str(cell) for cell in raw[:, labels][:, 0] if cell is not None and cell == cell})
                warnings.warn(
                    f"The targets are text labels ({', '.join(names[:3])}{', ...' if len(names) > 3 else ''}) and the model is a regressor. It learns the numbers "
                    "of the labels, 0, 1, 2..., as quantities, and the scores are errors on these numbers. For a classification, use a classifier: "
                    "for PLS-DA, PLSDA of n4m.roles.", UserWarning, stacklevel=2,
                )
            if (raw.shape[1] > 1 and spectro.is_classification and not spectro._targets.task_type_forced
                    and (pipeline is None or pipeline_task_type(pipeline, fallback) == "regression")):
                spectro = copy.deepcopy(spectro)
                spectro._targets._task_type = TaskType.REGRESSION  # set_task_type would read the labels as numbers.
            return spectro
        fallback = "classification" if detect_task_type(values).is_classification else "regression"
    elif spectro.is_classification:
        values = raw
    else:
        return spectro
    if np.array_equal(values, numeric, equal_nan=True) and (values.shape[1] == 1 or np.isin(values, (0, 1)).all()):
        return spectro
    binned = any(_contains_target_binning(step["y_processing"]) for step in _executable_steps(pipeline or []) if "y_processing" in step)
    if not binned and (spectro._targets.task_type_forced or pipeline is not None and pipeline_task_type(pipeline, fallback) != "regression"):
        return spectro
    measured = copy.deepcopy(spectro)
    if isinstance(measured, MultimodalSpectroDataset):
        measured._targets.refuse_missing = True  # The cohort's own mask declares its missing targets.
    measured.set_task_type("regression")
    return measured
