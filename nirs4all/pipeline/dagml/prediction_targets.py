"""Project observed targets into a captured classifier's frozen output domain."""

from __future__ import annotations

import warnings
from copy import deepcopy
from typing import TYPE_CHECKING, Any

import numpy as np
from sklearn.preprocessing import FunctionTransformer

from nirs4all.data._targets.converters import NumericConverter

from .target_capture import CapturedTargetTransform, CategoricalTargetTransform, _predicts_encoded_classes
from .target_domains import NO_LEARNED_BIN_PROBABILITIES, validate_captured_bin_domain

if TYPE_CHECKING:
    from nirs4all.api.result import PredictResult

# Replay evidence key carrying checked native PREDICT class probabilities.
CAPTURED_PROBABILITIES_KEY = "_captured_classification_probabilities"


def _bin_count(transformer: CategoricalTargetTransform) -> int:
    from n4m import roles
    from sklearn.preprocessing import KBinsDiscretizer


    operator = transformer.transformer
    while isinstance(getattr(operator, "steps", None), (list, tuple)) and operator.steps:
        operator = operator.steps[-1][1]
    if isinstance(operator, roles.RangeDiscretizer):
        count = len(operator.edges) + 1
    elif isinstance(operator, roles.IntegerKBinsDiscretizer):
        count = int(operator.fit_result_["bin_offsets"][-1])
    else:
        member = operator
        if not isinstance(member, KBinsDiscretizer) or not hasattr(member, "n_bins_"):
            raise ValueError("categorical scoring requires a captured fitted class vocabulary")
        count = int(np.max(member.n_bins_))
    return count


def _metric_task_type(transformer: CategoricalTargetTransform) -> str:
    return "binary_classification" if _bin_count(transformer) <= 2 else "multiclass_classification"


def attach_categorical_scoring_context(result: PredictResult, artifact: dict[str, Any]) -> PredictResult:
    """Attach a private fitted context; public metadata remains plain JSON."""
    from nirs4all.api.result import _DagmlExportedModel, _DagmlNativeStackingModel

    probabilities = result.metadata.pop(CAPTURED_PROBABILITIES_KEY, None)
    transformer = artifact.get("y_transform")
    estimator = artifact["estimator"]
    if transformer is None and isinstance(estimator, _DagmlExportedModel):
        transformer = estimator.y_transform
        estimator = estimator.estimator
    if isinstance(estimator, _DagmlNativeStackingModel):
        transformer = estimator.meta_member.y_transform
        estimator = estimator.meta_member.estimator
    if not isinstance(transformer, CategoricalTargetTransform):
        if isinstance(transformer, CapturedTargetTransform) or _predicts_encoded_classes(estimator):
            # A prediction cohort may omit classes. Only the fitted public
            # decoder (or a classifier with no decoder) owns the full axis.
            owner = transformer if isinstance(transformer, CapturedTargetTransform) else estimator
            labels = getattr(owner, "classes_", None)
            result.__dict__["_prediction_class_axis"] = None if labels is None else [np.asarray(item).tolist() for item in labels]
        if probabilities is not None:
            axis = result.__dict__.get("_prediction_class_axis")
            result.y_proba = _probability_columns(probabilities, axis, transformer)
            assert axis is not None
            result.class_names = _class_names(axis)
        return result
    learned_in_folds = validate_captured_bin_domain(transformer) is not None
    if learned_in_folds and callable(getattr(estimator, "predict_proba", None)):
        warnings.warn(NO_LEARNED_BIN_PROBABILITIES, stacklevel=2)
    bins = list(range(_bin_count(transformer)))
    result.__dict__["_prediction_class_axis"] = bins
    if probabilities is not None:
        # A bin without any training sample keeps its column, with zero mass.
        result.class_names = bins
        result.y_proba = np.zeros((len(probabilities["values"]), len(bins)))
        result.y_proba[:, np.asarray(probabilities["class_labels"], dtype=int)] = probabilities["values"]
    result.__dict__["_categorical_scoring_transform"] = deepcopy(transformer)
    result.metadata["scoring_target_projection"] = {
        "schema_version": 1, "task_type": _metric_task_type(transformer), "target_space": "categorical_class_ids",
        "fitted_on_prediction_cohort": False,
    }
    return result


def _probability_columns(probabilities: dict[str, Any], axis: list[Any] | None, transformer: Any) -> np.ndarray:
    """Order predict_proba columns, given in fitted estimator.classes_ order, by the captured class axis."""
    if axis is None:
        raise ValueError("captured class probabilities require the fitted classifier class axis")
    classes = np.asarray(probabilities["class_labels"], dtype=float)
    decoded = isinstance(transformer, CapturedTargetTransform)
    labels = transformer.decode(classes.reshape(-1, 1)) if decoded else classes
    # A class of the user may keep the numbers of ``classes_`` as text.
    position = {label if decoded else float(label): index for index, label in enumerate(axis)}
    try:
        class_ids = [position[label] for label in np.asarray(labels).reshape(-1).tolist()]
    except KeyError as exc:
        raise ValueError("captured probability classes lie outside the fitted class axis") from exc
    if sorted(class_ids) != list(range(len(axis))):
        raise ValueError("captured probability classes must cover the complete fixed class axis once")
    values: np.ndarray = np.empty_like(probabilities["values"])
    values[:, class_ids] = probabilities["values"]
    return values


def _class_names(axis: list[Any]) -> list[Any]:
    return [int(item) if type(item) is float and item.is_integer() and abs(item) < 2**53 else item for item in axis]


def prediction_probabilities(result: PredictResult) -> dict[str, Any] | None:
    """Return the class probabilities of a prediction for its workspace record."""
    if result.y_proba is None:
        return None
    return {"class_ids": list(range(result.y_proba.shape[1])), "values": result.y_proba.tolist()}


def prediction_vocabulary(result: PredictResult) -> dict[str, Any] | None:
    """Expose the fitted class vocabulary for explicit standalone publication."""
    if "_prediction_class_axis" not in result.__dict__:
        return None
    labels = result.__dict__["_prediction_class_axis"]
    if not isinstance(labels, list) or not labels:
        raise ValueError("Classification publication requires the complete captured class axis")
    return {"schema_version": 1, "class_labels": list(range(len(labels))), "label_names": _class_names(labels)}


def categorical_scoring_targets(result: PredictResult, raw_targets: Any, validity_mask: Any = None) -> dict[str, Any] | None:
    """Apply only the captured input converter and fitted target transform.

    Targets keep the precision that training gives them, so a value on a bin
    edge falls in the same bin. Missing or unrepresentable values remain
    masked; none are turned into a class label.
    This function never fits an encoder or a target transform.
    """
    transformer = getattr(result, "_categorical_scoring_transform", None)
    if transformer is None:
        saved = result.metadata.get("result_metadata") or {}
        projection = result.metadata.get("scoring_target_projection") or saved.get("scoring_target_projection") or {}
        if projection.get("target_space") == "categorical_class_ids":
            raise ValueError("scoring requires the original captured predictor; serialized prediction metadata cannot reconstruct its fitted target map")
        return None
    if not isinstance(transformer, CategoricalTargetTransform):
        raise ValueError("prediction result lost its categorical scoring context")
    captured = validate_captured_bin_domain(transformer)
    raw = np.asarray(raw_targets)
    if raw.ndim not in (1, 2) or raw.ndim == 2 and raw.shape[1] != 1:
        raise ValueError("categorical scoring requires one target column")
    if len(raw) != len(result.y_pred):
        raise ValueError("scoring targets must align with every prediction row")
    mask = np.ones(raw.shape, dtype=bool) if validity_mask is None else np.asarray(validity_mask, dtype=bool).copy()
    if mask.shape != raw.shape:
        raise ValueError("target validity mask must have the original target shape")
    if np.issubdtype(raw.dtype, np.number):
        mask &= np.isfinite(raw)
    else:
        mask &= np.asarray([value is not None and not (isinstance(value, (float, np.floating)) and not np.isfinite(value))
                            for value in raw.reshape(-1)], dtype=bool).reshape(raw.shape)
    output = np.full(raw.shape, np.nan, dtype=float)
    indices = np.flatnonzero(mask.reshape(-1))
    if indices.size:
        converter = getattr(transformer, "input_transformer_", None)
        if converter is None:
            converter = FunctionTransformer(validate=False)
        with np.errstate(over="ignore", invalid="ignore"):
            numeric, _ = NumericConverter.convert(
                raw.reshape(-1)[indices].reshape(-1, 1), existing_transformer=converter,
                numeric_dtype=np.float32 if np.can_cast(raw.dtype, np.float32) else np.float64,
            )
        numeric = np.asarray(numeric, dtype=float).reshape(-1, 1)
        representable = np.isfinite(numeric[:, 0])
        source_classes = getattr(converter, "classes_", None)
        columns = getattr(converter, "column_transformers", None)
        if source_classes is None and isinstance(columns, dict) and len(columns) == 1:
            source_classes = getattr(next(iter(columns.values())), "classes_", None)
        if source_classes is not None:
            # FlexibleLabelEncoder can assign temporary indices to unseen
            # labels. They are outside this frozen input axis, never new bins.
            representable &= (numeric[:, 0] >= 0) & (numeric[:, 0] < len(source_classes))
        mask.reshape(-1)[indices[~representable]] = False
        if representable.any():
            projected = np.asarray(transformer.transform(numeric[representable]), dtype=float).reshape(-1)
            if projected.shape != (int(representable.sum()),) or not np.isfinite(projected).all():
                raise ValueError("captured categorical transform returned invalid score targets")
            output.reshape(-1)[indices[representable]] = projected
    return {
        "schema_version": 1, "values": output, "validity_mask": mask,
        "task_type": _metric_task_type(transformer), "target_space": "categorical_class_ids",
        "target_domain": deepcopy(captured[1]) if captured is not None else None,
        "fitted_on_prediction_cohort": False,
    }
