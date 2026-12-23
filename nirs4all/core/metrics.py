"""SDK names and presentation for Core's aligned diagnostic reports."""

import json
from collections.abc import Mapping, Sequence
from functools import cached_property
from typing import Any

import dag_ml
import numpy as np

from nirs4all.core.logging import get_logger

logger = get_logger(__name__)

# Both packages are required dependencies. The names stay for code that imports them.
SKLEARN_AVAILABLE = True
SCIPY_AVAILABLE = True

# Metric abbreviation mapping: full name -> abbreviated name
METRIC_ABBREVIATIONS = {
    # Regression metrics
    'mean_squared_error': 'MSE',
    'mse': 'MSE',
    'root_mean_squared_error': 'RMSE',
    'rmse': 'RMSE',
    'mean_absolute_error': 'MAE',
    'mae': 'MAE',
    'mean_absolute_percentage_error': 'MAPE',
    'mape': 'MAPE',
    'r2_score': 'R²',
    'r2': 'R²',
    'explained_variance': 'ExpVar',
    'explained_variance_score': 'ExpVar',
    'max_error': 'MaxErr',
    'median_absolute_error': 'MedAE',
    'median_ae': 'MedAE',
    'bias': 'Bias',
    'sep': 'SEP',
    'rpd': 'RPD',
    'consistency': 'Cons',
    'nrmse': 'NRMSE',
    'nmse': 'NMSE',
    'nmae': 'NMAE',
    'pearson_r': 'Pearson',
    'spearman_r': 'Spearman',
    # Classification metrics
    'accuracy': 'Acc',
    'balanced_accuracy': 'BalAcc',
    'precision': 'Prec',
    'balanced_precision': 'BalPrec',
    'recall': 'Rec',
    'balanced_recall': 'BalRec',
    'f1': 'F1',
    'f1_score': 'F1',
    'f1_micro': 'F1µ',
    'f1_macro': 'F1M',
    'precision_micro': 'Precµ',
    'precision_macro': 'PrecM',
    'recall_micro': 'Recµ',
    'recall_macro': 'RecM',
    'specificity': 'Spec',
    'roc_auc': 'AUC',
    'auc': 'AUC',
    'log_loss': 'LogLoss',
    'matthews_corrcoef': 'MCC',
    'mcc': 'MCC',
    'cohen_kappa': 'Kappa',
    'jaccard': 'Jaccard',
    'jaccard_score': 'Jaccard',
    'hamming_loss': 'Hamming',
}

# DAG-ML names and objectives also cover persisted report-only metrics.
_METRICS = json.loads(dag_ml.score_metrics_json())
_METRIC_NAMES = {
    name: entry["canonical_name"] for entry in _METRICS
    for name in (entry["canonical_name"], *entry["aliases"])
}
_OPERANDS = {entry["canonical_name"]: entry["diagnostic_operand"] for entry in _METRICS}
_OBJECTIVES = {entry["canonical_name"]: entry["objective"] for entry in _METRICS}
HIGHER_IS_BETTER_METRICS = frozenset(name for name, canonical in _METRIC_NAMES.items() if _OBJECTIVES[canonical] == "maximize")


def ranking_ascending(metric: str) -> bool:
    """Resolve the DAG-ML objective for a ranking or require explicit ordering."""
    canonical = _METRIC_NAMES.get(metric.lower())
    if canonical is None or _OBJECTIVES[canonical] is None:
        raise ValueError(f"No ranking objective for {metric!r}. Specify ascending=True or ascending=False.")
    return bool(_OBJECTIVES[canonical] == "minimize")


def is_higher_better(metric: str) -> bool:
    """Check whether higher values indicate better performance.

    This presentation helper follows DAG-ML's objective catalogue. An
    unknown direction or a diagnostic without a ranking yields False.

    Args:
        metric: Metric name (e.g. ``"rmse"``, ``"balanced_accuracy"``).

    Returns:
        ``True`` if higher values are better, ``False`` if lower values are
        better.  Unknown metrics default to ``False`` (lower is better).
    """
    return metric.lower() in HIGHER_IS_BETTER_METRICS


def infer_ascending(metric: str) -> bool:
    """Infer sort direction from a metric name.

    Args:
        metric: Metric name.

    Returns:
        ``True`` if the metric should be sorted ascending (lower is better),
        ``False`` for descending (higher is better).
    """
    return not is_higher_better(metric)


def abbreviate_metric(metric: str) -> str:
    """Convert metric name to abbreviated form.

    Args:
        metric: Full metric name (e.g., 'balanced_accuracy').

    Returns:
        Abbreviated metric name (e.g., 'BalAcc').
    """
    return METRIC_ABBREVIATIONS.get(metric.lower(), metric)

def eval(y_true: np.ndarray, y_pred: np.ndarray, metric: str | list[str], *, class_labels: Sequence[object] | None = None) -> float | dict[str, float]:
    """
    Calculate a specific metric for given predictions.

    Args:
        y_true: True target values
        y_pred: Predicted values
        metric: Metric name (e.g., 'mse', 'accuracy', 'f1', 'r2'), or list of metric names.
        class_labels: Class or probability-column order. The second class is positive.

    Returns:
        float: Calculated metric value (single metric), or dict of metric values (list of metrics)

    Raises:
        ValueError: If metric is not supported or calculation fails
    """
    evaluation = _Evaluation(y_true, y_pred, metric if isinstance(metric, list) else [metric], class_labels)
    if isinstance(metric, list):
        return {name: evaluation.value(name) for name in metric}
    return evaluation.value(metric)


def _has_constant_target(truth: np.ndarray) -> bool:
    """Tell whether a target has no variance, as with one row: its R2 is undefined.

    Compare the values: the rounded mean of a constant can differ from it.
    """
    return bool(truth.size and np.any(np.all(truth == truth[:1], axis=0)))


class _Evaluation:
    """Collect requested names without repeating a procedure for each alias."""

    def __init__(
        self, y_true: np.ndarray, y_pred: np.ndarray, names: Sequence[str],
        class_labels: Sequence[object] | None, *, multiclass: bool = False
    ) -> None:
        self._operands = (y_true, y_pred)
        self.class_labels = class_labels
        self.multiclass = multiclass
        requested = {_METRIC_NAMES.get(name.lower()) for name in names}
        self.decisions_only = all(_OPERANDS.get(name) != "probabilities" for name in requested if name is not None)
        self.scalar = next(iter(requested)) if len(requested) == 1 else None
        self.truth = np.asanyarray(y_true)
        self.predicted = np.asanyarray(y_pred)

    @cached_property
    def regression(self) -> dict[str, float]:
        from nirs4all_core import regression_diagnostics

        return regression_diagnostics(self.truth, self.predicted, metric=self.scalar)

    @cached_property
    def probabilities(self) -> bool:
        # The public SDK also accepts a vector of positive probabilities.
        # Integer labels and floating point labels consisting of zeros and
        # ones retain their original identities.
        pred = self.predicted
        if self.truth.ndim == 2 and self.truth.shape[1] > 1:
            # Matching target matrices carry independent decisions. A class
            # probability axis only applies to a single observed target.
            return False
        if pred.ndim == 2 and pred.shape[1] > 1:
            return True
        if pred.dtype.kind != "f" or not pred.size or not np.all((pred >= 0) & (pred <= 1)):
            return False
        return bool(np.any((pred != 0) & (pred != 1)) or
                    (self.class_labels is not None and len(self.class_labels) == 2))

    @cached_property
    def classification(self) -> dict[str, float]:
        from nirs4all_core import classification_diagnostics

        return classification_diagnostics(
            *self._operands, prediction_kind="probabilities" if self.probabilities else "labels",
            class_labels=self.class_labels, multiclass=self.multiclass, decisions_only=self.decisions_only,
        )

    def value(self, name: str) -> float:
        from nirs4all_core import classification_diagnostics

        key = name.lower()
        canonical = _METRIC_NAMES.get(key)
        if canonical is None or _OPERANDS[canonical] is None:
            raise ValueError(f"Unsupported metric: {key}")
        if not self.truth.size or not self.predicted.size:
            return float("nan")
        if canonical == "r2" and _has_constant_target(self.truth):
            return float("nan")
        try:
            if _OPERANDS[canonical] == "target_cells":
                if canonical == "pearson_r" and len(self.truth) < 2:
                    raise ValueError("Pearson correlation requires at least two observations")
                return self.regression[canonical]
            if canonical in ("roc_auc", "log_loss") and not self.probabilities:
                scores = classification_diagnostics(
                    *self._operands, prediction_kind="binary_scores" if canonical == "roc_auc" else "probabilities",
                    class_labels=self.class_labels,
                )
                return scores[canonical]
            if canonical in self.classification:
                return self.classification[canonical]
            raise ValueError(f"Unsupported metric: {key}")
        except (ValueError, TypeError, RuntimeError, dag_ml.DagMlError) as exc:
            raise ValueError(f"Error calculating {key}: {exc}") from exc


def eval_multi(y_true: np.ndarray, y_pred: np.ndarray, task_type: str, *, class_labels: Sequence[object] | None = None) -> dict[str, float]:
    """Return the task's public report, omitting inapplicable diagnostics."""
    task = task_type.lower()
    names = get_available_metrics(task)
    evaluation = _Evaluation(y_true, y_pred, names, class_labels, multiclass=task == "multiclass_classification")
    truth, predicted = evaluation.truth, evaluation.predicted
    if not truth.ndim or not predicted.ndim:
        raise ValueError("Expected arrays of observations")
    if len(truth) != len(predicted):
        raise ValueError(f"Length mismatch: y_true({len(truth)}) vs y_pred({len(predicted)})")
    if (task == "binary_classification" and class_labels is None and evaluation.probabilities
            and truth.dtype.kind in "biuf" and (np.all(truth == 0) or np.all(truth == 1))):
        # Rows of a single class do not name the other class of a binary task.
        evaluation.class_labels = (0, 1)
    if task == "regression":
        if len(truth) == 1:
            names = [name for name in names if name not in ("pearson_r", "spearman_r")]
    elif not evaluation.probabilities:
        names.remove("roc_auc")
    return {name: evaluation.value(name) for name in names}


def get_stats(y: np.ndarray) -> dict[str, float]:
    """
    Calculate descriptive statistics for target values.

    Args:
        y: Target values

    Returns:
        Dict[str, float]: Dictionary of statistical measures

    Example:
        stats = get_stats(y_true)
        # Returns: {'nsample': 100, 'mean': 2.5, 'median': 2.4, 'min': 0.1, 'max': 5.0, 'sd': 1.2, 'cv': 0.48}
    """
    y = np.asarray(y).flatten()
    y_clean = y[~np.isnan(y)]  # Remove NaN values

    if len(y_clean) == 0:
        return {
            'nsample': 0,
            'mean': 0.0,
            'median': 0.0,
            'min': 0.0,
            'max': 0.0,
            'sd': 0.0,
            'cv': 0.0
        }

    result_stats = {
        'nsample': len(y_clean),
        'mean': float(np.mean(y_clean)),
        'median': float(np.median(y_clean)),
        'min': float(np.min(y_clean)),
        'max': float(np.max(y_clean)),
        'sd': float(np.std(y_clean)),
    }

    # Calculate coefficient of variation
    if result_stats['mean'] != 0:
        result_stats['cv'] = result_stats['sd'] / result_stats['mean']
    else:
        result_stats['cv'] = 0.0

    return result_stats

def eval_list(y_true: np.ndarray, y_pred: np.ndarray, metrics: list[str], *, class_labels: Sequence[object] | None = None) -> list[float | None]:
    """
    Calculate multiple metrics and return their scores as a list.

    Args:
        y_true: True target values
        y_pred: Predicted values
        metrics: List of metric names to calculate.
        class_labels: Class or probability-column order, including any absent classes.

    Returns:
        list: List of calculated metric values in the same order as input metrics

    Example:
        scores = eval_list(y_true, y_pred, ['mse', 'r2', 'mae'])
        # Returns: [0.022, 0.989, 0.14]
    """
    if not isinstance(metrics, (list, tuple)):
        raise ValueError("metrics must be a list or tuple of metric names")

    evaluation = _Evaluation(y_true, y_pred, metrics, class_labels)
    scores: list[float | None] = []
    for metric in metrics:
        try:
            scores.append(evaluation.value(metric))
        except ValueError as e:
            logger.warning(f"Failed to calculate {metric}: {str(e)}")
            scores.append(None)

    return scores

def prediction_classes(row: Mapping[str, Any]) -> Sequence[object] | None:
    """Read the classifier's column order from a prediction or its projected metadata."""
    metadata = row.get("result_metadata") or {}
    orders = [order for order in (row.get("class_labels"), metadata.get("class_labels")) if order is not None]
    if any(not np.array_equal(orders[0], order) for order in orders[1:]):
        raise ValueError("Conflicting class orders for one prediction")
    return orders[0] if orders else None


def prediction_scores(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metrics: Sequence[str],
    *,
    probabilities: np.ndarray | None = None,
    class_labels: Sequence[object] | None = None,
    multiclass: bool = False,
    task_type: str | None = None,
) -> dict[str, float | None]:
    """Score paired SDK prediction arrays using the declared operand of each metric.

    The controller may return decisions that differ from a probability argmax.
    Keep those decisions for label metrics. Missing probability evidence makes
    probability scores unavailable even for numeric binary labels. A class
    observed only in test truth contributes errors to label metrics. Such a
    cohort has no complete probability axis for a probability-based metric.
    The results of a regression (``task_type="regression"``) have no class
    metrics: these stay ``None``.
    """
    from nirs4all_core import classification_diagnostics

    results: dict[str, float | None] = dict.fromkeys(metrics)
    groups: dict[str, dict[str, str]] = {}
    for name in metrics:
        canonical = _METRIC_NAMES.get(name.lower())
        # DAG-ML withholds the R² of a truth without variance, such as one row
        # or the repetitions of one specimen. Keep the missing score explicit
        # in prediction reports without swallowing numeric failures.
        if canonical == "r2" and _has_constant_target(np.asanyarray(y_true)):
            continue
        if canonical is not None and (operand := _OPERANDS[canonical]) is not None:
            if task_type == "regression" and operand != "target_cells":
                continue
            groups.setdefault(operand, {})[name] = canonical
    evaluation_labels = class_labels
    has_unseen_truth = False
    if class_labels is not None and groups.keys() - {"target_cells"}:
        # Map public labels to Core operands. The order and width of fitted
        # probability columns stay fixed when the evaluation truth is wider.
        fitted = np.asarray(class_labels)
        unseen = np.setdiff1d(y_true, fitted)
        if unseen.size:
            has_unseen_truth = True
            if not np.isin(y_pred, fitted).all():
                raise ValueError("Predicted labels must belong to the fitted class axis")
            evaluation_labels = [*class_labels, *unseen.tolist()]
    for operand, names in groups.items():
        if operand == "target_cells":
            results.update(zip(names, eval_list(y_true, y_pred, list(names)), strict=True))
            continue
        if operand == "probabilities" and has_unseen_truth:
            continue
        data = probabilities if operand == "probabilities" else y_pred
        if data is None or not np.size(data):
            continue
        values = classification_diagnostics(
            y_true, data, class_labels=evaluation_labels, multiclass=multiclass,
            prediction_kind="probabilities" if operand == "probabilities" else "labels",
        )
        results.update({name: values[canonical] for name, canonical in names.items()})
    return results


def get_available_metrics(task_type: str) -> list:
    """
    Get list of available metrics for a given task type.

    Args:
        task_type: Type of task ('regression', 'binary_classification', 'multiclass_classification')

    Returns:
        List of available metric names
    """
    if task_type.lower() == 'regression':
        return ['mse', 'rmse', 'mae', 'r2', 'mape', 'explained_variance',
                'max_error', 'median_ae', 'bias', 'sep', 'rpd', 'pearson_r', 'spearman_r']

    elif task_type.lower() == 'binary_classification':
        return ['accuracy', 'balanced_accuracy', 'precision', 'balanced_precision',
                'recall', 'balanced_recall', 'f1', 'specificity', 'roc_auc',
                'matthews_corrcoef', 'cohen_kappa', 'jaccard']

    elif task_type.lower() == 'multiclass_classification':
        return ['accuracy', 'balanced_accuracy', 'precision', 'balanced_precision',
                'recall', 'balanced_recall', 'f1', 'specificity',
                'precision_micro', 'recall_micro', 'f1_micro',
                'precision_macro', 'recall_macro', 'f1_macro',
                'roc_auc', 'matthews_corrcoef',
                'cohen_kappa', 'jaccard', 'hamming_loss']

    else:
        raise ValueError(f"Unsupported task_type: {task_type}")

def get_default_metrics(task_type: str) -> list:
    """
    Get list of default/essential metrics for a given task type.
    This is a subset of available metrics, focusing on the most commonly used ones.

    Args:
        task_type: Type of task ('regression', 'binary_classification', 'multiclass_classification')

    Returns:
        List of default metric names
    """
    if task_type.lower() == 'regression':
        return ['r2', 'rmse', 'mse', 'sep', 'mae', 'rpd', 'bias', 'consistency', 'nrmse', 'nmse', 'nmae', 'pearson_r', 'spearman_r']

    elif task_type.lower() == 'binary_classification':
        return ['accuracy', 'balanced_accuracy', 'precision', 'balanced_precision', 'recall', 'balanced_recall', 'f1', 'specificity', 'roc_auc', 'jaccard']

    elif task_type.lower() == 'multiclass_classification':
        return ['accuracy', 'balanced_accuracy', 'precision', 'balanced_precision', 'recall', 'balanced_recall', 'f1', 'specificity']

    else:
        raise ValueError(f"Unsupported task_type: {task_type}")
