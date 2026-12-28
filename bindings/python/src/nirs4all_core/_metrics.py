"""Owner diagnostics over aligned arrays. Imports are lazy for inspection-only installs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal


def _matrix(values: Any, name: str, *, labels: bool = False) -> Any:
    import numpy as np

    # A heterogeneous Python sequence has no common, lossless NumPy dtype.
    # Preserve its original identities until the label domain is checked.
    objects = labels and isinstance(values, (tuple, list))
    data = np.asanyarray(values, dtype=object if objects else None)
    if data.ndim == 1:
        data = data[:, None]
    if data.ndim != 2 or not all(data.shape):
        raise ValueError(f"{name} must be a non-empty vector or matrix")
    return data


def _real(data: Any) -> Any:
    import numpy as np

    if data.dtype.kind not in "biuf":
        raise ValueError("Expected real numeric values")
    return data.astype(np.float64, copy=False)


def _array(values: Any) -> Any:
    import numpy as np

    if isinstance(values, bool):
        return int(values)
    if isinstance(values, np.floating):
        values = float(values)
    if isinstance(values, float) and not np.isfinite(values):
        return None
    if isinstance(values, (bytes, np.bytes_)):
        raise ValueError("Class labels must be integers or strings")
    if isinstance(values, np.generic):
        return _array(values.item())
    if isinstance(values, np.ndarray):
        if np.ma.isMaskedArray(values) and np.ma.is_masked(values):
            raise ValueError("Arrays must be aligned on observed rows before scoring")
        return _array(values.tolist())
    if isinstance(values, (list, tuple)):
        return [_array(v) for v in values]
    if hasattr(values, "to_numpy"):
        return _array(values.to_numpy())
    return values


def _scores(**request: Any) -> dict[str, Any]:
    from ._native_pipeline import _invoke, _library
    from ._run_result import _numbers

    result = _invoke(None, "diagnostics", request, methods_library=_library(None))
    return _numbers(result)


def regression_diagnostics(y_true: Any, y_pred: Any, *, metric: str | None = None) -> dict[str, float]:
    """Evaluate scalar targets with Methods and reduce uniformly with DAG-ML.

    Both operands must use the same observed samples in row order. A vector
    and a one-column matrix describe the same single target. Each column has
    its own scale, residual dispersion and ranks. No missing row is imputed.
    Request one canonical scalar by name, or the complete report.
    """
    return _scores(task="regression", truth=_array(_real(_matrix(y_true, "y_true"))),
                   predicted=_array(_real(_matrix(y_pred, "y_pred"))), metric=metric)


def classification_diagnostics(
    y_true: Any,
    y_pred: Any,
    *,
    prediction_kind: Literal["labels", "probabilities", "binary_scores"] = "labels",
    class_labels: Any = None,
    multiclass: bool = False,
    decisions_only: bool = False,
) -> dict[str, float]:
    """Evaluate aligned labels, class probabilities or a binary decision score.

    Equal-shape hard-label matrices hold one target per column. Each score is
    the mean of the target scores, as for a run and for regression. Scoring all
    cells together would reward the difference of prevalence between targets.
    Score columns require one observed target.
    Supply the class order in ``class_labels`` when it differs from sorted observed labels or a class is unobserved.
    A single score column addresses the second of two classes. Raw scores
    supply AUC only. Probability decisions use DAG-ML's first maximum rule.
    Use ``decisions_only`` for a report without rank or log-loss calculations.
    Use ``multiclass`` to keep macro specificity on two-class test folds.
    """
    truth = _matrix(y_true, "y_true", labels=True)
    predicted = _matrix(y_pred, "y_pred", labels=prediction_kind == "labels")
    if class_labels is not None:
        class_labels = _matrix(class_labels, "class_labels", labels=True).squeeze(axis=1)
    return _scores(task="classification", truth=_array(truth), predicted=_array(predicted),
                   prediction_kind=prediction_kind, class_labels=_array(class_labels),
                   multiclass=multiclass, decisions_only=decisions_only)


def validation_diagnostics(
    folds: Sequence[Mapping[str, Any]], *, task: str, metric: str
) -> tuple[float | None, float | None]:
    """Report a pooled diagnostic and a separate mean of complete fold scores.

    Each fold supplies paired ``truth`` and ``predicted`` matrices, and may
    supply ``score``, ``sample_ids``, ``probabilities`` and ``class_labels``.
    The input is a single producer's validation data. Each fold appearance
    contributes once to this report. Repeated validation for model selection
    uses DAG-ML's scored population instead. A missing operand on any fold
    makes the pooled diagnostic unavailable.

    Folds may list different classes in ``class_labels``, for example when a
    training fold misses a rare class. Columns are then matched by label. A
    class that a fold model never saw has probability zero in that fold. In a
    report on labels, a class seen only in validation counts as errors.

    For ``task="regression"`` the pooled value is always the RMSE of all
    target cells, whatever ``metric`` names the fold scores.
    """
    rows = [{key: _array(value) for key, value in fold.items()} for fold in folds]
    scores = _scores(task=task, metric=metric, folds=rows)
    return scores["pooled"], scores["mean"]


def diagnostics(request: Mapping[str, Any]) -> dict[str, Any]:
    """Score observations and predictions or the supplied folds."""
    return _scores(**{name: _array(value) for name, value in request.items()})
