"""Owner diagnostics over aligned arrays. Imports are lazy for inspection-only installs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal


def _matrix(values: Any, name: str, *, labels: bool = False) -> Any:
    import numpy as np

    if np.ma.isMaskedArray(values) and np.ma.is_masked(values):
        raise ValueError(f"{name} must be aligned on observed rows before scoring")
    # A heterogeneous Python sequence has no common, lossless NumPy dtype.
    # Preserve its original identities until the label domain is checked.
    objects = labels and isinstance(values, (tuple, list))
    data = np.asarray(values, dtype=object if objects else None)
    if data.ndim == 1:
        data = data[:, None]
    if data.ndim != 2 or not all(data.shape):
        raise ValueError(f"{name} must be a non-empty vector or matrix")
    return data


def _real(data: Any) -> Any:
    import numpy as np

    if data.dtype.kind not in "biuf":
        raise ValueError("Expected real numeric values")
    return np.asarray(data, dtype=np.float64)


def _check_rows(truth: Any, predicted: Any) -> None:
    if len(truth) != len(predicted):
        raise ValueError(f"Length mismatch: y_true({len(truth)}) vs y_pred({len(predicted)})")


def regression_diagnostics(y_true: Any, y_pred: Any, *, metric: str | None = None) -> dict[str, float]:
    """Evaluate scalar targets with Methods and reduce uniformly with DAG-ML.

    Both operands must use the same observed samples in row order. A vector
    and a one-column matrix describe the same single target. Each column has
    its own scale, residual dispersion and ranks. No missing row is imputed.
    Request one canonical scalar by name to avoid unrelated order statistics
    when the Methods binding exports its matching scalar primitive.
    """
    import dag_ml
    from n4m import roles

    truth = _real(_matrix(y_true, "y_true"))
    estimates = _real(_matrix(y_pred, "y_pred"))
    if truth.shape[1] != estimates.shape[1]:
        raise ValueError(f"Target shape mismatch: y_true{truth.shape} vs y_pred{estimates.shape}")
    _check_rows(truth, estimates)
    if metric in ("rmse", "mae", "bias", "r2"):
        from n4m.metrics import scoring

        score = getattr(scoring, metric)
        reports = [
            {metric: score(truth[:, target], estimates[:, target])} for target in range(truth.shape[1])
        ]
        return dag_ml.aggregate_regression_diagnostics(reports, len(truth), metric)
    procedure = roles.RegressionMetrics(conventions="descriptive")
    reports = [
        procedure.run(estimates[:, target : target + 1], truth[:, target])
        for target in range(truth.shape[1])
    ]
    return dag_ml.aggregate_regression_diagnostics(reports, len(truth), metric)


def _labels(data: Any) -> Any:
    import numpy as np

    if data.shape[1] != 1:
        raise ValueError("Expected one class label per row")
    labels = data[:, 0]
    if labels.dtype.kind == "O":
        # Object vectors often come from a DataFrame or controller. Never
        # stringify missing entries or mix numeric and textual identities.
        if all(isinstance(item, str) for item in labels):
            return labels
        if not all(isinstance(item, (int, float, np.integer, np.floating, np.bool_)) for item in labels):
            raise ValueError("Class labels must be integers or strings")
        if any(isinstance(item, (float, np.floating)) and
               (not np.isfinite(item) or int(item) != item) for item in labels):
            raise ValueError("Class labels must be finite integers or strings")
        return np.fromiter((int(item) for item in labels), dtype=object, count=len(labels))
    if labels.dtype.kind in "Ubiu":
        return labels
    if labels.dtype.kind == "f" and np.isfinite(labels).all() and (np.trunc(labels) == labels).all():
        return labels
    raise ValueError("Class labels must be finite integers or strings")


def _encode(truth: Any, guesses: Any) -> tuple[Any, Any]:
    import numpy as np

    if isinstance(truth[0], str) != isinstance(guesses[0], str):
        raise ValueError("Observed and predicted class labels have different types")
    # Keep integer identities exact when NumPy would promote both inputs to
    # floating point, for example when combining int64 and uint64.
    if truth.dtype != guesses.dtype and np.result_type(truth, guesses).kind == "f":
        truth, guesses = truth.astype(object), guesses.astype(object)
    _, codes = np.unique(np.concatenate((truth, guesses)), return_inverse=True)
    return codes[: len(truth)], codes[len(truth) :]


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
    import dag_ml
    import numpy as np
    from n4m import roles

    targets = _matrix(y_true, "y_true", labels=True)
    predictions = _matrix(y_pred, "y_pred", labels=prediction_kind == "labels")
    _check_rows(targets, predictions)
    if prediction_kind == "labels" and targets.shape == predictions.shape and targets.shape[1] > 1:
        reports = [
            classification_diagnostics(
                targets[:, [i]], predictions[:, [i]], class_labels=class_labels, multiclass=multiclass
            )
            for i in range(targets.shape[1])
        ]
        return {name: float(np.mean([report[name] for report in reports])) for name in reports[0]}
    truth = _labels(targets)
    if class_labels is not None:
        labels = _labels(_matrix(class_labels, "class_labels", labels=True))
        positions = {label: i for i, label in enumerate(labels)}
        if len(positions) != len(labels):
            raise ValueError("class_labels must be unique")
        multiclass = multiclass or len(labels) > 2

        def encode(values):
            try:
                return np.fromiter((positions[label] for label in values), dtype=np.int64, count=len(values))
            except KeyError as exc:
                raise ValueError("Unrecognised class label") from exc

        truth = encode(truth)
    scores = {}
    if prediction_kind == "labels":
        try:
            guesses = _labels(predictions)
        except ValueError as exc:
            if predictions.shape[1] == 1 and predictions.dtype.kind == "f" and np.isfinite(predictions).all():
                domain = "multiclass" if np.unique(truth).size > 2 else "binary"
                raise ValueError(f"Classification metrics can't handle a mix of {domain} and continuous targets. {exc}") from exc
            raise
        if class_labels is None:
            truth, guesses = _encode(truth, guesses)
        else:
            guesses = encode(guesses)
    elif prediction_kind in ("probabilities", "binary_scores"):
        columns = max(2, predictions.shape[1])
        if class_labels is None:
            labels, truth = np.unique(truth, return_inverse=True)
        if len(labels) != columns:
            raise ValueError("Score columns must match the complete class_labels vocabulary")
        values = np.ascontiguousarray(_real(predictions))
        if not decisions_only:
            scores = roles.ClassificationMetrics(prediction_kind=prediction_kind).run(values, truth)
        if prediction_kind == "binary_scores":
            if decisions_only:
                raise ValueError("Raw scores have no class decisions")
            return scores
        multiclass = multiclass or columns > 2
        guesses = np.asarray(dag_ml.probability_classes(values))
    else:
        raise ValueError(f"Unsupported prediction kind: {prediction_kind}")
    report = roles.ClassificationMetrics().run(guesses[:, None], truth)
    return {**dag_ml.project_classification_diagnostics(report, multiclass=multiclass), **scores}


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
    import dag_ml
    import numpy as np

    if not folds:
        return None, None
    output, source, mean = dag_ml.validation_diagnostic_plan(task, metric, [fold.get("score") for fold in folds])
    key = "probabilities" if source == "probabilities" else "predicted"
    actual, estimates = [], []
    declared = [fold.get("class_labels") for fold in folds]
    fold_labels = None
    if all(names is not None for names in declared):
        fold_labels = [_labels(_matrix(names, "class_labels", labels=True)) for names in declared]
    # A training fold may miss a class. Pool on the union of the lists.
    labels = None if fold_labels is None else list(dict.fromkeys(label for names in fold_labels for label in names))
    realign = labels is not None and any(list(names) != labels for names in fold_labels)
    for index, fold in enumerate(folds):
        truth, values = fold.get("truth"), fold.get(key)
        if truth is None or values is None or not np.size(truth) or not np.size(values):
            return None, mean
        truth = _matrix(truth, "truth", labels=source != "target_cells")
        values = _matrix(values, key, labels=source == "labels")
        _check_rows(truth, values)
        ids = fold.get("sample_ids")
        if ids is not None and len(ids) and (len(ids) != len(truth) or len(set(ids)) != len(ids)):
            raise ValueError("Validation identities must match the rows and be unique within each fold")
        if source == "probabilities":
            if labels is None and any(names is not None for names in declared):
                raise ValueError("Probability folds must all supply class_labels or none")
            if realign:
                names = fold_labels[index]
                if len(names) == 2 and values.shape[1] == 1:
                    values = np.column_stack([1 - _real(values), _real(values)])
                if len(set(names)) != len(names) or values.shape[1] != len(names):
                    raise ValueError("Probability columns must match the unique class_labels of their fold")
                aligned = np.zeros((len(values), len(labels)))
                aligned[:, [labels.index(name) for name in names]] = _real(values)
                values = aligned
        if source != "probabilities" and truth.shape != values.shape:
            raise ValueError("Validation targets and predictions must have the same shape")
        actual.append(truth)
        estimates.append(values)

    if source == "target_cells":
        # This named report pools complete cells. The descriptive target
        # report above intentionally reduces one scalar per target instead.
        truth = np.concatenate([_real(block) for block in actual]).reshape(-1)
        values = np.concatenate([_real(block) for block in estimates]).reshape(-1, 1)
        from n4m.metrics.scoring import rmse

        return rmse(truth, values[:, 0]), mean

    # Object arrays preserve the original identities across heterogeneous
    # NumPy integer widths. The label adapter checks the whole vocabulary.
    truth = np.concatenate(actual, dtype=object)
    if source == "probabilities":
        scores = classification_diagnostics(
            truth, np.concatenate(estimates), prediction_kind="probabilities", class_labels=labels
        )
    else:
        if labels is not None:
            labels = list(dict.fromkeys([*labels, *_labels(truth.reshape(-1, 1))]))
        scores = classification_diagnostics(
            truth, np.concatenate(estimates, dtype=object),
            class_labels=labels, multiclass=task == "multiclass_classification"
        )
    return scores[output], mean
