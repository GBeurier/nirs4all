"""Named stacking validation matches regression fitted on outer-scoped inner OOF."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.pipeline.dagml.named_stacking import NamedStackingResult

_BRANCH_PENALTIES = (0.25, 4.0)
_META_PENALTY = 0.75
_TRAIN_ROWS = 24


def _ridge_predict(X: np.ndarray, y: np.ndarray, new_X: np.ndarray, alpha: float) -> np.ndarray:
    centered = X - X.mean(axis=0)
    weights = np.linalg.solve(centered.T @ centered + alpha * np.eye(X.shape[1]), centered.T @ (y - y.mean()))
    return np.asarray((new_X - X.mean(axis=0)) @ weights + y.mean())


def _inner_oof_prediction(
    X: np.ndarray, y: np.ndarray, train: np.ndarray, validation: np.ndarray,
) -> np.ndarray:
    """Build the inner training matrix independently from the DAG scheduler."""
    # The unshuffled native regression splitter sorts wire IDs before assigning
    # them round-robin to its two inner folds.
    ordered = np.asarray(sorted(train, key=lambda sample_id: f"s{sample_id}"))
    inner_columns, validation_columns = [], []
    for alpha in _BRANCH_PENALTIES:
        by_id: dict[int, float] = {}
        for inner_fold in range(2):
            fit_ids = ordered[1 - inner_fold::2]
            held_out = ordered[inner_fold::2]
            inner_prediction = _ridge_predict(X[fit_ids], y[fit_ids], X[held_out], alpha)
            by_id.update(zip(held_out.tolist(), inner_prediction.tolist(), strict=True))
        inner_columns.append([by_id[sample_id] for sample_id in train])
        validation_columns.append(_ridge_predict(X[train], y[train], X[validation], alpha))
    return _ridge_predict(np.column_stack(inner_columns), y[train], np.column_stack(validation_columns), _META_PENALTY)


def _run_stacking(X: np.ndarray, y: np.ndarray, workspace: Path) -> NamedStackingResult:
    result = nirs4all.run(
        [
            KFold(3),
            {"branch": {"low": [Ridge(_BRANCH_PENALTIES[0])], "high": [Ridge(_BRANCH_PENALTIES[1])]}},
            {"merge": "predictions"},
            Ridge(_META_PENALTY),
        ],
        (X, y, {"train": _TRAIN_ROWS}),
        engine="dag-ml",
        save_artifacts=False,
        save_charts=False,
        verbose=0,
        workspace_path=workspace,
    )
    assert isinstance(result, NamedStackingResult)
    return result


def _validation_row(result: NamedStackingResult, validation: np.ndarray) -> dict[str, Any]:
    rows = result.runs[-1].predictions.filter_predictions(partition="val", load_arrays=True)
    row, = (row for row in rows if set(row["sample_indices"]) == set(validation))
    return cast(dict[str, Any], row)


def test_meta_validation_rows_keep_cross_fitted_predictions(tmp_path: Path) -> None:
    rng = np.random.default_rng(692)
    # Use values exactly representable in the dataset's storage precision.
    X = rng.normal(size=(30, 4)).astype(np.float32).astype(float)
    y = (X[:, 0] + np.square(X[:, 1]) - 2 * X[:, 2]).astype(np.float32).astype(float)
    folds = list(KFold(3).split(X[:_TRAIN_ROWS]))
    result = _run_stacking(X, y, tmp_path / "baseline")
    try:
        assert result._dagml_score_set is not None
        for train, validation in folds:
            row = _validation_row(result, validation)
            predicted = _inner_oof_prediction(X, y, train, validation)
            by_id = dict(zip(validation.tolist(), predicted.tolist(), strict=True))
            np.testing.assert_allclose(row["y_pred"], [by_id[sample] for sample in row["sample_indices"]], atol=2e-6, rtol=2e-6)
            rmse = float(np.sqrt(np.mean(np.square(predicted - y[validation]))))
            assert row["val_score"] == pytest.approx(rmse, abs=2e-6)
            projection = row["result_metadata"]["dagml_projection"]
            provenance = projection["score_provenance"]["val"]
            native_scores = [
                report["metrics"]["rmse"] for report in result._dagml_score_set["reports"]
                if report["producer_node"] == projection["producer_node"]
                and report["fold_id"] == provenance["fold_id"]
                and report.get("variant_id") == provenance.get("variant_id")
                and report["partition"] == "validation"
                and report["row_count"] == len(validation)
            ]
            assert native_scores == pytest.approx([rmse], abs=2e-6)

        _, validation = folds[0]
        changed = y.copy()
        changed[validation] += np.linspace(50, 200, len(validation))
        repeated = _run_stacking(X, changed, tmp_path / "perturbed")
        try:
            original = _validation_row(result, validation)
            intervened = _validation_row(repeated, validation)
            by_id = dict(zip(original["sample_indices"], original["y_pred"], strict=True))
            np.testing.assert_array_equal(intervened["y_pred"], [by_id[sample] for sample in intervened["sample_indices"]])
            rmse = float(np.sqrt(np.mean(np.square(intervened["y_pred"] - changed[intervened["sample_indices"]]))))
            assert intervened["val_score"] == pytest.approx(rmse, abs=2e-6)
        finally:
            repeated.close()
    finally:
        result.close()
