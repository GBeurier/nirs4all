"""Native classification and multi-output regression from named raw modalities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from nirs4all_io import MultimodalDataset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import GroupKFold

import nirs4all
from nirs4all.operators.models.multimodal import MultimodalClassifier
from tests.integration.api.test_multimodal_dagml import _cohort, _model


def test_typed_regression_scores_preserve_variation_below_float32_resolution(tmp_path: Path) -> None:
    from nirs4all_core import open_workspace
    from nirs4all_io import TensorSource
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold

    x = np.arange(24, dtype=np.float64)[:, None]
    ids = [f"s{i}" for i in range(len(x))]
    truth = 1e9 + x[:, 0] / 4
    assert np.unique(truth.astype(np.float32)).size == 1
    sensors = {"sky": x, "ground": 2 * x}
    cohort = MultimodalDataset(
        {name: TensorSource(values, ids, representation_id="tabular_numeric") for name, values in sensors.items()},
        sample_ids=ids, y=truth, task_type="regression", partitions=["train"] * 18 + ["test"] * 6,
    )
    branches = {name: [Ridge(alpha=1.0)] for name in sensors}
    recipe = [KFold(3), {"branch": {"by_source": True, "steps": branches}}, {"merge": "auto"}]
    with nirs4all.run(recipe, cohort, engine="dag-ml", workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        assert result.cv_best_score > 0
    with open_workspace(tmp_path) as store:
        (run,) = store.runs()
        heldout = [row for row in store.query_predictions(run["run_id"]) if row["partition"] == "test" and row["fold_id"] == "final"]
    assert len(heldout) == len(sensors)
    for row in heldout:
        observed = truth[row["sample_indices"]]
        assert len(np.unique(observed)) == 6
        np.testing.assert_array_equal(np.ravel(row["y_true"]), observed)
        expected = root_mean_squared_error(observed, np.ravel(row["y_pred"]))
        assert 0 < expected < 0.01
        assert row["test_score"] == pytest.approx(expected, rel=1e-12)


def _classification_cohort(labels: str = "string") -> MultimodalDataset:
    original = _cohort(unequal_groups=True)
    classes = {
        "string": np.array(["healthy", "mild", "severe"]),
        "numeric": np.array([2, 7, 42]),
        "int64": np.array([2, 2**32 + 2, 2**63 - 1], dtype=np.int64),
    }[labels]
    return MultimodalDataset(
        original.sources, sample_ids=original.sample_ids, y=classes[np.arange(len(original)) % 3],
        groups=original.groups, partitions=original.partitions, name=original.name,
    )


def _classifier() -> MultimodalClassifier:
    return MultimodalClassifier(_model().transformers, LogisticRegression(C=0.3, max_iter=300))


def _run(model: Any, cohort: MultimodalDataset, workspace: Path, *, tuning: dict[str, Any] | None = None) -> Any:
    return nirs4all.run(
        [GroupKFold(3), {"model": model}], cohort, tuning=tuning, engine="dag-ml",
        refit=True, save_artifacts=True, save_charts=False, verbose=0, random_state=19, workspace_path=workspace,
    )
