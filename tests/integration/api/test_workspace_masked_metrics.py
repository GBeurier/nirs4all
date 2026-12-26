"""Masked workspace reports use recorded validation and test measurements."""

from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from nirs4all.data import PredictionResult, Predictions
from nirs4all.workspace.store import WorkspaceStore
from tests.integration.api.test_multimodal_partial_targets import _partial_cohort, _run


def test_masked_workspace_reports_use_linked_metrics_without_dense_recomputation(tmp_path: Path) -> None:
    project = tmp_path / "workspace"
    with _run(_partial_cohort(), project):
        pass
    with Predictions() as predictions, WorkspaceStore.open_readonly(project) as workspace:
        (chain,) = workspace.query_chain_summaries().to_dicts()
        (descriptor,) = workspace.get_chain_predictions(chain["chain_id"], partition="test", fold_id="final").to_dicts()
        final = PredictionResult(workspace.get_prediction(descriptor["prediction_id"], load_arrays=True))
        workspace.load_predictions(predictions, dataset_name=None, load_arrays=True)

    stored = final["scores"]["test"]
    assert np.isnan(final["y_true"]).any() and np.isfinite(final["y_true"]).any()
    assert "rmse:protein" in stored and "sep" not in stored
    with (
        patch("nirs4all.core.metrics.prediction_scores", side_effect=AssertionError("masked truth entered the dense metric path")),
        patch("nirs4all.core.metrics.eval_multi", side_effect=AssertionError("masked truth entered dense evaluation")),
    ):
        assert final.eval_score() == stored
        assert final.eval_score(["RMSE", "rmse:protein", "sep"]) == {
            "RMSE": stored["rmse"], "rmse:protein": stored["rmse:protein"], "sep": None,
        }
        merged = PredictionResult({"train": None, "val": None, "test": final})
        assert merged.eval_score(["rmse"]) == {"test": {"rmse": stored["rmse"]}}

        unrelated = deepcopy(final)
        unrelated["result_metadata"]["dagml_projection"]["score_provenance"]["test"]["purpose"] = "model_selection"
        assert unrelated.eval_score(["rmse"]) == {"rmse": None}
        assert unrelated.eval_score() == {}

        (row,) = predictions.report()
        test = next(part for part in row["partitions"] if part["partition"] == "test")
        assert row["test_score"] == test["scores"]["rmse"] == stored["rmse"]
        assert test["statistics"]["sample_count"] == np.isfinite(final["y_true"]).any(axis=1).sum()
        assert row["cv_fold_mean"] == chain["cv_val_score"]
        (pooled,) = predictions.filter_predictions(partition="val", fold_id="avg")
        squares = (pooled["y_true"] - pooled["y_pred"]) ** 2
        assert row["cv_basis"] == "oof" and np.isnan(squares).any()
        assert row["cv_score"] == pytest.approx(np.sqrt(np.nanmean(squares, axis=0)).mean())
