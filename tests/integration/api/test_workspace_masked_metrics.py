"""Masked workspace reports use recorded validation and test measurements."""

import csv
import io
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np

from nirs4all.data import PredictionResult, Predictions
from nirs4all.visualization.reports import TabReportManager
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
        index = TabReportManager._build_prediction_index(predictions)

    stored = final["scores"]["test"]
    assert np.isnan(final["y_true"]).any() and np.isfinite(final["y_true"]).any()
    assert "rmse:protein" in stored and "sep" not in stored
    with (
        patch("nirs4all.core.metrics.prediction_scores", side_effect=AssertionError("masked truth entered the dense metric path")),
        patch("nirs4all.core.metrics.eval_multi", side_effect=AssertionError("masked truth entered dense evaluation")),
        patch("nirs4all_core.validation_diagnostics", side_effect=AssertionError("masked truth entered pooled validation")),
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

        assert f"{stored['rmse']:.3f}" in final.summary()
        _, report = TabReportManager.generate_best_score_tab_report({"test": final}, aggregate=True)
        (score_row,) = csv.DictReader(io.StringIO(report))
        assert score_row["RMSE"] == f"{stored['rmse']:.3f}"
        assert score_row["SEP"] == "" and score_row["Consistency (%)"] == ""

        TabReportManager.enrich_refit_entries([final], index, "rmse")
        assert final["rmsecv"] is None
        assert final["mf_val"] == chain["cv_val_score"]
        per_model = TabReportManager.generate_per_model_summary([final], pred_index=index)
        assert f"{chain['cv_val_score']:.4f}" in per_model and "N/A" in per_model
