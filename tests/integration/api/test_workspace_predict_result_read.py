"""Public PredictResult readers can reopen linked native evaluation rows."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from n4m import roles
from nirs4all_core import native_workspace
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold

import nirs4all
from tests._core_reads import needs_read_at_revision


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    path = tmp_path / "core"
    native_workspace(path, "create", project_id="predict-result-reader")
    return path


@needs_read_at_revision
def test_prediction_reader_keeps_the_revision_it_opened(project, monkeypatch):
    from nirs4all.api import _native_prediction

    saved = nirs4all.PredictResult(y_pred=np.array([21.0, 22.0]), sample_ids=["lot.2", "lot.1"])
    nirs4all.save_workspace_predict_result(project, saved)
    commits = []

    original = _native_prediction.native_workspace

    def publish_after_standalone_read(path, operation, **options):
        response = original(path, operation, **options)
        if operation == "read_predictions":
            commits.append(original(path, "append_record", profile="note", record_id="one",
                                    fingerprint="v1", payload_json='{"name":"concurrent"}'))
        return response

    monkeypatch.setattr(_native_prediction, "native_workspace", publish_after_standalone_read)
    (loaded,) = nirs4all.load_workspace_predict_results(project)
    assert len(commits) == 1
    np.testing.assert_array_equal(loaded.y_pred, saved.y_pred)
    assert loaded.sample_ids == saved.sample_ids


def test_public_predict_result_loads_evaluations_and_standalone_points(project):
    x = np.random.default_rng(42).normal(size=(30, 4)).astype(np.float32)
    y = np.column_stack((x[:, 0] + x[:, 1] ** 2, 2 * x[:, 2] - x[:, 3]))
    with nirs4all.run(
        [KFold(3, shuffle=True, random_state=5), Ridge()], (x, y, {"train": 24}), engine="dag-ml",
        workspace_path=project, save_artifacts=False, save_charts=False, verbose=0,
    ) as trained:
        public = trained.predictions.to_dicts()
    final, = [row for row in public if (row["partition"], row["fold_id"]) == ("test", "final")]
    dataset = final["dataset_name"]
    standalone = nirs4all.PredictResult(y_pred=np.array([21.0, 22.0]), sample_ids=["lot.2", "lot.1"])
    standalone_id = nirs4all.save_workspace_predict_result(project, standalone, dataset_name=dataset)
    catalog = native_workspace(project, "list", read_only=True)

    with patch("joblib.load", side_effect=AssertionError("reading evaluation rows hydrated fitted state")):
        result = nirs4all.load_workspace_predict_result(project, final["id"])
        np.testing.assert_array_equal(result.y_pred, final["y_pred"])
        assert result.y_pred.shape == (6, 2)
        np.testing.assert_array_equal(result.metadata["y_true"], final["y_true"])
        np.testing.assert_array_equal(result.sample_indices, final["sample_indices"])
        assert result.sample_ids == final["metadata"]["physical_sample_id"]
        assert result.model_name == final["model_name"]
        assert result.interval_coverages == () and result.conformal_guarantee_status is None
        assert result.spectral_replay_evidence_status["has_executable_X_or_spectra"] is False
        assert result.metadata["result_metadata"]["workspace_run"] == final["result_metadata"]["workspace_run"]
        evidence = result.metadata["native_prediction"]
        assert evidence["prediction_id"] == final["id"]
        assert evidence["chain_id"] == final["chain_id"]
        assert evidence["pipeline_id"] == final["pipeline_uid"]
        assert evidence["partition"] == "test" and evidence["fold_id"] == "final"
        assert evidence["metric"] == final["metric"]
        assert evidence["scores"] == final["scores"]
        assert evidence["target_names"] == final["result_metadata"]["dagml_projection"]["target_names"]

        loaded_standalone = nirs4all.load_workspace_predict_result(project, standalone_id)
        np.testing.assert_array_equal(loaded_standalone.y_pred, standalone.y_pred)
        assert loaded_standalone.sample_ids == standalone.sample_ids
        standalone_row, *evaluation_rows = nirs4all.load_workspace_predict_results(project, dataset_name=dataset)
        np.testing.assert_array_equal(standalone_row.y_pred, standalone.y_pred)
        assert len(evaluation_rows) == len(public)
        assert {row.metadata["native_prediction"]["prediction_id"] for row in evaluation_rows} == {row["id"] for row in public}
        assert not nirs4all.load_workspace_predict_results(project, dataset_name="not-present")
        with pytest.raises(KeyError, match="workspace prediction not found"):
            nirs4all.load_workspace_predict_result(project, "missing-prediction")

    assert native_workspace(project, "list", read_only=True) == catalog
    assert not (project / "store.sqlite").exists()

    (entry,) = catalog["result"]["predictions"]
    (project / "objects" / entry["sha256"]).write_bytes(b"corrupted standalone points")
    with pytest.raises(RuntimeError, match="object_integrity"):
        nirs4all.load_workspace_predict_result(project, standalone_id)


def test_public_predict_result_bulk_keeps_only_point_bearing_macro_evaluations(project):
    x = np.random.default_rng(29).normal(size=(48, 6))
    y = 3 * x[:, 0] + 0.1 * x[:, 1]
    pipeline = [
        {"y_processing": roles.IntegerKBinsDiscretizer(return_centers=True, n_bins=3, strategy="quantile")},
        KFold(3, shuffle=True, random_state=7),
        LogisticRegression(),
    ]
    data = {"x_train": x[:36], "y_train": y[:36], "x_test": x[36:], "y_test": y[36:]}
    with nirs4all.run(
        pipeline, data, engine="dag-ml", workspace_path=project, save_artifacts=False, save_charts=False, verbose=0,
    ) as trained:
        public = trained.predictions.to_dicts()
    macro, = [row for row in public if row["fold_id"] == "macro"]
    with pytest.raises(ValueError, match="does not contain non-empty 'y_pred'"):
        nirs4all.load_workspace_predict_result(project, macro["id"])
    rows = nirs4all.load_workspace_predict_results(project)
    assert len(rows) == len(public) - 1
    assert {row.metadata["native_prediction"]["prediction_id"] for row in rows} == {
        row["id"] for row in public if row["id"] != macro["id"]
    }
    assert all(row.interval_coverages == () and row.conformal_guarantee_status is None for row in rows)
    assert not (project / "store.sqlite").exists()
