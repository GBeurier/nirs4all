"""Public PredictResult readers can reopen linked native evaluation rows."""

import base64
import io
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl
import pytest
from n4m import roles
from nirs4all_core import native_workspace
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.pipeline.storage.prediction_export import export_prediction_arrays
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


def test_saved_prediction_is_listed_with_the_runs_but_never_ranked(project, tmp_path):
    """A prediction made elsewhere has a dataset, a model name and arrays, but no trained model and no score."""
    from nirs4all.data.predictions import Predictions
    from nirs4all.workspace.store import WorkspaceStore

    x = np.random.default_rng(4).normal(size=(24, 3))
    nirs4all.run([KFold(3), Ridge()], (x, x[:, 0]), workspace_path=project, verbose=0, save_charts=False)
    trained = Predictions.from_workspace(project)
    ranking = [row["id"] for row in trained.top(99, score_scope="all")]
    result = nirs4all.PredictResult(y_pred=np.array([1.5, 2.5]), sample_ids=["b", "a"], preprocessing_steps=["SNV"])
    saved = nirs4all.save_workspace_predict_result(project, result, dataset_name="wheat", model_name="PLS", metric="rmse", X=x[:2])
    unlabeled = nirs4all.save_workspace_predict_result(
        project, nirs4all.PredictResult(y_pred=np.array(["low", "high"])), dataset_name="grade", task_type="classification",
        class_vocabulary={"schema_version": 1, "class_labels": [0, 1], "label_names": ["high", "low"]},
        probabilities={"class_ids": [1, 0], "values": [[0.2, 0.8], [0.6, 0.4]]},
    )

    merged = tmp_path / "merged"
    assert not Predictions.merge_stores([project], merged).errors
    for path in (project, merged):
        rows = Predictions.from_workspace(path)
        assert rows.num_predictions == trained.num_predictions + 2
        assert rows.get_datasets() == ["array_dataset", "grade", "wheat"]
        counts = rows.store_stats()
        assert counts["tables"]["predictions"] == rows.num_predictions and counts["arrays"]["datasets"]["wheat"]["rows"] == 1
        row, = Predictions.from_workspace(path, dataset_name="wheat").filter_predictions()
        assert (row["id"], row["model_name"], row["partition"], row["refit_context"]) == (saved, "PLS", "prediction", "standalone_prediction")
        np.testing.assert_array_equal(row["y_pred"], result.y_pred)
        np.testing.assert_array_equal(row["X"], x[:2])
        restored = rows.get_predict_result_by_id(saved)
        assert (restored.sample_ids, restored.preprocessing_steps) == (["b", "a"], ["SNV"])
        for scope in ("all", "mix", "refit", "folds"):
            for partition in ("val", "prediction", None):
                assert not {row["dataset_name"] for row in rows.top(99, score_scope=scope, rank_partition=partition)} & {"wheat", "grade"}
        assert [row["id"] for row in rows.top(99, score_scope="all")] == ranking
        assert rows.get_best(dataset_name="wheat") is None
        with WorkspaceStore.open_readonly(path) as store:
            listed, = store.query_predictions(dataset_name="wheat").to_dicts()
            assert [listed[key] for key in ("prediction_id", "run_id", "chain_id", "val_score", "scores")] == [saved, None, None, None, "{}"]
            assert store.query_predictions().height == rows.num_predictions
            assert store.query_predictions(partition="val").height == len(trained.filter_predictions(partition="val"))
            found = store.get_prediction(saved, load_arrays=True)
            np.testing.assert_array_equal(found["y_pred"], result.y_pred)
            assert found["sample_ids"] == ["b", "a"] and found["created_at"].tzinfo is not None
            category = store.get_prediction(unlabeled, load_arrays=True)
            assert category["y_pred"].tolist() == ["low", "high"] and category["sample_ids"] is None
            np.testing.assert_array_equal(category["y_proba"], [[0.8, 0.2], [0.4, 0.6]])  # Columns in the order of the vocabulary.
            assert set(store.query_top_chains(n=99)["dataset_name"]) == {"array_dataset"}
            assert {row["dataset_name"] for row in store.top_predictions(-1, partition=None).to_dicts()} == {"array_dataset"}
            assert store.list_runs().height == 1
        assert len(nirs4all.load_workspace_predict_results(path, dataset_name="wheat")) == 1
        with pytest.raises(ValueError, match="chain_id"):
            nirs4all.predict(row, x, workspace_path=path, trust_host_state=True)


def test_array_export_counts_only_the_datasets_with_a_requested_row(project):
    x = np.random.default_rng(4).normal(size=(24, 3))
    nirs4all.run([KFold(3), Ridge()], (x, x[:, 0]), workspace_path=project, verbose=0, save_charts=False)
    saved = nirs4all.save_workspace_predict_result(project, nirs4all.PredictResult(y_pred=np.array([1.5, 2.5])), dataset_name="wheat", model_name="PLS")

    def export(**request):
        return base64.b64decode(export_prediction_arrays(str(project), request)["content_base64"])

    assert set(pl.read_parquet(io.BytesIO(export(format="parquet", partition="val")))["dataset_name"]) == {"array_dataset"}
    for request in ({"partition": "prediction"}, {"model_name": "PLS"}, {"dataset_names": ["wheat"]}):
        assert pl.read_parquet(io.BytesIO(export(format="parquet", **request)))["prediction_id"].to_list() == [saved]
    for request, members in (({"partition": "val"}, 1), ({"partition": "val", "dataset_names": ["array_dataset", "wheat"]}, 1), ({}, 2)):
        with zipfile.ZipFile(io.BytesIO(export(**request))) as archive:
            assert len(archive.namelist()) == members
    with pytest.raises(ValueError, match="exactly one dataset"):
        export(format="parquet")
    for request in ({"dataset_names": ["wheat"], "partition": "val"}, {"partition": "test"}, {"dataset_names": ["corn"]}):
        with pytest.raises(ValueError, match="not_found"):
            export(format="parquet", **request)
