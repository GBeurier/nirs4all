"""Tests for store-backed Predictions facade.

Verifies that the Predictions class correctly integrates with WorkspaceStore
for buffer/flush, ranking, filtering, and array round-trip operations.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import numpy as np
import polars as pl
import pytest
from nirs4all_core import native_workspace
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict

import nirs4all
from nirs4all.data import SpectroDataset
from nirs4all.data.predictions import Predictions
from nirs4all.pipeline.storage.workspace_store import WorkspaceStore

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_store(tmp_path: Path) -> WorkspaceStore:
    """Create a WorkspaceStore rooted at *tmp_path*."""
    return WorkspaceStore(tmp_path / "workspace")


def _setup_store_hierarchy(store: WorkspaceStore, dataset_name: str = "wheat") -> tuple[str, str]:
    """Create run -> pipeline -> chain hierarchy and return (pipeline_id, chain_id).

    The SQLite schema enforces foreign key constraints, so predictions
    require valid pipeline_id and chain_id references.
    """
    run_id = store.begin_run(
        "test_run",
        config={"metric": "rmse"},
        datasets=[{"name": dataset_name}],
    )
    pipeline_id = store.begin_pipeline(
        run_id=run_id,
        name="0001_pls_test",
        expanded_config=[{"model": "PLSRegression"}],
        generator_choices=[],
        dataset_name=dataset_name,
        dataset_hash="abc123",
    )
    chain_id = store.save_chain(
        pipeline_id=pipeline_id,
        steps=[{"step_idx": 0, "operator_class": "PLSRegression", "params": {}, "artifact_id": None, "stateless": False}],
        model_step_idx=0,
        model_class="sklearn.cross_decomposition.PLSRegression",
        preprocessings="",
        fold_strategy="per_fold",
        fold_artifacts={},
        shared_artifacts={},
    )
    return pipeline_id, chain_id


def _make_predictions_with_store(tmp_path: Path) -> tuple[Predictions, WorkspaceStore, str, str]:
    """Create a Predictions instance backed by a WorkspaceStore.

    Returns:
        Tuple of (Predictions, WorkspaceStore, pipeline_id, chain_id).
    """
    store = _make_store(tmp_path)
    pipeline_id, chain_id = _setup_store_hierarchy(store)
    preds = Predictions(store=store)
    return preds, store, pipeline_id, chain_id


def _add_sample_predictions(preds: Predictions, n: int = 10) -> list[str]:
    """Add *n* sample predictions to the buffer and return their IDs."""
    ids = []
    for i in range(n):
        pred_id = preds.add_prediction(
            dataset_name="wheat",
            dataset_path="/data/wheat",
            config_name="pls_config",
            config_path="/configs/pls.yaml",
            pipeline_uid=f"pipe_{i:03d}",
            step_idx=0,
            op_counter=i,
            model_name=f"PLS_{i + 1}",
            model_classname="PLSRegression",
            fold_id=0,
            partition="val",
            y_true=np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
            y_pred=np.array([1.0, 2.0, 3.0, 4.0, 5.0]) + np.random.randn(5) * 0.1 * (i + 1),
            val_score=0.1 * (i + 1),
            test_score=0.12 * (i + 1),
            train_score=0.08 * (i + 1),
            metric="rmse",
            task_type="regression",
            n_samples=5,
            n_features=100,
        )
        ids.append(pred_id)
    return ids


@pytest.fixture
def native_project(tmp_path):
    path = tmp_path / "workspace"
    native_workspace(path, "create", project_id="prediction-store")
    return path


def _publish(path, model, *, name="wheat", retain=False):
    x = np.random.default_rng(42).normal(size=(30, 4)).astype(np.float32)
    y = (2 * x[:, 0] + np.sin(x[:, 1])).astype(np.float32)
    data = SpectroDataset(name)
    data.set_task_type("regression")
    data.add_samples(x[:25], {"partition": "train"})
    data.add_samples(x[25:], {"partition": "test"})
    data.add_targets(y)
    with nirs4all.run(
        [KFold(5), model], data, engine="dag-ml", workspace_path=path,
        save_artifacts=retain, save_charts=False, verbose=0,
    ) as result:
        return x, y, result.predictions.to_dicts()


def _snapshot(path):
    return {entry.relative_to(path): entry.read_bytes() for entry in path.rglob("*") if entry.is_file()}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestPredictionsBufferFlush:
    """Test buffer accumulation and flush to store."""

    def test_buffer_flush_100_predictions(self, tmp_path):
        """Add 100 predictions, flush, and verify all are persisted in store."""
        preds, store, pipeline_id, chain_id = _make_predictions_with_store(tmp_path)

        # Add 100 predictions
        for i in range(100):
            preds.add_prediction(
                dataset_name="wheat",
                dataset_path="/data/wheat",
                config_name="config",
                config_path="/configs/c.yaml",
                model_name=f"model_{i}",
                model_classname="PLSRegression",
                fold_id=0,
                partition="val",
                y_true=np.array([1.0, 2.0]),
                y_pred=np.array([1.1, 2.1]),
                val_score=0.1 + i * 0.001,
                metric="rmse",
                task_type="regression",
                n_samples=2,
                n_features=50,
            )

        assert len(preds._buffer) == 100

        # Flush with valid pipeline_id
        preds.flush(pipeline_id=pipeline_id, chain_id=chain_id)

        # Buffer is preserved (downstream code reads from it after flush)
        assert len(preds._buffer) == 100

        # Store should have all 100
        df = store.query_predictions()
        assert df.height == 100

    def test_flush_without_store_is_noop(self):
        """Flush on a store-less Predictions does nothing."""
        preds = Predictions()
        preds.add_prediction(
            dataset_name="wheat",
            model_name="PLS",
            model_classname="PLSRegression",
            fold_id=0,
            partition="val",
            y_true=np.array([1.0]),
            y_pred=np.array([1.1]),
            val_score=0.1,
            metric="rmse",
            task_type="regression",
            n_samples=1,
            n_features=50,
        )

        # Should not raise
        preds.flush(pipeline_id="test")

        # Buffer still intact (no store to flush to)
        assert len(preds._buffer) == 1

    def test_flush_with_chain_id_resolver(self, tmp_path):
        """flush() supports per-row chain resolution for runtime persistence."""
        preds, store, pipeline_id, chain_id_1 = _make_predictions_with_store(tmp_path)
        chain_id_2 = store.save_chain(
            pipeline_id=pipeline_id,
            steps=[{"step_idx": 1, "operator_class": "Ridge", "params": {}, "artifact_id": None, "stateless": False}],
            model_step_idx=1,
            model_class="sklearn.linear_model.Ridge",
            preprocessings="",
            fold_strategy="per_fold",
            fold_artifacts={},
            shared_artifacts={},
        )

        preds.add_prediction(
            dataset_name="wheat",
            model_name="PLS",
            model_classname="PLSRegression",
            fold_id=0,
            partition="val",
            y_true=np.array([1.0]),
            y_pred=np.array([1.1]),
            val_score=0.2,
            metric="rmse",
            task_type="regression",
            n_samples=1,
            n_features=10,
        )
        preds.add_prediction(
            dataset_name="wheat",
            model_name="Ridge",
            model_classname="Ridge",
            fold_id=0,
            partition="val",
            y_true=np.array([1.0]),
            y_pred=np.array([0.9]),
            val_score=0.1,
            metric="rmse",
            task_type="regression",
            n_samples=1,
            n_features=10,
        )

        preds.flush(
            pipeline_id=pipeline_id,
            chain_id_resolver=lambda row: chain_id_1 if row["model_name"] == "PLS" else chain_id_2,
        )

        df = store.query_predictions(pipeline_id=pipeline_id)
        assert len(df) == 2
        assert set(df["chain_id"].to_list()) == {chain_id_1, chain_id_2}


class TestPredictionsTop:
    """Test top() ranking from in-memory buffer."""

    def test_top_5_returns_correct_ranking(self):
        """top(5) returns the 5 best predictions sorted by score."""
        preds = Predictions()
        _add_sample_predictions(preds, n=10)

        # Lower RMSE is better (ascending)
        top_5 = preds.top(5, rank_metric="", rank_partition="val", ascending=True, score_scope="folds")

        assert len(top_5) == 5

        # Verify ascending order
        scores = [r["rank_score"] for r in top_5]
        assert scores == sorted(scores)

        # The best (lowest) score should be first
        assert top_5[0]["val_score"] == pytest.approx(0.1, abs=0.01)

    def test_top_returns_rank_score_field(self):
        """Each result from top() should have a rank_score field."""
        preds = Predictions()
        _add_sample_predictions(preds, n=3)

        results = preds.top(3, rank_metric="", rank_partition="val", ascending=True)

        for r in results:
            assert "rank_score" in r
            assert r["rank_score"] is not None

    def test_class_metrics_of_a_regression_have_no_value(self):
        """A display list with class metrics keeps the other scores, as in SDK 1.10.0."""
        predictions = Predictions()
        _add_sample_predictions(predictions, n=3)
        row = predictions.filter_predictions(partition="val")[0]
        rmse = float(np.sqrt(np.mean((row["y_true"] - row["y_pred"]) ** 2)))

        shown = predictions.top(1, display_metrics=["rmse", "accuracy", "f1_macro"], display_partition="val", model_name="PLS_1")[0]

        assert shown["rmse"] == pytest.approx(rmse)
        assert shown["accuracy"] is None and shown["f1_macro"] is None
        assert shown.eval_score(["rmse", "accuracy"]) == {"rmse": pytest.approx(rmse), "accuracy": None}
        assert len(predictions.top(3, rank_metric="accuracy")) == 0

    def test_top_empty_returns_empty(self):
        """top() on empty predictions returns empty list."""
        preds = Predictions()
        results = preds.top(5, rank_metric="rmse", rank_partition="val")
        assert len(results) == 0


class TestPredictionsFilter:
    """Test filter_predictions on in-memory buffer."""

    def test_filter_by_dataset(self):
        """filter(dataset_name='wheat') returns only wheat predictions."""
        preds = Predictions()

        # Add wheat predictions
        for i in range(3):
            preds.add_prediction(
                dataset_name="wheat",
                model_name=f"model_{i}",
                model_classname="PLSRegression",
                fold_id=0,
                partition="val",
                y_true=np.array([1.0]),
                y_pred=np.array([1.1]),
                val_score=0.1,
                metric="rmse",
                task_type="regression",
                n_samples=1,
                n_features=50,
            )

        # Add corn predictions
        for i in range(2):
            preds.add_prediction(
                dataset_name="corn",
                model_name=f"model_{i}",
                model_classname="PLSRegression",
                fold_id=0,
                partition="val",
                y_true=np.array([1.0]),
                y_pred=np.array([1.1]),
                val_score=0.1,
                metric="rmse",
                task_type="regression",
                n_samples=1,
                n_features=50,
            )

        wheat_preds = preds.filter_predictions(dataset_name="wheat")
        assert len(wheat_preds) == 3
        assert all(p["dataset_name"] == "wheat" for p in wheat_preds)

        corn_preds = preds.filter_predictions(dataset_name="corn")
        assert len(corn_preds) == 2


class TestPredictionsArraysRoundtrip:
    """Test array storage and retrieval through flush."""

    def test_arrays_roundtrip(self, native_project):
        x, y, public = _publish(native_project, Ridge())
        (expected,) = [row for row in public if (row["partition"], str(row["fold_id"])) == ("val", "0")]
        train, val = next(KFold(5).split(x[:25]))
        independent = Ridge().fit(x[train], y[train]).predict(x[val])
        with WorkspaceStore.open_readonly(native_project) as store:
            (entry,) = store.query_predictions(partition="val", fold_id="0").to_dicts()
            assert entry["prediction_id"] == expected["id"]
            loaded = store.get_prediction(entry["prediction_id"], load_arrays=True)
        assert loaded is not None
        np.testing.assert_array_equal(loaded["y_true"], expected["y_true"])
        np.testing.assert_array_equal(loaded["y_pred"], expected["y_pred"])
        np.testing.assert_array_equal(loaded["sample_indices"], val)
        assert loaded["sample_ids"] == expected["metadata"]["physical_sample_id"]
        np.testing.assert_array_equal(np.ravel(loaded["y_true"]), y[val])
        np.testing.assert_allclose(np.ravel(loaded["y_pred"]), independent, rtol=0, atol=1e-6)

    def test_weights_roundtrip(self, tmp_path):
        """Save and load sample weights through flush."""
        preds, store, pipeline_id, chain_id = _make_predictions_with_store(tmp_path)

        weights = np.array([0.5, 1.0, 1.5, 2.0, 0.8])

        preds.add_prediction(
            dataset_name="wheat",
            model_name="PLS_10",
            model_classname="PLSRegression",
            fold_id=0,
            partition="val",
            y_true=np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
            y_pred=np.array([1.1, 2.2, 2.8, 4.1, 5.3]),
            weights=weights,
            val_score=0.15,
            metric="rmse",
            task_type="regression",
            n_samples=5,
            n_features=100,
        )

        preds.flush(pipeline_id=pipeline_id, chain_id=chain_id)

        df = store.query_predictions()
        pred_id = df["prediction_id"][0]
        loaded = store.get_prediction(pred_id, load_arrays=True)
        assert loaded is not None
        np.testing.assert_array_almost_equal(loaded["weights"], weights)

    def test_spectral_replay_evidence_roundtrip_through_add_prediction(self, native_project):
        x = np.array([[1.0, 10.0], [2.0, 20.0]], dtype=float)
        result_metadata = {
            "robustness_evidence": {
                "X": "prediction_arrays.X",
                "predictor_bundle": "models/pls.n4a",
                "publisher": "nirs4all.predictions.add_prediction",
            }
        }
        original = nirs4all.PredictResult(
            y_pred=np.array([1.1, 1.9]), model_name="PLS_10",
            sample_ids=["lot.10", "lot.20"], sample_indices=np.array([10, 20], dtype=np.int64),
        )
        prediction_id = nirs4all.save_workspace_predict_result(
            native_project, original, dataset_name="wheat", X=x,
            result_metadata=result_metadata, model_classname="PLSRegression", metric="rmse",
        )
        loaded = nirs4all.load_workspace_predict_result(native_project, prediction_id)
        (reloaded,) = nirs4all.load_workspace_predict_results(native_project, dataset_name="wheat")
        for result in (loaded, reloaded):
            np.testing.assert_array_equal(result.metadata["X"], x)
            np.testing.assert_array_equal(result.y_pred, original.y_pred)
            np.testing.assert_array_equal(result.sample_indices, [10, 20])
            assert result.sample_ids == original.sample_ids
            assert result.metadata["result_metadata"] == result_metadata
            assert result.robustness_evidence == result_metadata["robustness_evidence"]
            assert result.spectral_replay_evidence_status["status"] == "ready_for_spectral_replay"

    def test_merge_stores_copies_spectral_replay_sidecar_evidence(self, tmp_path):
        """merge_stores preserves X/spectra and result_metadata evidence."""
        X = np.array([[1.0, 10.0], [2.0, 20.0]], dtype=float)
        result_metadata = {
            "robustness_evidence": {
                "X": "prediction_arrays.X",
                "predictor_bundle": "models/pls.n4a",
            }
        }
        original = nirs4all.PredictResult(
            y_pred=np.array([1.1, 1.9]), model_name="PLS_10",
            sample_ids=["lot.10", "lot.20"], sample_indices=np.array([10, 20], dtype=np.int64),
        )
        prediction_id = nirs4all.save_workspace_predict_result(
            tmp_path / "source", original, dataset_name="wheat", X=X,
            result_metadata=result_metadata, model_classname="PLSRegression", metric="rmse",
        )

        target_dir = tmp_path / "target"
        report = Predictions.merge_stores([tmp_path / "source"], target_dir)

        assert report.predictions_merged == 1
        loaded = nirs4all.load_workspace_predict_result(target_dir, prediction_id)
        np.testing.assert_allclose(loaded.metadata["X"], X)
        np.testing.assert_array_equal(loaded.y_pred, original.y_pred)
        np.testing.assert_array_equal(loaded.sample_indices, [10, 20])
        assert loaded.metadata["result_metadata"] == result_metadata


class TestResultBestScore:
    """Test that result scores are correctly computed from store-backed predictions."""

    def test_best_rmse_from_buffer(self):
        """get_best() should return the correct best prediction from buffer."""
        preds = Predictions()

        # Add predictions with known RMSE scores
        preds.add_prediction(
            dataset_name="wheat",
            model_name="PLS_3",
            model_classname="PLSRegression",
            fold_id=0,
            partition="val",
            y_true=np.array([1.0, 2.0, 3.0]),
            y_pred=np.array([1.0, 2.0, 3.0]),  # Perfect prediction
            val_score=0.05,
            test_score=0.06,
            metric="rmse",
            task_type="regression",
            n_samples=3,
            n_features=50,
        )

        preds.add_prediction(
            dataset_name="wheat",
            model_name="PLS_5",
            model_classname="PLSRegression",
            fold_id=0,
            partition="val",
            y_true=np.array([1.0, 2.0, 3.0]),
            y_pred=np.array([1.5, 2.5, 3.5]),  # Worse prediction
            val_score=0.5,
            test_score=0.6,
            metric="rmse",
            task_type="regression",
            n_samples=3,
            n_features=50,
        )

        best = preds.get_best(metric="", ascending=True, score_scope="folds")
        assert best is not None
        assert best["model_name"] == "PLS_3"
        assert best["val_score"] == 0.05

    def test_top_with_precomputed_scores(self):
        """top() should use pre-computed scores from scores dict."""
        preds = Predictions()

        scores = {
            "val": {"rmse": 0.99, "r2": 0.01},
            "test": {"rmse": 1.01, "r2": -0.01},
        }

        preds.add_prediction(
            dataset_name="wheat",
            model_name="PLS_5",
            model_classname="PLSRegression",
            fold_id=0,
            partition="val",
            y_true=np.array([1.0, 2.0, 3.0]),
            y_pred=np.array([1.1, 2.1, 2.9]),
            val_score=0.99,
            scores=scores,
            metric="rmse",
            task_type="regression",
            n_samples=3,
            n_features=50,
        )

        results = preds.top(1, rank_partition="val", rank_metric="rmse", score_scope="folds")
        assert len(results) == 1
        assert results[0]["rank_score"] == 0.99

        results_r2 = preds.top(1, rank_partition="val", rank_metric="r2", score_scope="folds")
        assert len(results_r2) == 1
        assert results_r2[0]["rank_score"] == 0.01


class TestFlushAndQueryStore:
    """End-to-end: buffer -> flush -> query store."""

    def test_flush_and_query_top_predictions(self, native_project):
        alphas = (0.1, 1, 5, 25, 100)
        models = {"branch": {str(alpha): [Ridge(alpha)] for alpha in alphas}}
        x, y, _ = _publish(native_project, models)
        scores = {}
        for alpha in alphas:
            points = cross_val_predict(Ridge(alpha), x[:25], y[:25], cv=KFold(5))
            scores[str(alpha)] = float(np.sqrt(np.mean((points.astype(float) - y[:25]) ** 2)))
        assert len(set(scores.values())) == 5
        predicted_order = sorted(scores, key=scores.__getitem__)[:3]
        with WorkspaceStore.open_readonly(native_project) as store:
            rows = store.query_top_chains(metric="rmse", ascending=True, n=3).to_dicts()
        assert len(rows) == 3
        assert [row["branch_name"] for row in rows] == predicted_order
        assert all(row["selection_basis"] == "oof" for row in rows)
        for row in rows:
            assert row["selection_val_score"] == pytest.approx(scores[row["branch_name"]], abs=1e-6)

    def test_flush_preserves_scores_dict(self, native_project):
        x, y, public = _publish(native_project, Ridge())
        (chosen,) = [row for row in public if (row["partition"], str(row["fold_id"])) == ("val", "0")]
        with WorkspaceStore.open_readonly(native_project) as store:
            loaded = store.get_prediction(chosen["id"])
        assert loaded is not None
        scores = loaded["scores"]
        assert scores == chosen["scores"]
        train, val = next(KFold(5).split(x[:25]))
        fit = Ridge().fit(x[train], y[train])
        validation_points = fit.predict(x[val])
        test_points = fit.predict(x[25:])
        rmse = float(np.sqrt(np.mean((validation_points.astype(float) - y[val]) ** 2)))
        assert scores["val"]["rmse"] == pytest.approx(rmse, abs=1e-6)
        assert scores["val"]["r2"] == pytest.approx(r2_score(y[val], validation_points), abs=1e-6)
        assert scores["test"]["mae"] == pytest.approx(mean_absolute_error(y[25:], test_points), abs=1e-6)


# ---------------------------------------------------------------------------
# Phase 3 — User-Facing API tests
# ---------------------------------------------------------------------------


class TestPredictionsFromWorkspacePath:
    """Test Predictions(db_path=workspace_dir)."""

    @pytest.mark.parametrize("operation", ["directory", "metadata", "stats", "cli", "merge"])
    def test_reads_leave_pending_workspace_maintenance_to_writers(self, native_project, tmp_path, capsys, operation):
        """Neither inspection nor reading a merge source may reconcile the store."""
        x, y, original = _publish(native_project, Ridge())
        root = native_project
        # An interrupted writer can leave a file that no revision names.
        (root / "objects" / ("0" * 64)).write_bytes(b"pending")
        before = _snapshot(root)
        if operation == "directory":
            rows = Predictions.from_workspace(root, dataset_name="wheat").filter_predictions()
            assert len(rows) == len(original)
            (final,) = [row for row in rows if (row["partition"], row["fold_id"]) == ("test", "final")]
            np.testing.assert_allclose(np.ravel(final["y_pred"]), Ridge().fit(x[:25], y[:25]).predict(x[25:]), rtol=0, atol=1e-6)
        elif operation == "metadata":
            rows = Predictions.from_file(root / "catalog.sqlite", load_arrays=False).filter_predictions()
            assert len(rows) == len(original)
            assert all(row.get("y_pred") is None or len(row["y_pred"]) == 0 for row in rows)
        elif operation == "stats":
            assert Predictions.from_workspace(root).store_stats()["tables"]["predictions"] == len(original)
        elif operation == "cli":
            from argparse import Namespace

            from nirs4all.cli.commands.workspace import workspace_robustness_evidence

            args = Namespace(workspace=root, dataset="wheat", id=None, ready_only=False, limit=None, json=True)
            workspace_robustness_evidence(args)
            assert json.loads(capsys.readouterr().out)["count"] == len(original)
        else:
            report = Predictions.merge_stores([root], tmp_path / "merged")
            assert not report.errors
            assert report.predictions_merged == len(original)
        assert _snapshot(root) == before

    def test_missing_workspace_cannot_masquerade_as_empty_history(self, tmp_path):
        missing = tmp_path / "missing"
        with pytest.raises(FileNotFoundError):
            Predictions.from_workspace(missing)
        assert not missing.exists()
        report = Predictions.merge_stores([missing], tmp_path / "merged")
        assert len(report.errors) == 1
        assert not missing.exists()

    def test_predictions_from_workspace_path(self, native_project):
        models = (Ridge(), Lasso(0.1), ElasticNet(0.1), LinearRegression(), DummyRegressor())
        recipe = {"branch": {str(i): [model] for i, model in enumerate(models)}}
        _, _, original = _publish(native_project, recipe)
        with Predictions(native_project) as predictions:
            assert predictions.num_predictions == len(original)
            assert set(predictions.get_models()) == {type(model).__name__ for model in models}
            validation = predictions.filter_predictions(partition="val", fold_id="0")
        assert len(validation) == 5
        assert {row["id"] for row in validation} == {
            row["id"] for row in original if (row["partition"], str(row["fold_id"])) == ("val", "0")
        }

    def test_predictions_from_sqlite_file(self, native_project):
        """Predictions.from_file accepts the database file inside a workspace."""
        _, _, original = _publish(native_project, Ridge())
        preds = Predictions.from_file(native_project / "catalog.sqlite")
        assert preds.num_predictions == len(original)
        preds.close()


class TestPredictionsFromParquet:
    """Test Predictions.from_parquet() portable mode."""

    def _write_portable_parquet(self, tmp_path, n: int = 5, dataset_name: str = "wheat") -> Path:
        """Write a portable Parquet file with *n* rows."""
        import pyarrow as pa
        import pyarrow.parquet as pq

        records = []
        for i in range(n):
            records.append(
                {
                    "prediction_id": f"pred_{i:04d}",
                    "dataset_name": dataset_name,
                    "model_name": f"PLS_{i + 1}",
                    "fold_id": "0",
                    "partition": "val",
                    "metric": "rmse",
                    "val_score": 0.1 * (i + 1),
                    "task_type": "regression",
                    "y_true": [1.0, 2.0, 3.0],
                    "y_pred": [1.1 + 0.1 * i, 2.1, 3.1],
                    "y_proba": None,
                    "y_proba_shape": None,
                    "sample_indices": None,
                    "weights": None,
                }
            )

        schema = pa.schema(
            [
                ("prediction_id", pa.utf8()),
                ("dataset_name", pa.utf8()),
                ("model_name", pa.utf8()),
                ("fold_id", pa.utf8()),
                ("partition", pa.utf8()),
                ("metric", pa.utf8()),
                ("val_score", pa.float64()),
                ("task_type", pa.utf8()),
                ("y_true", pa.list_(pa.float64())),
                ("y_pred", pa.list_(pa.float64())),
                ("y_proba", pa.list_(pa.float64())),
                ("y_proba_shape", pa.list_(pa.int32())),
                ("sample_indices", pa.list_(pa.int32())),
                ("weights", pa.list_(pa.float64())),
            ]
        )

        columns = {field.name: [rec[field.name] for rec in records] for field in schema}
        table = pa.table(columns, schema=schema)
        path: Path = tmp_path / f"{dataset_name}.parquet"
        pq.write_table(table, path)
        return cast(Path, path)

    def test_from_parquet(self, tmp_path):
        """Predictions.from_parquet() loads arrays and metadata."""
        path = self._write_portable_parquet(tmp_path, n=5)
        preds = Predictions.from_parquet(path)
        assert preds.num_predictions == 5
        assert set(preds.get_models()) == {f"PLS_{i}" for i in range(1, 6)}

        # Check arrays are loaded
        entry = preds.filter_predictions(model_name="PLS_1")[0]
        assert entry["y_true"] is not None
        np.testing.assert_array_almost_equal(entry["y_true"], [1.0, 2.0, 3.0])

    def test_auto_detect_parquet(self, tmp_path):
        path = self._write_portable_parquet(tmp_path, n=3)
        preds = Predictions(path)
        # Portable rows are detached from their input file after construction.
        path.unlink()
        preds.close()
        assert preds.num_predictions == 3
        assert set(preds.get_models()) == {"PLS_1", "PLS_2", "PLS_3"}
        for row in preds.filter_predictions():
            np.testing.assert_array_almost_equal(row["y_true"], [1.0, 2.0, 3.0])

    def test_portable_mode_rejects_store_methods(self, tmp_path):
        """Store-requiring methods raise RuntimeError in portable mode."""
        path = self._write_portable_parquet(tmp_path, n=2)
        preds = Predictions.from_parquet(path)
        with pytest.raises(RuntimeError, match="requires a workspace store"):
            preds.query("SELECT 1")
        with pytest.raises(RuntimeError, match="requires a workspace store"):
            preds.store_stats()


class TestMergeStores:
    """Test Predictions.merge_stores()."""

    def test_merge_stores(self, tmp_path):
        """Merge 2 workspace stores into a target."""
        from nirs4all.data.predictions import MergeReport

        _, _, wheat = _publish(tmp_path / "src_a", Ridge())
        _, _, corn = _publish(tmp_path / "src_b", Ridge(), name="corn")

        target_dir = tmp_path / "target"
        report = Predictions.merge_stores(
            sources=[tmp_path / "src_a", tmp_path / "src_b"],
            target=target_dir,
        )

        assert isinstance(report, MergeReport)
        assert report.total_sources == 2
        assert report.predictions_merged == len(wheat) + len(corn)
        assert set(report.datasets_merged) == {"wheat", "corn"}

        # Verify target has all predictions
        with Predictions(target_dir) as p:
            assert {row["id"] for row in p.to_dicts()} == {row["id"] for row in wheat + corn}

    def test_merge_with_dataset_filter(self, tmp_path):
        """merge_stores with datasets filter only merges requested datasets."""
        _, _, wheat = _publish(tmp_path / "src_a", Ridge())
        _publish(tmp_path / "src_b", Ridge(), name="corn")

        report = Predictions.merge_stores(
            sources=[tmp_path / "src_a", tmp_path / "src_b"],
            target=tmp_path / "target",
            datasets=["wheat"],
        )

        assert report.predictions_merged == len(wheat)
        assert report.datasets_merged == ["wheat"]


class TestRemoveBottom:
    """Test remove_bottom maintenance helper."""

    def test_remove_bottom_20_percent(self, native_project):
        """remove_bottom(0.2) removes the worst 20% of predictions."""
        x, y, original = _publish(native_project, Ridge())
        with WorkspaceStore(native_project) as store:
            preds = Predictions(store=store)
            before = store.query_predictions()
            validation = before.filter(pl.col("partition") == "val")
            assert len(validation) == 7  # Five folds and two averages.
            result = preds.remove_bottom(0.2, metric="val_score")

            assert result["removed"] == 1
            assert result["remaining"] == 6
            errors = []
            for train, val in KFold(5).split(x[:25]):
                points = Ridge().fit(x[train], y[train]).predict(x[val])
                errors.append(float(np.sqrt(np.mean((points - y[val]) ** 2))))
            assert result["threshold_score"] == pytest.approx(max(errors), abs=1e-6)

            # Verify the store has the other rows
            after = store.query_predictions()
            assert len(after) == len(original) - 1
            (gone,) = set(before["prediction_id"]) - set(after["prediction_id"])
            assert before.filter(pl.col("prediction_id") == gone)["fold_id"].item() == str(int(np.argmax(errors)))
            assert store.get_prediction(gone) is None

    def test_delete_prediction(self, native_project):
        """delete_prediction removes one row and leaves the scores of its chain."""
        _, _, original = _publish(native_project, Ridge())
        with WorkspaceStore(native_project) as store:
            before = store.query_chain_summaries().to_dicts()
            assert store.delete_prediction(original[0]["id"]) is True
            assert store.delete_prediction(original[0]["id"]) is False
            assert store.delete_prediction("missing") is False
            assert set(store.query_predictions()["prediction_id"]) == {row["id"] for row in original[1:]}
            (row,) = store.query_chain_summaries().to_dicts()
        assert (row["cv_val_score"], row["final_test_score"]) == (before[0]["cv_val_score"], before[0]["final_test_score"])
        with WorkspaceStore.open_readonly(native_project) as store, pytest.raises(PermissionError):
            store.delete_prediction(original[1]["id"])


class TestRemoveDataset:
    """Test remove_dataset maintenance helper."""

    def test_remove_dataset(self, native_project):
        """remove_dataset removes all predictions for a dataset."""
        _, _, wheat = _publish(native_project, Ridge())
        _, _, corn = _publish(native_project, Lasso(0.1), name="corn")
        with WorkspaceStore(native_project) as store:
            preds = Predictions(store=store)

            # Verify both datasets exist
            assert len(store.query_predictions()) == len(wheat) + len(corn)

            result = preds.remove_dataset("wheat")
            assert result["predictions_removed"] == len(wheat)
            assert result["parquet_deleted"] is True

            # Verify only corn remains
            df_after = store.query_predictions()
            assert set(df_after["prediction_id"]) == {row["id"] for row in corn}
            assert all(row == "corn" for row in df_after["dataset_name"].to_list())

    def test_remove_dataset_dry_run(self, native_project):
        """remove_dataset dry_run reports without deleting."""
        _, _, wheat = _publish(native_project, Ridge())
        with WorkspaceStore(native_project) as store:
            result = Predictions(store=store).remove_dataset("wheat", dry_run=True)
            assert result["predictions_removed"] == len(wheat)
            assert result["parquet_deleted"] is True

            # Verify nothing was deleted
            assert len(store.query_predictions()) == len(wheat)


class TestRemoveRun:
    """Test remove_run maintenance helper."""

    def test_remove_run(self, native_project):
        """remove_run removes a run and all its descendants."""
        _publish(native_project, Ridge())
        with WorkspaceStore(native_project) as store:
            preds = Predictions(store=store)
            (run_id,) = store.list_runs()["run_id"]
            result = preds.remove_run(run_id)
            assert result["rows_removed"] > 0

            # Verify predictions are gone
            assert len(store.query_predictions()) == 0
            assert preds.remove_run(run_id) == {"rows_removed": 0}


class TestStoreStats:
    """Test store_stats() helper."""

    def test_store_stats(self, native_project):
        """store_stats() returns combined SQLite + Parquet stats."""
        _, _, original = _publish(native_project, Ridge())
        with WorkspaceStore(native_project) as store:
            stats = Predictions(store=store).store_stats()

        assert stats["db_file_bytes"] > 0
        assert stats["tables"]["predictions"] == len(original)
        assert stats["tables"]["runs"] == 1
        assert stats["arrays"]["total_rows"] == len(original)
        assert stats["arrays"]["datasets"]["wheat"]["rows"] == len(original)


class TestQuerySQL:
    """Test query() method."""

    def test_query_sql(self, native_project):
        """query() runs arbitrary SQL and returns Polars DataFrame."""
        _, _, original = _publish(native_project, Ridge())
        with WorkspaceStore(native_project) as store:
            preds = Predictions(store=store)
            result = preds.query("SELECT COUNT(*) AS cnt FROM predictions")
            assert isinstance(result, pl.DataFrame)
            assert result["cnt"][0] == len(original)

            # More complex query
            result2 = preds.query("SELECT dataset_name, COUNT(*) AS n FROM predictions GROUP BY dataset_name")
            assert len(result2) == 1
            assert result2["n"][0] == len(original)


class TestContextManager:
    """Test context manager protocol."""

    def test_context_manager(self, native_project, tmp_path, monkeypatch):
        _, _, original = _publish(native_project, Ridge(), retain=True)
        before = _snapshot(native_project)
        actual_open = WorkspaceStore.open_readonly
        opened = []

        def observe(cls, path):
            store = actual_open(path)
            opened.append(store)
            return store

        def forbid_hydration(*args, **kwargs):
            pytest.fail("Reading predictions hydrated retained fitted state")

        monkeypatch.setattr(WorkspaceStore, "open_readonly", classmethod(observe))
        monkeypatch.setattr("joblib.load", forbid_hydration)
        with Predictions(native_project) as preds:
            assert preds.num_predictions == len(original)
            assert len(opened) == 1
            with pytest.raises(RuntimeError, match="workspace is closed"):
                opened[0].query_chain_summaries()
        assert _snapshot(native_project) == before
        native_project.rename(tmp_path / "moved")
        assert {row["id"] for row in preds.to_dicts()} == {row["id"] for row in original}

    def test_context_manager_no_store(self):
        """Context manager works in memory-only mode too."""
        with Predictions() as p:
            p.add_prediction(
                dataset_name="wheat",
                model_name="PLS",
                fold_id=0,
                partition="val",
                metric="rmse",
                task_type="regression",
            )
            assert p.num_predictions == 1
        # No crash — close is a no-op when no store
