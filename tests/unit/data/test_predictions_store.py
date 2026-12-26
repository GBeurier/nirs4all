"""Tests for store-backed Predictions facade.

Verifies that the Predictions class correctly integrates with WorkspaceStore
for ranking, filtering, and array round-trip operations.
"""

from __future__ import annotations

import sqlite3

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

    @pytest.mark.parametrize("operation", ["directory", "metadata"])
    def test_reads_leave_pending_workspace_maintenance_to_writers(self, native_project, operation):
        """A read may not reconcile the store."""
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
        else:
            rows = Predictions.from_file(root / "catalog.sqlite", load_arrays=False).filter_predictions()
            assert len(rows) == len(original)
            assert all(row.get("y_pred") is None or len(row["y_pred"]) == 0 for row in rows)
        assert _snapshot(root) == before

    def test_missing_workspace_cannot_masquerade_as_empty_history(self, tmp_path):
        missing = tmp_path / "missing"
        with pytest.raises(FileNotFoundError):
            Predictions.from_workspace(missing)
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


def test_reading_predictions_one_by_one_opens_their_run_once(native_project, monkeypatch):
    """The arrays of the last run stay in memory, equal to a fresh read and apart from what the caller changes."""
    import nirs4all_core

    _publish(native_project, Ridge())
    opened = []
    plain = nirs4all_core.open_workspace_experiment
    monkeypatch.setattr(nirs4all_core, "open_workspace_experiment", lambda *a, **k: (opened.append(a[1]), plain(*a, **k))[1])
    with WorkspaceStore(native_project) as store:
        ids = store.query_predictions()["prediction_id"].to_list()
        opened.clear()
        rows = [store.get_prediction(key, load_arrays=True) for key in ids]
        assert len(ids) > 2 and len(opened) == 1
        rows[0]["sample_metadata"]["physical_sample_id"].clear()
        rows[0]["y_pred"][:] = -1.0
        kept = [store.get_prediction(key, load_arrays=True) for key in ids]
        store._reopen()
        fresh = [store.get_prediction(key, load_arrays=True) for key in ids]
    for one, other in zip(kept, fresh, strict=True):
        np.testing.assert_array_equal(one["y_pred"], other["y_pred"])
        assert one["sample_metadata"] == other["sample_metadata"]


def test_lists_count_samples_without_reading_their_values(native_project):
    _publish(native_project, Ridge())
    with WorkspaceStore(native_project) as store:
        listed = store.query_predictions()
        blocks = [block for run in store._listed.values() for block in run.values()]
        assert blocks and not any({"y_pred", "y_true", "sample_ids"} & block.keys() for block in blocks)
        sizes = [store.get_prediction(key, load_arrays=True)["y_pred"].shape[0] for key in listed["prediction_id"]]
    assert listed["n_samples"].to_list() == sizes and all(sizes)


def test_a_run_of_a_later_version_is_named_and_the_others_stay_listed(native_project):
    _publish(native_project, Ridge())
    _publish(native_project, Lasso())
    with WorkspaceStore(native_project) as store:
        first, later = store._runs()
        rows = store.query_predictions(run_id=first)
    with sqlite3.connect(native_project / "catalog.sqlite") as catalog:
        catalog.execute(
            "UPDATE entries SET metadata=json_set(metadata,'$.profile','nirs4all.experiment.v3') WHERE kind='run' AND id=?", [later],
        )
    catalog.close()
    with pytest.warns(UserWarning, match=f"{later}.*nirs4all.experiment.v3"), WorkspaceStore(native_project) as store:
        assert list(store._runs()) == [first]
        assert store.query_predictions().equals(rows)
        assert store.query_chain_summaries().height == 1


def test_both_lists_read_each_run_once(native_project, monkeypatch):
    import nirs4all_core

    for model in (Ridge(), Lasso(), ElasticNet()):
        _publish(native_project, model)
    asked = []
    plain = nirs4all_core.native_workspace
    monkeypatch.setattr(nirs4all_core, "native_workspace", lambda *a, **k: (asked.append((a[1], k.get("run_id"))), plain(*a, **k))[1])
    with WorkspaceStore(native_project) as store:
        runs = list(store._runs())
        predictions, summaries = store.query_predictions(), store.query_chain_summaries()
        assert sorted(run for name, run in asked if name.startswith("query")) == [[run] for run in sorted(runs)] and len(runs) == 3
        assert set(predictions["run_id"]) == set(summaries["run_id"]) == set(runs)
        for run_id in runs:
            (owner,) = store._project.score_summaries(run_id)
            assert summaries.filter(pl.col("run_id") == run_id)["cv_val_score"].to_list() == [owner["cv_scores"]["val"][owner["metric"]]]
            assert store.query_predictions(run_id=run_id).equals(predictions.filter(pl.col("run_id") == run_id))
