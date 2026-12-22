"""Tests for the v_chain_summary VIEW and WorkspaceStore methods.

Covers:
- VIEW creation and idempotency
- Correct chain summary population (CV averages, final scores)
- Metric-aware ranking (ascending for error metrics, descending for score metrics)
- Drill-down from chain summary to partition/fold predictions
- Array store retrieval
- Deletion cascade: VIEW reflects removal immediately
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from nirs4all_core import native_workspace, open_workspace
from sklearn.base import clone
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.core.metrics import infer_ascending as _infer_metric_ascending
from nirs4all.data.dataset import SpectroDataset
from nirs4all.pipeline.storage.workspace_store import WorkspaceStore

# =========================================================================
# Helpers
# =========================================================================

def _make_store(tmp_path: Path) -> WorkspaceStore:
    """Create a WorkspaceStore rooted at *tmp_path*."""
    return WorkspaceStore(tmp_path / "workspace")

def _populate_store(store: WorkspaceStore, *, n_folds: int = 3) -> dict:
    """Populate a store with a run containing multiple folds and partitions.

    Creates:
    - 1 run, 1 pipeline, 1 chain
    - n_folds predictions for partition "val"
    - n_folds predictions for partition "test"
    - Arrays for each prediction

    Returns dict with all IDs.
    """
    run_id = store.begin_run("test_run", config={"metric": "rmse"}, datasets=[{"name": "wheat"}])
    pipeline_id = store.begin_pipeline(
        run_id=run_id,
        name="0001_pls",
        expanded_config=[{"step": "SNV"}, {"model": "PLSRegression"}],
        generator_choices=[],
        dataset_name="wheat",
        dataset_hash="abc123",
    )
    chain_id = store.save_chain(
        pipeline_id=pipeline_id,
        steps=[
            {"step_idx": 0, "operator_class": "SNV", "params": {}, "artifact_id": None, "stateless": True},
            {"step_idx": 1, "operator_class": "PLSRegression", "params": {"n_components": 10}, "artifact_id": None, "stateless": False},
        ],
        model_step_idx=1,
        model_class="sklearn.cross_decomposition.PLSRegression",
        preprocessings="SNV",
        fold_strategy="per_fold",
        fold_artifacts={},
        shared_artifacts={},
        branch_path=None,
        source_index=None,
    )

    prediction_ids = []
    for partition in ("val", "test"):
        for fold_idx in range(n_folds):
            # Deterministic scores for testing
            val_score = 0.10 + fold_idx * 0.02
            test_score = 0.12 + fold_idx * 0.03
            train_score = 0.05 + fold_idx * 0.01

            pred_id = store.save_prediction(
                pipeline_id=pipeline_id,
                chain_id=chain_id,
                dataset_name="wheat",
                model_name="PLSRegression",
                model_class="sklearn.cross_decomposition.PLSRegression",
                fold_id=f"fold_{fold_idx}",
                partition=partition,
                val_score=val_score,
                test_score=test_score,
                train_score=train_score,
                metric="rmse",
                task_type="regression",
                n_samples=100,
                n_features=200,
                scores={"val": {"rmse": val_score}, "test": {"rmse": test_score}},
                best_params={"n_components": 10},
                branch_id=None,
                branch_name=None,
                exclusion_count=0,
                exclusion_rate=0.0,
                preprocessings="SNV",
            )
            prediction_ids.append(pred_id)

            # Save arrays
            rng = np.random.default_rng(fold_idx)
            y_true = rng.standard_normal(100)
            y_pred = y_true + rng.standard_normal(100) * 0.1
            store.array_store.save_batch([{
                "prediction_id": pred_id,
                "dataset_name": "wheat",
                "model_name": "PLSRegression",
                "fold_id": f"fold_{fold_idx}",
                "partition": partition,
                "metric": "rmse",
                "val_score": val_score,
                "task_type": "regression",
                "y_true": y_true,
                "y_pred": y_pred,
            }])

    # Update chain summary (normally done by executor after flush)
    store.update_chain_summary(chain_id)

    store.complete_pipeline(pipeline_id, best_val=0.10, best_test=0.12, metric="rmse", duration_ms=1000)
    store.complete_run(run_id, summary={"total_pipelines": 1})

    return {
        "run_id": run_id,
        "pipeline_id": pipeline_id,
        "chain_id": chain_id,
        "prediction_ids": prediction_ids,
    }

def _populate_multi_model_store(store: WorkspaceStore) -> dict:
    """Populate a store with multiple chains (models) for ranking tests.

    Creates 1 run, 1 pipeline, 3 chains with different model classes
    and varying scores.
    """
    run_id = store.begin_run("multi_run", config={"metric": "rmse"}, datasets=[{"name": "corn"}])
    pipeline_id = store.begin_pipeline(
        run_id=run_id,
        name="0001_multi",
        expanded_config=[],
        generator_choices=[],
        dataset_name="corn",
        dataset_hash="def456",
    )

    chains = []
    models = [
        ("PLSRegression", "sklearn.cross_decomposition.PLSRegression", 0.08),
        ("RandomForest", "sklearn.ensemble.RandomForestRegressor", 0.15),
        ("SVR", "sklearn.svm.SVR", 0.12),
    ]

    for model_name, model_class, base_score in models:
        chain_id = store.save_chain(
            pipeline_id=pipeline_id,
            steps=[{"step_idx": 0, "operator_class": model_name, "params": {}, "artifact_id": None, "stateless": False}],
            model_step_idx=0,
            model_class=model_class,
            preprocessings="",
            fold_strategy="per_fold",
            fold_artifacts={},
            shared_artifacts={},
        )

        # Create predictions for val partition
        for fold_idx in range(2):
            store.save_prediction(
                pipeline_id=pipeline_id,
                chain_id=chain_id,
                dataset_name="corn",
                model_name=model_name,
                model_class=model_class,
                fold_id=f"fold_{fold_idx}",
                partition="val",
                val_score=base_score + fold_idx * 0.01,
                test_score=base_score + 0.02 + fold_idx * 0.01,
                train_score=base_score - 0.02,
                metric="rmse",
                task_type="regression",
                n_samples=50,
                n_features=100,
                scores={},
                best_params={},
                branch_id=None,
                branch_name=None,
                exclusion_count=0,
                exclusion_rate=0.0,
            )

        # Update chain summary
        store.update_chain_summary(chain_id)
        chains.append({"chain_id": chain_id, "model_name": model_name, "base_score": base_score})

    store.complete_pipeline(pipeline_id, best_val=0.08, best_test=0.10, metric="rmse", duration_ms=2000)
    store.complete_run(run_id, summary={"total_pipelines": 1})

    return {
        "run_id": run_id,
        "pipeline_id": pipeline_id,
        "chains": chains,
    }

# =========================================================================
# VIEW creation and schema
# =========================================================================

class TestViewCreation:
    """Verify the v_chain_summary VIEW is created correctly."""

    def test_view_exists_after_schema_creation(self, tmp_path):
        """VIEW is created as part of schema initialization."""
        store = _make_store(tmp_path)
        conn = store._ensure_open()
        result = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='view' AND name='v_chain_summary'"
        ).fetchone()
        assert result is not None
        store.close()

    def test_view_creation_idempotent(self, tmp_path):
        """Creating the store twice does not error (IF NOT EXISTS)."""
        store1 = _make_store(tmp_path)
        store1.close()
        store2 = WorkspaceStore(tmp_path / "workspace")
        conn = store2._ensure_open()
        result = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='view' AND name='v_chain_summary'"
        ).fetchone()
        assert result is not None
        store2.close()

    def test_view_empty_when_no_data(self, tmp_path):
        """VIEW returns empty result when no predictions exist."""
        store = _make_store(tmp_path)
        df = store.query_aggregated_predictions()
        assert len(df) == 0
        store.close()

    def test_view_excludes_chains_without_prediction_rows(self, tmp_path):
        """Chain summaries without predictions must stay hidden from aggregated results."""
        store = _make_store(tmp_path)
        ids = _populate_store(store)

        empty_chain_id = store.save_chain(
            pipeline_id=ids["pipeline_id"],
            steps=[
                {"step_idx": 0, "operator_class": "SNV", "params": {}, "artifact_id": None, "stateless": True},
                {"step_idx": 1, "operator_class": "Ridge", "params": {"alpha": 1.0}, "artifact_id": None, "stateless": False},
            ],
            model_step_idx=1,
            model_class="sklearn.linear_model.Ridge",
            preprocessings="SNV",
            fold_strategy="per_fold",
            fold_artifacts={},
            shared_artifacts={},
            branch_path=None,
            source_index=None,
        )

        df = store.query_aggregated_predictions()

        assert len(df) == 1
        assert df["chain_id"].to_list() == [ids["chain_id"]]
        assert empty_chain_id not in df["chain_id"].to_list()

        store.close()

    def test_fetch_pl_handles_late_non_null_column_types(self, tmp_path):
        """Late non-null values must not break row-oriented Polars inference.

        Regression test for chain-summary views where ``final_agg_*`` columns
        stay NULL for the first 100+ rows and only later introduce floats/JSON.
        """
        store = _make_store(tmp_path)
        conn = store._ensure_open()
        conn.execute("""
            CREATE TABLE late_values (
                row_idx INTEGER PRIMARY KEY,
                final_agg_test_score REAL,
                final_agg_scores TEXT
            )
        """)
        conn.executemany(
            "INSERT INTO late_values(row_idx, final_agg_test_score, final_agg_scores) VALUES (?, ?, ?)",
            [(idx, None, None) for idx in range(1, 102)]
            + [(102, 46.16182423540343, '{"test":{"rmse":46.161824}}')],
        )

        df = store._fetch_pl(
            "SELECT row_idx, final_agg_test_score, final_agg_scores FROM late_values ORDER BY row_idx"
        )

        assert df.shape == (102, 3)
        assert df["final_agg_test_score"].null_count() == 101
        assert df.row(df.height - 1, named=True)["final_agg_test_score"] == pytest.approx(46.16182423540343)
        assert df.row(df.height - 1, named=True)["final_agg_scores"] == '{"test":{"rmse":46.161824}}'
        store.close()

# =========================================================================
# Chain summary correctness
# =========================================================================

class TestAggregation:
    """Verify chain summary contains correct data."""

    def test_one_row_per_chain(self, tmp_path):
        """VIEW returns one row per chain."""
        store = _make_store(tmp_path)
        ids = _populate_store(store, n_folds=3)
        df = store.query_aggregated_predictions()
        assert len(df) == 1  # One chain
        store.close()

    def test_cv_fold_count(self, tmp_path):
        """cv_fold_count reflects number of distinct CV folds."""
        store = _make_store(tmp_path)
        ids = _populate_store(store, n_folds=4)
        df = store.query_aggregated_predictions()
        row = df.row(0, named=True)
        assert row["cv_fold_count"] == 4
        store.close()

    def test_cv_val_score_average(self, tmp_path):
        """cv_val_score is the average of val_score across CV folds."""
        store = _make_store(tmp_path)
        ids = _populate_store(store, n_folds=3)
        df = store.query_aggregated_predictions()
        row = df.row(0, named=True)

        # val_score values: 0.10, 0.12, 0.14 (for val partition)
        # and 0.10, 0.12, 0.14 (for test partition)
        # CV averages are computed from ALL predictions (val + test partitions)
        val_scores = [0.10, 0.12, 0.14, 0.10, 0.12, 0.14]
        assert row["cv_val_score"] == pytest.approx(sum(val_scores) / len(val_scores))
        store.close()

    def test_cv_test_score_average(self, native_chain):
        """Keep mean fold test loss distinct from the test ensemble losses."""
        path, run_id, chain_id, ids, x, y, splitter = native_chain
        test_x, test_y = x[21:], y[21:]
        predictions = []
        validation_scores = []
        for fit, validation in splitter.split(x[:21]):
            model = Ridge(alpha=2.0).fit(x[fit], y[fit])
            validation_scores.append(np.sqrt(np.mean((model.predict(x[validation]).astype(float) - y[validation]) ** 2)))
            predictions.append(model.predict(test_x).astype(float))
        assert min(validation_scores) > 0 and np.ptp(validation_scores) > 0.1
        test_scores = np.sqrt(np.mean((np.array(predictions) - test_y) ** 2, axis=1))
        expected = {"avg": np.mean(predictions, axis=0), "w_avg": np.average(predictions, axis=0, weights=1 / np.array(validation_scores))}
        assert np.max(np.abs(expected["avg"] - expected["w_avg"])) > 1e-2

        with WorkspaceStore.open_readonly(path) as store:
            (summary,) = store.query_aggregated_predictions(chain_id=chain_id).to_dicts()
            assert summary["cv_test_score"] == pytest.approx(np.mean(test_scores), abs=1e-6)
            cv_scores = json.loads(summary["cv_scores"])
            assert cv_scores["test"]["rmse"] == summary["cv_test_score"]
            assert cv_scores["val"]["rmse"] == pytest.approx(np.mean(validation_scores), abs=1e-6)
            assert summary["prediction_id"] == ids["val", "avg"]
            assert summary["point_prediction"]["partition"] == "val" and summary["point_prediction"]["fold_id"] == "avg"
            with open_workspace(path) as workspace:
                native_rows = workspace.query_predictions(run_id)
            for fold_id, values in expected.items():
                prediction_id = ids["test", fold_id]
                record = store.get_prediction(prediction_id, load_arrays=True)
                assert record is not None
                stored, = [row for row in native_rows if (row["partition"], row["fold_id"]) == ("test", fold_id)]
                assert record["sample_ids"] == stored["sample_ids"]
                indices = np.asarray(record["sample_indices"])
                np.testing.assert_array_equal(np.sort(indices), np.arange(21, 28))
                np.testing.assert_array_equal(np.ravel(record["y_true"]), y[indices])
                np.testing.assert_allclose(np.ravel(record["y_pred"]), values[indices - 21], rtol=0, atol=1e-6)
                score = np.sqrt(np.mean((values - test_y) ** 2))
                assert stored["test_score"] == pytest.approx(score, abs=1e-6)

    def test_chain_metadata(self, tmp_path):
        """VIEW includes chain metadata columns."""
        store = _make_store(tmp_path)
        ids = _populate_store(store, n_folds=2)
        df = store.query_aggregated_predictions()
        row = df.row(0, named=True)
        assert row["model_class"] == "sklearn.cross_decomposition.PLSRegression"
        assert row["preprocessings"] == "SNV"
        assert row["model_name"] == "PLSRegression"
        assert row["metric"] == "rmse"
        assert row["dataset_name"] == "wheat"
        assert row["run_id"] == ids["run_id"]
        assert row["pipeline_id"] == ids["pipeline_id"]
        assert row["chain_id"] == ids["chain_id"]
        store.close()

    def test_multiple_chains_produce_multiple_rows(self, native_ranked_chains):
        """One aggregate belongs to each measured native chain."""
        path, entries = native_ranked_chains
        with WorkspaceStore.open_readonly(path) as store:
            aggregates = store.query_aggregated_predictions(dataset_name="corn").to_dicts()
        assert len(aggregates) == 3
        assert {(row["chain_id"], row["prediction_id"]) for row in aggregates} == {
            (entry["chain_id"], entry["oof_id"]) for entry in entries if entry["dataset"] == "corn"
        }

    def test_cv_scores_json(self, tmp_path):
        """cv_scores contains averaged multi-metric JSON."""
        store = _make_store(tmp_path)
        ids = _populate_store(store, n_folds=3)
        df = store.query_aggregated_predictions()
        row = df.row(0, named=True)
        cv_scores = row.get("cv_scores")
        # cv_scores should be a dict (or JSON string)
        import json
        if isinstance(cv_scores, str):
            cv_scores = json.loads(cv_scores)
        assert isinstance(cv_scores, dict)
        # Should have "val" and "test" partitions
        assert "val" in cv_scores or "test" in cv_scores
        store.close()

    def test_best_params_on_chain(self, tmp_path):
        """best_params is stored on the chain summary."""
        store = _make_store(tmp_path)
        ids = _populate_store(store, n_folds=2)
        df = store.query_aggregated_predictions()
        row = df.row(0, named=True)
        best_params = row.get("best_params")
        import json
        if isinstance(best_params, str):
            best_params = json.loads(best_params)
        assert best_params == {"n_components": 10}
        store.close()

    def test_best_params_uses_first_prediction_not_lexical_min(self, tmp_path):
        """Chain summaries keep the earliest prediction params deterministically."""
        store = _make_store(tmp_path)
        run_id = store.begin_run("test_run", config={"metric": "rmse"}, datasets=[{"name": "wheat"}])
        pipeline_id = store.begin_pipeline(
            run_id=run_id,
            name="0001_pls",
            expanded_config=[],
            generator_choices=[],
            dataset_name="wheat",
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

        store.save_prediction(
            pipeline_id=pipeline_id,
            chain_id=chain_id,
            dataset_name="wheat",
            model_name="PLSRegression",
            model_class="sklearn.cross_decomposition.PLSRegression",
            fold_id="fold_0",
            partition="val",
            val_score=0.10,
            test_score=0.12,
            train_score=0.08,
            metric="rmse",
            task_type="regression",
            n_samples=100,
            n_features=200,
            scores={"val": {"rmse": 0.10}},
            best_params={"alpha": 2},
            branch_id=None,
            branch_name=None,
            exclusion_count=0,
            exclusion_rate=0.0,
            prediction_id="pred_0001",
        )
        store.save_prediction(
            pipeline_id=pipeline_id,
            chain_id=chain_id,
            dataset_name="wheat",
            model_name="PLSRegression",
            model_class="sklearn.cross_decomposition.PLSRegression",
            fold_id="fold_1",
            partition="val",
            val_score=0.11,
            test_score=0.13,
            train_score=0.09,
            metric="rmse",
            task_type="regression",
            n_samples=100,
            n_features=200,
            scores={"val": {"rmse": 0.11}},
            best_params={"alpha": 10},
            branch_id=None,
            branch_name=None,
            exclusion_count=0,
            exclusion_rate=0.0,
            prediction_id="pred_0002",
        )

        store.update_chain_summary(chain_id)
        row = store.get_chain(chain_id)
        assert row is not None

        import json
        best_params = row.get("best_params")
        if isinstance(best_params, str):
            best_params = json.loads(best_params)
        assert best_params == {"alpha": 2}

        store.close()

# =========================================================================
# Filtering
# =========================================================================

class TestFiltering:
    """Verify query filters work correctly."""

    def test_filter_by_run_id(self, native_ranked_chains):
        """Run filters address the exact persisted output."""
        path, entries = native_ranked_chains
        expected, = [row for row in entries if row["dataset"] == "corn" and row["name"] == "LinearRegression"]
        with WorkspaceStore.open_readonly(path) as store:
            (row,) = store.query_aggregated_predictions(run_id=expected["run_id"]).to_dicts()
        assert (row["run_id"], row["chain_id"], row["prediction_id"]) == (expected["run_id"], expected["chain_id"], expected["oof_id"])

    def test_filter_by_nonexistent_run_id(self, native_chain):
        path, *_ = native_chain
        with WorkspaceStore.open_readonly(path) as store:
            assert store.query_aggregated_predictions(run_id="nonexistent").is_empty()

    def test_filter_by_chain_id(self, native_ranked_chains):
        path, entries = native_ranked_chains
        expected = entries[1]
        with WorkspaceStore.open_readonly(path) as store:
            (row,) = store.query_aggregated_predictions(chain_id=expected["chain_id"]).to_dicts()
            assert store.query_aggregated_predictions(chain_id="nonexistent").is_empty()
        assert row["chain_id"] == expected["chain_id"] and row["prediction_id"] == expected["oof_id"]

    def test_filter_by_model_class(self, native_ranked_chains):
        path, entries = native_ranked_chains
        expected, = [row for row in entries if row["name"] == "LinearRegression"]
        with WorkspaceStore.open_readonly(path) as store:
            (row,) = store.query_aggregated_predictions(model_class=expected["model_class"]).to_dicts()
        assert row["model_name"] == expected["name"]
        assert row["chain_id"] == expected["chain_id"] and row["prediction_id"] == expected["oof_id"]

    def test_filter_by_dataset_name(self, native_ranked_chains):
        path, entries = native_ranked_chains
        with WorkspaceStore.open_readonly(path) as store:
            rows = store.query_aggregated_predictions(dataset_name="corn").to_dicts()
            assert store.query_aggregated_predictions(dataset_name="other").is_empty()
        assert {row["chain_id"] for row in rows} == {entry["chain_id"] for entry in entries if entry["dataset"] == "corn"}

    def test_filter_by_metric(self, native_chain):
        path, _, chain_id, ids, *_ = native_chain
        with WorkspaceStore.open_readonly(path) as store:
            (row,) = store.query_aggregated_predictions(metric="rmse").to_dicts()
            assert store.query_aggregated_predictions(metric="r2").is_empty()
        assert row["metric"] == "rmse"
        assert (row["chain_id"], row["prediction_id"]) == (chain_id, ids["val", "avg"])


# =========================================================================
# Metric-aware ranking
# =========================================================================

class TestMetricAwareRanking:
    """Verify metric-direction-aware ranking."""

    def test_infer_ascending_rmse(self):
        """RMSE is lower-is-better (ascending=True)."""
        assert _infer_metric_ascending("rmse") is True
        assert _infer_metric_ascending("RMSE") is True

    def test_infer_ascending_r2(self):
        """R² is higher-is-better (ascending=False)."""
        assert _infer_metric_ascending("r2") is False
        assert _infer_metric_ascending("R2") is False

    def test_infer_ascending_accuracy(self):
        """Accuracy is higher-is-better."""
        assert _infer_metric_ascending("accuracy") is False

    def test_infer_ascending_mae(self):
        """MAE is lower-is-better."""
        assert _infer_metric_ascending("mae") is True

    def test_top_aggregated_rmse_ascending(self, native_ranked_chains):
        path, entries = native_ranked_chains
        linear, ridge = entries[:2]
        expected_order = sorted((entry for entry in entries if entry["dataset"] == "corn"), key=lambda entry: entry["pooled"])
        assert linear["pooled"] < ridge["pooled"] and linear["fold_mean"] > ridge["fold_mean"]
        with WorkspaceStore.open_readonly(path) as store:
            ordered = store.query_top_aggregated_predictions(metric="rmse", dataset_name="corn").to_dicts()
            for column in ("avg_test_score", "final_test_score"):
                with pytest.raises(ValueError, match="requires a CV validation score"):
                    store.query_top_aggregated_predictions(metric="rmse", score_column=column, dataset_name="corn")
        assert [row["chain_id"] for row in ordered] == [item["chain_id"] for item in expected_order]
        for row, expected in zip(ordered, expected_order, strict=True):
            assert row["selection_val_score"] == pytest.approx(expected["pooled"], abs=1e-6)
            assert row["cv_val_score"] == row["avg_val_score"] == pytest.approx(expected["fold_mean"], abs=1e-6)
            assert row["prediction_id"] == expected["oof_id"]
            assert row["point_prediction"]["partition"] == "val"
            assert row["point_prediction"]["fold_id"] == "avg"

    def test_top_aggregated_n_limit(self, native_ranked_chains):
        path, entries = native_ranked_chains
        expected_order = sorted((entry for entry in entries if entry["dataset"] == "corn"), key=lambda entry: entry["pooled"])
        with WorkspaceStore.open_readonly(path) as store:
            for offset, expected in enumerate(expected_order):
                (row,) = store.query_top_aggregated_predictions(metric="rmse", dataset_name="corn", n=1, offset=offset).to_dicts()
                assert (row["chain_id"], row["prediction_id"]) == (expected["chain_id"], expected["oof_id"])
            assert store.query_top_aggregated_predictions(metric="rmse", dataset_name="corn", n=1, offset=len(expected_order)).is_empty()

    def test_top_aggregated_with_filter(self, native_ranked_chains):
        path, entries = native_ranked_chains
        expected, = [entry for entry in entries if entry["dataset"] == "wheat"]
        with WorkspaceStore.open_readonly(path) as store:
            with pytest.raises(ValueError, match="requires one dataset"):
                store.query_top_aggregated_predictions(metric="rmse")
            (row,) = store.query_top_aggregated_predictions(metric="rmse", dataset_name="wheat").to_dicts()
        assert (row["chain_id"], row["prediction_id"]) == (expected["chain_id"], expected["oof_id"])


# =========================================================================
# Drill-down: chain → partition → fold → arrays
# =========================================================================

@pytest.fixture(scope="module")
def native_ranked_chains(tmp_path_factory):
    path = tmp_path_factory.mktemp("aggregate-ranking") / "project"
    rng = np.random.default_rng(45)
    x = rng.normal(size=(28, 4)).astype(np.float32)
    y = (x[:, 0] + x[:, 1] ** 2 + rng.normal(0, 0.1, len(x))).astype(np.float32)
    y[14:21] *= 3
    entries = []
    for name, model in (("corn", LinearRegression()), ("corn", Ridge(alpha=15)), ("corn", Ridge(alpha=1)), ("wheat", Ridge(alpha=1))):
        dataset = SpectroDataset(name)
        dataset.set_task_type("regression")
        dataset.add_samples(x[:21], indexes={"partition": "train"})
        dataset.add_samples(x[21:], indexes={"partition": "test"})
        dataset.add_targets(y)
        splitter = KFold(3)
        errors = []
        for train, validation in splitter.split(x[:21]):
            prediction = clone(model).fit(x[train], y[train]).predict(x[validation])
            errors.append((prediction.astype(float) - y[validation]) ** 2)
        with nirs4all.run(
            [splitter, model], dataset, engine="dag-ml", workspace_path=path,
            save_artifacts=False, save_charts=False, verbose=0,
        ) as result:
            dataset_result, = result.per_dataset.values()
            oof, = result.predictions.filter_predictions(partition="val", fold_id="avg", load_arrays=False)
            entries.append({
                "dataset": name, "run_id": dataset_result["run_id"], "chain_id": oof["chain_id"], "oof_id": oof["id"],
                "name": type(model).__name__, "model_class": f"{type(model).__module__}.{type(model).__name__}",
                "pooled": np.sqrt(np.mean(np.concatenate(errors))), "fold_mean": np.mean(np.sqrt(np.mean(errors, axis=1))),
            })
    assert len({entry["chain_id"] for entry in entries}) == len(entries)
    return path, entries


@pytest.fixture(scope="module")
def native_chain(tmp_path_factory):
    path = tmp_path_factory.mktemp("aggregate-chain") / "project"
    native_workspace(path, "create", project_id="aggregate-chain")
    rng = np.random.default_rng(42)
    x = rng.normal(size=(28, 4)).astype(np.float32)
    y = (4 + x[:, 0] + x[:, 1] ** 2 + rng.normal(0, 0.1, len(x))).astype(np.float32)
    dataset = SpectroDataset("wheat")
    dataset.set_task_type("regression")
    dataset.add_samples(x[:21], indexes={"partition": "train"})
    dataset.add_samples(x[21:], indexes={"partition": "test"})
    dataset.add_targets(y)
    splitter = KFold(3)
    with nirs4all.run(
        [splitter, Ridge(alpha=2.0)], dataset, engine="dag-ml", workspace_path=path,
        save_artifacts=False, save_charts=False, verbose=0,
    ) as result:
        (dataset_result,) = result.per_dataset.values()
        run_id = dataset_result["run_id"]
        ids = {(row["partition"], str(row["fold_id"])): row["id"] for row in result.predictions.to_dicts()}
    with WorkspaceStore.open_readonly(path) as store:
        (summary,) = store.query_chain_summaries(run_id=run_id).to_dicts()
    assert summary["dataset_name"] == "wheat"
    assert summary["cv_fold_count"] == 3
    assert not (path / "store.sqlite").exists()
    return path, run_id, summary["chain_id"], ids, x, y, splitter


class TestDrillDown:
    """Verify drill-down from chain summary to individual predictions."""

    def test_get_chain_predictions_all(self, tmp_path):
        """get_chain_predictions returns all predictions for a chain."""
        store = _make_store(tmp_path)
        ids = _populate_store(store, n_folds=3)
        df = store.get_chain_predictions(ids["chain_id"])
        assert len(df) == 6  # 3 folds × 2 partitions
        store.close()

    def test_get_chain_predictions_by_partition(self, native_chain):
        path, _, chain_id, ids, *_ = native_chain
        with WorkspaceStore.open_readonly(path) as store:
            rows = store.get_chain_predictions(chain_id, partition="val").to_dicts()
        assert {row["prediction_id"] for row in rows} == {
            prediction_id for (partition, _), prediction_id in ids.items() if partition == "val"
        }
        assert len([row for row in rows if row["fold_id"].isdigit()]) == 3
        assert all(row["partition"] == "val" for row in rows)


    def test_get_chain_predictions_by_fold(self, native_chain):
        path, _, chain_id, ids, *_ = native_chain
        with WorkspaceStore.open_readonly(path) as store:
            rows = store.get_chain_predictions(chain_id, fold_id="0").to_dicts()
        assert len(rows) == 3  # Native CV also stores the training measurement.
        assert {row["partition"]: row["prediction_id"] for row in rows} == {
            partition: ids[partition, "0"] for partition in ("train", "val", "test")
        }
        assert all(row["fold_id"] == "0" for row in rows)


    def test_get_chain_predictions_by_partition_and_fold(self, native_chain):
        path, run_id, chain_id, ids, x, y, splitter = native_chain
        fit, validation = list(splitter.split(x[:21]))[1]
        labels = Ridge(alpha=2.0).fit(x[fit], y[fit]).predict(x[validation])
        rmse = float(np.sqrt(np.mean((labels.astype(float) - y[validation]) ** 2)))
        with WorkspaceStore.open_readonly(path) as store:
            (row,) = store.get_chain_predictions(chain_id, partition="val", fold_id="1").to_dicts()
            array = store.get_prediction(row["prediction_id"], load_arrays=True)
        assert row["partition"] == "val"
        assert row["fold_id"] == "1"
        assert row["prediction_id"] == ids["val", "1"]
        assert array is not None
        with open_workspace(path) as workspace:
            (stored,) = [
                p for p in workspace.query_predictions(run_id)
                if (p["partition"], p["fold_id"]) == ("val", "1")
            ]
            report_key = stored["score_links"]["val"]["report"]
            (report,) = [
                candidate for candidate in workspace.experiment(run_id).view["score_set"]["reports"]
                if all(candidate.get(key) == value for key, value in report_key.items())
            ]
        assert report["level"] == "sample"
        assert report["metrics"]["rmse"] == stored["val_score"]
        assert array["sample_ids"] == stored["sample_ids"]
        assert list(array["sample_indices"]) == stored["sample_indices"] == validation.tolist()
        np.testing.assert_array_equal(np.ravel(array["y_true"]), y[validation])
        np.testing.assert_allclose(np.ravel(array["y_pred"]), labels, rtol=0, atol=1e-6)
        assert stored["val_score"] == row["val_score"] == pytest.approx(rmse, abs=1e-6)


    def test_array_store_load_single(self, tmp_path):
        """array_store.load_single returns numpy arrays."""
        store = _make_store(tmp_path)
        ids = _populate_store(store, n_folds=2)
        pred_id = ids["prediction_ids"][0]
        arrays = store.array_store.load_single(pred_id, dataset_name="wheat")
        assert arrays is not None
        assert isinstance(arrays["y_true"], np.ndarray)
        assert isinstance(arrays["y_pred"], np.ndarray)
        assert len(arrays["y_true"]) == 100
        assert len(arrays["y_pred"]) == 100
        store.close()

    def test_array_store_load_single_nonexistent(self, tmp_path):
        """array_store.load_single returns None for nonexistent prediction."""
        store = _make_store(tmp_path)
        result = store.array_store.load_single("nonexistent_id")
        assert result is None
        store.close()

# =========================================================================
# Deletion cascade
# =========================================================================

class TestDeletionCascade:
    """Verify VIEW reflects deletions immediately."""

    def test_delete_run_removes_from_view(self, tmp_path):
        """Deleting a run empties the VIEW for that run."""
        store = _make_store(tmp_path)
        ids = _populate_store(store, n_folds=2)
        # Verify data exists
        df = store.query_aggregated_predictions()
        assert len(df) == 1
        # Delete the run
        store.delete_run(ids["run_id"])
        # VIEW should be empty
        df = store.query_aggregated_predictions()
        assert len(df) == 0
        store.close()

    def test_delete_one_run_preserves_others(self, native_ranked_chains, tmp_path):
        """Retiring one run removes only its summary and OOF evidence."""
        source, entries = native_ranked_chains
        target = tmp_path / "copy"
        native_workspace(source, "backup", destination=str(target), read_only=True)
        project = native_workspace(target, "list", read_only=True)
        removed, *remaining = entries
        with WorkspaceStore.open_readonly(target) as store:
            before = {row["chain_id"]: row for row in store.query_aggregated_predictions().to_dicts()}
        assert len(before) == len(entries)
        receipt = native_workspace(
            target, "remove_run", workspace_id=project["workspace_id"], run_id=removed["run_id"],
            expected_revision=project["revision"],
        )
        assert receipt["revision"] == project["revision"] + 1
        with WorkspaceStore.open_readonly(target) as store:
            after = {row["chain_id"]: row for row in store.query_aggregated_predictions().to_dicts()}
            assert store.query_aggregated_predictions(run_id=removed["run_id"]).is_empty()
            assert store.query_chain_summaries(chain_id=removed["chain_id"]).is_empty()
        assert after == {entry["chain_id"]: before[entry["chain_id"]] for entry in remaining}

    def test_delete_run_clears_chain_summary(self, tmp_path):
        """Deleting a run removes chains and their summary data from the view."""
        store = _make_store(tmp_path)
        ids = _populate_store(store, n_folds=3)

        # Verify summary exists
        df = store.query_aggregated_predictions()
        assert len(df) == 1
        row = df.row(0, named=True)
        assert row["cv_fold_count"] > 0

        # Delete the run
        store.delete_run(ids["run_id"])

        # Chain summary should be gone
        df = store.query_aggregated_predictions()
        assert len(df) == 0
        store.close()


# =========================================================================
# Pagination & count surface (studio boundary: paginated rankings)
# =========================================================================


class TestChainSummaryCountAndPagination:
    """count_chain_summaries + query_top_chains offset/list-filter support."""

    def test_count_empty_store(self, tmp_path):
        store = _make_store(tmp_path)
        assert store.count_chain_summaries() == 0
        store.close()

    def test_count_matches_query(self, native_chain):
        path, run_id, *_ = native_chain
        with WorkspaceStore.open_readonly(path) as store:
            assert store.count_chain_summaries() == len(store.query_chain_summaries()) == 1
            assert store.count_chain_summaries(run_id=run_id) == 1
            assert store.count_chain_summaries(run_id="nonexistent") == 0
            assert store.count_chain_summaries(dataset_name="wheat") == 1


    def test_count_accepts_list_filters(self, native_chain):
        path, run_id, *_ = native_chain
        with WorkspaceStore.open_readonly(path) as store:
            assert store.count_chain_summaries(run_id=[run_id, "other"]) == 1
            assert store.count_chain_summaries(run_id=["other", "another"]) == 0


    def test_top_chains_offset_paginates(self, native_chain):
        path, _, chain_id, *_ = native_chain
        with WorkspaceStore.open_readonly(path) as store:
            (row,) = store.query_top_chains(n=1, offset=0, score_column="cv_val_score").to_dicts()
            assert row["chain_id"] == chain_id
            assert store.query_top_chains(n=1, offset=1, score_column="cv_val_score").is_empty()


    def test_top_chains_accepts_list_filters(self, native_chain):
        path, run_id, chain_id, *_ = native_chain
        with WorkspaceStore.open_readonly(path) as store:
            (row,) = store.query_top_chains(n=5, run_id=[run_id, "other"]).to_dicts()
            assert row["chain_id"] == chain_id
            assert store.query_top_chains(n=5, run_id=["other"]).is_empty()
