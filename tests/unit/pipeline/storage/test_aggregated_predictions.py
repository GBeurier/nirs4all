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
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.core.metrics import infer_ascending as _infer_metric_ascending
from nirs4all.data.dataset import SpectroDataset
from nirs4all.operators.transforms import StandardNormalVariate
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

    def test_one_row_per_chain(self, native_chain):
        """One aggregate attaches the OOF output of exactly one measured chain."""
        path, run_id, chain_id, predictions, *_ = native_chain
        with WorkspaceStore.open_readonly(path) as store:
            (row,) = store.query_aggregated_predictions().to_dicts()
        assert (row["run_id"], row["chain_id"], row["prediction_id"]) == (run_id, chain_id, predictions["val", "avg"])
        assert row["point_prediction"]["partition"] == "val" and row["point_prediction"]["fold_id"] == "avg"

    def test_cv_fold_count(self, tmp_path):
        """Four signed validation folds contribute to the CV count."""
        path = tmp_path / "workspace"
        _, run_id, chain_id, ids, *_ = _publish_native_chain(path, KFold(4))
        with WorkspaceStore.open_readonly(path) as store:
            (row,) = store.query_aggregated_predictions(run_id=run_id).to_dicts()
            folds = store.get_chain_predictions(chain_id, partition="val").to_dicts()
        assert row["cv_fold_count"] == 4
        assert {item["prediction_id"] for item in folds if str(item["fold_id"]).isdigit()} == {ids["val", str(i)] for i in range(4)}

    def test_cv_val_score_average(self, native_chain):
        """The descriptive CV mean uses each measured validation fold once."""
        path, _, chain_id, _, x, y, splitter = native_chain
        losses = []
        for fit, val in splitter.split(x[:21]):
            prediction = Ridge(alpha=2.0).fit(x[fit], y[fit]).predict(x[val])
            losses.append(np.square(prediction.astype(float) - y[val]))
        fold_mean = np.mean(np.sqrt(np.mean(losses, axis=1)))
        pooled = np.sqrt(np.mean(losses))
        assert abs(fold_mean - pooled) > 1e-3
        with WorkspaceStore.open_readonly(path) as store:
            (row,) = store.query_aggregated_predictions(chain_id=chain_id).to_dicts()
        assert row["cv_val_score"] == pytest.approx(fold_mean, abs=1e-6)
        assert row["selection_val_score"] == pytest.approx(pooled, abs=1e-6)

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

    def test_chain_metadata(self, native_pls):
        """The summary retains the actual model, preprocessing and linked identities."""
        path, run_id, chain_id, _ = native_pls
        with WorkspaceStore.open_readonly(path) as store:
            (row,) = store.query_aggregated_predictions().to_dicts()
            (pipeline,) = store.list_pipelines(run_id=run_id).to_dicts()
        assert row["model_class"] == f"{PLSRegression.__module__}.{PLSRegression.__name__}"
        assert row["preprocessings"] == "StandardNormalVariate"
        assert row["model_name"] == "PLSRegression"
        assert row["metric"] == "rmse"
        assert row["dataset_name"] == "wheat"
        assert row["run_id"] == pipeline["run_id"] == run_id
        assert row["pipeline_id"] == pipeline["pipeline_id"]
        assert row["chain_id"] == chain_id

    def test_multiple_chains_produce_multiple_rows(self, native_ranked_chains):
        """One aggregate belongs to each measured native chain."""
        path, entries = native_ranked_chains
        with WorkspaceStore.open_readonly(path) as store:
            aggregates = store.query_aggregated_predictions(dataset_name="corn").to_dicts()
        assert len(aggregates) == 3
        assert {(row["chain_id"], row["prediction_id"]) for row in aggregates} == {
            (entry["chain_id"], entry["oof_id"]) for entry in entries if entry["dataset"] == "corn"
        }

    def test_cv_scores_json(self, native_chain):
        """CV scores retain validation and test loss for the correct linked scopes."""
        path, run_id, chain_id, _, *_ = native_chain
        with WorkspaceStore.open_readonly(path) as store, open_workspace(path) as workspace:
            (row,) = store.query_aggregated_predictions(chain_id=chain_id).to_dicts()
            (score,) = workspace.score_summaries(run_id)
        cv_scores = json.loads(row["cv_scores"])
        assert isinstance(cv_scores, dict)
        assert score["cv_basis"] == "fold_mean"
        assert {"val", "test"} <= cv_scores.keys()
        assert cv_scores == score["cv_scores"]
        assert cv_scores["val"]["rmse"] == row["cv_val_score"]
        assert cv_scores["test"]["rmse"] == row["cv_test_score"]

    def test_fixed_params_on_chain(self, native_pls):
        """Fixed constructor settings persist without claiming an HPO winner."""
        path, _, chain_id, (x, y) = native_pls
        with WorkspaceStore.open_readonly(path) as store:
            (row,) = store.query_aggregated_predictions(chain_id=chain_id).to_dicts()
            chain = store.get_chain(chain_id)
            pipeline = store.get_pipeline(chain["pipeline_id"])
            assert pipeline["original_template"][-1]["params"] == {"n_components": 10}
            assert not json.loads(row["best_params"]) and not chain["best_params"]
            (final,) = store.get_chain_predictions(chain_id, partition="test", fold_id="final").to_dicts()
            arrays = store.get_prediction(final["prediction_id"], load_arrays=True)
        transformer = StandardNormalVariate().fit(x[:30])
        expected = PLSRegression(n_components=10).fit(transformer.transform(x[:30]), y[:30]).predict(transformer.transform(x[30:]))
        actual = np.ravel(arrays["y_pred"])
        by_id = dict(zip(arrays["sample_indices"], actual, strict=True))
        assert set(by_id) == set(range(30, 38))
        np.testing.assert_allclose([by_id[i] for i in range(30, 38)], np.ravel(expected), atol=1e-5, rtol=0)

    def test_best_params_on_chain(self, tmp_path):
        """A search winner is tied to the exact refit even for a one-value grid."""
        rng = np.random.default_rng(42)
        x = rng.normal(size=(68, 15)).astype(np.float32)
        y = x[:, 0] + x[:, 1] ** 2
        path = tmp_path / "tuned"
        search = {"model_params": {"n_components": [10]}, "n_trials": 1, "sampler": "grid"}
        pipeline = [KFold(3), {"model": PLSRegression(), "finetune_params": search}]
        with nirs4all.run(
            pipeline, (x, y, {"train": 60}), workspace_path=path, save_artifacts=True, save_charts=False, verbose=0,
        ) as result:
            chain_id = result.best_final["chain_id"]
            live = {row["id"]: (row["fold_id"], row["best_params"]) for row in result.predictions.to_dicts()}
            assert {fold for fold, _ in live.values()} >= {"0", "1", "2", "final"}
        expected = PLSRegression(n_components=10).fit(x[:60], y[:60]).predict(x[60:])
        with WorkspaceStore.open_readonly(path) as store:
            (row,) = store.query_aggregated_predictions(chain_id=chain_id).to_dicts()
            chain = store.get_chain(chain_id)
            assert json.loads(row["best_params"]) == chain["best_params"] == {"n_components": 10}
            for prediction_id, (fold, params) in live.items():
                reopened = store.get_prediction(prediction_id, load_arrays=True)
                assert reopened["best_params"] == params == ({"n_components": 10} if fold == "final" else {})
            (final,) = store.get_chain_predictions(chain_id, partition="test", fold_id="final").to_dicts()
            arrays = store.get_prediction(final["prediction_id"], load_arrays=True)
            np.testing.assert_array_equal(arrays["sample_indices"], np.arange(60, 68))
            np.testing.assert_allclose(np.ravel(arrays["y_pred"]), np.ravel(expected), atol=1e-5, rtol=0)

    def test_best_params_match_each_selected_refit(self, tmp_path):
        """Every retained grid output carries its own selected value and validation evidence."""
        rng = np.random.default_rng(42)
        x = rng.normal(size=(38, 15)).astype(np.float32)
        y = (5 * x[:, 0] + 0.1 * x[:, 1] ** 2 + 0.01 * rng.normal(size=len(x))).astype(np.float32)
        splitter = KFold(3)
        scores, final_predictions = {}, {}
        for alpha in (2, 10):
            residuals = [Ridge(alpha=alpha).fit(x[fit], y[fit]).predict(x[val]).astype(float) - y[val]
                         for fit, val in splitter.split(x[:30])]
            scores[alpha] = np.sqrt(np.mean(np.concatenate(residuals) ** 2))
            final_predictions[alpha] = Ridge(alpha=alpha).fit(x[:30], y[:30]).predict(x[30:])
        assert scores[2] < scores[10]
        assert json.dumps({"alpha": 10}) < json.dumps({"alpha": 2})
        path = tmp_path / "project"
        with nirs4all.run(
            [splitter, {"model": Ridge, "_grid_": {"alpha": [2, 10]}}], (x, y, {"train": 30}),
            engine="dag-ml", workspace_path=path, refit={"top_k": 2},
            save_artifacts=True, save_charts=False, verbose=0,
        ) as result:
            (run,) = result.per_dataset.values()
            run_id = run["run_id"]
            selected = run["selected_refit_variant_ids"]
            live = {row["chain_id"]: row["best_params"] for row in result.predictions.to_dicts() if row["fold_id"] == "final"}
        with WorkspaceStore.open_readonly(path) as store:
            ranked = store.query_top_aggregated_predictions(run_id=run_id, metric="rmse").to_dicts()
            assert [row["variant_id"] for row in ranked] == selected
            selected_params = []
            for row, alpha in zip(ranked, (2, 10), strict=True):
                chain = store.get_chain(row["chain_id"])
                assert chain["fold_artifacts"].get("final")
                assert row["selection_val_score"] == pytest.approx(scores[alpha], abs=2e-6)
                (final,) = store.get_chain_predictions(row["chain_id"], partition="test", fold_id="final").to_dicts()
                arrays = store.get_prediction(final["prediction_id"], load_arrays=True)
                positions = np.asarray(arrays["sample_indices"])
                np.testing.assert_array_equal(np.sort(positions), np.arange(30, 38))
                np.testing.assert_allclose(np.ravel(arrays["y_pred"]), final_predictions[alpha][positions - 30], atol=2e-6, rtol=0)
                assert json.loads(row["best_params"]) == chain["best_params"]
                assert arrays["best_params"] == live[row["chain_id"]] == chain["best_params"]
                selected_params.append(chain["best_params"])
            assert selected_params == [{"alpha": 2}, {"alpha": 10}]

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
        expected_order = sorted((entry for entry in entries if entry["dataset"] == "corn"), key=lambda entry: entry["fold_mean"])
        assert linear["pooled"] < ridge["pooled"] and linear["fold_mean"] > ridge["fold_mean"]
        with WorkspaceStore.open_readonly(path) as store:
            ordered = store.query_top_aggregated_predictions(metric="rmse", dataset_name="corn").to_dicts()
            chains = store.query_top_chains(metric="rmse", dataset_name="corn")["chain_id"].to_list()
            pooled = store.query_top_chains(metric="rmse", dataset_name="corn", score_column="selection_val_score")["chain_id"].to_list()
            for column in ("avg_test_score", "min_val_score", "max_val_score", "final_test_score"):
                scores = store.query_top_aggregated_predictions(metric="rmse", score_column=column, dataset_name="corn")[column].to_list()
                assert len(scores) == 3 and scores == sorted(scores)
            with pytest.raises(ValueError, match="Invalid score column"):
                store.query_top_aggregated_predictions(metric="rmse", score_column="unknown", dataset_name="corn")
        assert [row["chain_id"] for row in ordered] == chains == [item["chain_id"] for item in expected_order]
        assert chains.index(ridge["chain_id"]) < chains.index(linear["chain_id"])
        assert pooled.index(linear["chain_id"]) < pooled.index(ridge["chain_id"])
        for row, expected in zip(ordered, expected_order, strict=True):
            assert row["selection_val_score"] == pytest.approx(expected["pooled"], abs=1e-6)
            assert row["cv_val_score"] == row["avg_val_score"] == pytest.approx(expected["fold_mean"], abs=1e-6)
            assert row["prediction_id"] == expected["oof_id"]
            assert row["point_prediction"]["partition"] == "val"
            assert row["point_prediction"]["fold_id"] == "avg"

    def test_top_aggregated_n_limit(self, native_ranked_chains):
        path, entries = native_ranked_chains
        expected_order = sorted((entry for entry in entries if entry["dataset"] == "corn"), key=lambda entry: entry["fold_mean"])
        with WorkspaceStore.open_readonly(path) as store:
            for offset, expected in enumerate(expected_order):
                (row,) = store.query_top_aggregated_predictions(metric="rmse", dataset_name="corn", n=1, offset=offset).to_dicts()
                assert (row["chain_id"], row["prediction_id"]) == (expected["chain_id"], expected["oof_id"])
            assert store.query_top_aggregated_predictions(metric="rmse", dataset_name="corn", n=1, offset=len(expected_order)).is_empty()

    def test_top_aggregated_with_filter(self, native_ranked_chains):
        path, entries = native_ranked_chains
        expected, = [entry for entry in entries if entry["dataset"] == "wheat"]
        with WorkspaceStore.open_readonly(path) as store:
            with pytest.warns(UserWarning, match="several datasets"):
                everything = store.query_top_aggregated_predictions(metric="rmse")
            assert everything["chain_id"].to_list() == [
                entry["chain_id"] for entry in sorted(entries, key=lambda entry: (entry["fold_mean"], entry["chain_id"]))
            ]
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
    return _publish_native_chain(path, KFold(3))


def _publish_native_chain(path, splitter):
    native_workspace(path, "create", project_id="aggregate-chain")
    rng = np.random.default_rng(42)
    x = rng.normal(size=(28, 4)).astype(np.float32)
    y = (4 + x[:, 0] + x[:, 1] ** 2 + rng.normal(0, 0.1, len(x))).astype(np.float32)
    dataset = SpectroDataset("wheat")
    dataset.set_task_type("regression")
    dataset.add_samples(x[:21], indexes={"partition": "train"})
    dataset.add_samples(x[21:], indexes={"partition": "test"})
    dataset.add_targets(y)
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
    assert summary["cv_fold_count"] == splitter.n_splits
    assert not (path / "store.sqlite").exists()
    return path, run_id, summary["chain_id"], ids, x, y, splitter


@pytest.fixture(scope="module")
def native_pls(tmp_path_factory):
    path = tmp_path_factory.mktemp("aggregate-pls") / "project"
    rng = np.random.default_rng(42)
    x = rng.normal(size=(38, 15)).astype(np.float32)
    y = (x[:, 0] + x[:, 1] ** 2 + 0.05 * rng.normal(size=len(x))).astype(np.float32)
    dataset = SpectroDataset("wheat")
    dataset.set_task_type("regression")
    dataset.add_samples(x[:30], indexes={"partition": "train"})
    dataset.add_samples(x[30:], indexes={"partition": "test"})
    dataset.add_targets(y)
    with nirs4all.run(
        [StandardNormalVariate(), KFold(2), PLSRegression(n_components=10)], dataset,
        engine="dag-ml", workspace_path=path, refit=True, save_artifacts=True, save_charts=False, verbose=0,
    ) as result:
        (run,) = result.per_dataset.values()
        return path, run["run_id"], result.best_final["chain_id"], (x, y)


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


def _retire_run(path, run_id):
    pin = native_workspace(path, "identity", read_only=True)
    receipt = native_workspace(path, "remove_run", workspace_id=pin["workspace_id"], run_id=run_id, expected_revision=pin["revision"])
    assert receipt["revision"] == pin["revision"] + 1


class TestDeletionCascade:
    """Verify VIEW reflects deletions immediately."""

    def test_delete_run_removes_from_view(self, native_chain, tmp_path):
        """Core retirement removes the aggregate from the next opened revision."""
        source, run_id, chain_id, *_ = native_chain
        path = tmp_path / "copy"
        native_workspace(source, "backup", destination=str(path), read_only=True)
        with WorkspaceStore.open_readonly(path) as store:
            (row,) = store.query_aggregated_predictions().to_dicts()
        assert (row["run_id"], row["chain_id"]) == (run_id, chain_id)
        _retire_run(path, run_id)
        with WorkspaceStore.open_readonly(path) as store:
            assert store.query_aggregated_predictions().is_empty()
            assert store.get_run(run_id) is None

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

    def test_delete_run_clears_chain_summary(self, native_chain, tmp_path):
        """A retired run leaves no owner-backed chain summary or selected prediction."""
        source, run_id, chain_id, ids, *_ = native_chain
        path = tmp_path / "copy"
        native_workspace(source, "backup", destination=str(path), read_only=True)
        with WorkspaceStore.open_readonly(path) as store:
            (row,) = store.query_chain_summaries(chain_id=chain_id).to_dicts()
            assert row["cv_fold_count"] == 3
            assert store.get_prediction(ids["val", "avg"], load_arrays=True) is not None
        _retire_run(path, run_id)
        with WorkspaceStore.open_readonly(path) as store:
            assert store.query_chain_summaries(chain_id=chain_id).is_empty()
            assert store.query_aggregated_predictions(run_id=run_id).is_empty()
            assert store.get_chain(chain_id) is None
            assert store.get_prediction(ids["val", "avg"], load_arrays=True) is None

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
