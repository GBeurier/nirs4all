"""Tests for refit infrastructure (Tasks 2.1, 2.2, 2.3).

Covers:
- Task 2.1: refit_context column, fold_id="final", legacy schema refusal
- Task 2.2: refit_params keyword parsing and resolve_refit_params
- Task 2.3: Winning configuration extraction (extract_winning_config)
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from nirs4all.pipeline.storage.store_schema import (
    REFIT_CONTEXT_STACKING,
    REFIT_CONTEXT_STANDALONE,
    create_schema,
)
from tests._legacy_store.workspace_store import WorkspaceStore

# =========================================================================
# Helpers
# =========================================================================

def _make_store(tmp_path: Path) -> WorkspaceStore:
    """Create a WorkspaceStore rooted at *tmp_path*."""
    return WorkspaceStore(tmp_path / "workspace")

def _create_run_with_predictions(
    store: WorkspaceStore,
    *,
    n_variants: int = 1,
    best_variant_idx: int = 0,
    dataset_name: str = "wheat",
) -> dict:
    """Create a run with multiple pipeline variants and predictions.

    Returns dict with run_id, pipeline_ids, chain_ids, and pred_ids.
    """
    run_id = store.begin_run(
        "test_run",
        config={"metric": "rmse"},
        datasets=[{"name": dataset_name}],
    )

    pipeline_ids = []
    chain_ids = []
    pred_ids = []

    for i in range(n_variants):
        steps = [{"step": "MinMaxScaler"}, {"model": "PLSRegression", "params": {"n_components": 5 + i}}]
        gen_choices = [{"_or_": f"variant_{i}"}]

        pipeline_id = store.begin_pipeline(
            run_id=run_id,
            name=f"variant_{i}",
            expanded_config=steps,
            generator_choices=gen_choices,
            dataset_name=dataset_name,
            dataset_hash=f"hash_{i}",
        )
        pipeline_ids.append(pipeline_id)

        # Create a chain (required by FK constraint on predictions)
        chain_id = store.save_chain(
            pipeline_id=pipeline_id,
            steps=[
                {"step_idx": 0, "operator_class": "MinMaxScaler", "params": {}, "artifact_id": None, "stateless": True},
                {"step_idx": 1, "operator_class": "PLSRegression", "params": {"n_components": 5 + i}, "artifact_id": None, "stateless": False},
            ],
            model_step_idx=1,
            model_class="sklearn.cross_decomposition.PLSRegression",
            preprocessings="MinMaxScaler",
            fold_strategy="per_fold",
            fold_artifacts={},
            shared_artifacts={},
        )
        chain_ids.append(chain_id)

        # Create predictions -- the best variant gets the lowest RMSE
        val_score = 0.10 + i * 0.05 if i != best_variant_idx else 0.05
        best_params = {"n_components": 5 + i} if i == best_variant_idx else {}

        pred_id = store.save_prediction(
            pipeline_id=pipeline_id,
            chain_id=chain_id,
            dataset_name=dataset_name,
            model_name="PLSRegression",
            model_class="sklearn.cross_decomposition.PLSRegression",
            fold_id="fold_0",
            partition="val",
            val_score=val_score,
            test_score=val_score + 0.02,
            train_score=val_score - 0.03,
            metric="rmse",
            task_type="regression",
            n_samples=100,
            n_features=200,
            scores={"val": {"rmse": val_score}},
            best_params=best_params,
            branch_id=None,
            branch_name=None,
            exclusion_count=0,
            exclusion_rate=0.0,
        )
        pred_ids.append(pred_id)

        store.complete_pipeline(
            pipeline_id=pipeline_id,
            best_val=val_score,
            best_test=val_score + 0.02,
            metric="rmse",
            duration_ms=100,
        )

    store.complete_run(run_id, summary={"total_pipelines": n_variants})

    return {
        "run_id": run_id,
        "pipeline_ids": pipeline_ids,
        "chain_ids": chain_ids,
        "pred_ids": pred_ids,
    }

# =========================================================================
# Task 2.1: Prediction Store -- refit_context column
# =========================================================================

class TestRefitContextColumn:
    """Task 2.1: refit_context column and fold_id='final' support."""

    def test_refit_context_constants(self):
        """Constants are defined correctly."""
        assert REFIT_CONTEXT_STANDALONE == "standalone"
        assert REFIT_CONTEXT_STACKING == "stacking"

    def test_predictions_table_has_refit_context_column(self):
        """The predictions table includes refit_context in its DDL."""
        conn = sqlite3.connect(":memory:")
        try:
            create_schema(conn)
            columns = {row[1] for row in conn.execute("PRAGMA table_info('predictions')").fetchall()}
            assert "refit_context" in columns
        finally:
            conn.close()

    def test_refit_context_default_null(self):
        """refit_context defaults to NULL for CV entries."""
        conn = sqlite3.connect(":memory:")
        try:
            conn.execute("PRAGMA foreign_keys=ON")
            create_schema(conn)
            # Insert run and pipeline first (FK constraint)
            conn.execute("INSERT INTO runs (run_id, name) VALUES ('r1', 'run')")
            conn.execute(
                "INSERT INTO pipelines (pipeline_id, run_id, name, dataset_name) "
                "VALUES ('p1', 'r1', 'pipe', 'ds1')"
            )
            # Insert prediction without specifying refit_context
            conn.execute(
                "INSERT INTO predictions "
                "(prediction_id, pipeline_id, dataset_name, model_name, "
                "model_class, fold_id, partition, metric, task_type) "
                "VALUES ('pr1', 'p1', 'ds1', 'M', 'M', 'fold_0', 'val', 'rmse', 'regression')"
            )
            row = conn.execute(
                "SELECT refit_context FROM predictions WHERE prediction_id = 'pr1'"
            ).fetchone()
            assert row[0] is None
        finally:
            conn.close()

    def test_store_save_prediction_with_refit_context(self, tmp_path):
        """WorkspaceStore.save_prediction accepts refit_context."""
        store = _make_store(tmp_path)
        run_id = store.begin_run("run", config={}, datasets=[])
        pipeline_id = store.begin_pipeline(
            run_id=run_id,
            name="pipe",
            expanded_config=[],
            generator_choices=[],
            dataset_name="ds",
            dataset_hash="h",
        )

        # Create a chain (required by FK constraint)
        chain_id = store.save_chain(
            pipeline_id=pipeline_id,
            steps=[{"step_idx": 0, "operator_class": "PLS", "params": {}, "artifact_id": None, "stateless": False}],
            model_step_idx=0,
            model_class="PLS",
            preprocessings="",
            fold_strategy="per_fold",
            fold_artifacts={},
            shared_artifacts={},
        )

        # Save a refit prediction with fold_id="final"
        pred_id = store.save_prediction(
            pipeline_id=pipeline_id,
            chain_id=chain_id,
            dataset_name="ds",
            model_name="PLS",
            model_class="PLS",
            fold_id="final",
            partition="train",
            val_score=0.10,
            test_score=0.12,
            train_score=0.08,
            metric="rmse",
            task_type="regression",
            n_samples=100,
            n_features=200,
            scores={},
            best_params={},
            branch_id=None,
            branch_name=None,
            exclusion_count=0,
            exclusion_rate=0.0,
            refit_context=REFIT_CONTEXT_STANDALONE,
        )

        # Query it back
        pred = store.get_prediction(pred_id)
        assert pred is not None
        assert pred["fold_id"] == "final"
        assert pred["refit_context"] == "standalone"
        store.close()

    def test_refit_and_cv_predictions_coexist(self, tmp_path):
        """CV and refit predictions coexist in the same pipeline."""
        store = _make_store(tmp_path)
        run_id = store.begin_run("run", config={}, datasets=[])
        pipeline_id = store.begin_pipeline(
            run_id=run_id,
            name="pipe",
            expanded_config=[],
            generator_choices=[],
            dataset_name="ds",
            dataset_hash="h",
        )

        # Create a chain (required by FK constraint)
        chain_id = store.save_chain(
            pipeline_id=pipeline_id,
            steps=[{"step_idx": 0, "operator_class": "PLS", "params": {}, "artifact_id": None, "stateless": False}],
            model_step_idx=0,
            model_class="PLS",
            preprocessings="",
            fold_strategy="per_fold",
            fold_artifacts={},
            shared_artifacts={},
        )

        # CV prediction
        cv_id = store.save_prediction(
            pipeline_id=pipeline_id,
            chain_id=chain_id,
            dataset_name="ds",
            model_name="PLS",
            model_class="PLS",
            fold_id="fold_0",
            partition="val",
            val_score=0.12,
            test_score=0.15,
            train_score=0.08,
            metric="rmse",
            task_type="regression",
            n_samples=80,
            n_features=200,
            scores={},
            best_params={},
            branch_id=None,
            branch_name=None,
            exclusion_count=0,
            exclusion_rate=0.0,
            refit_context=None,  # CV entry
        )

        # Refit prediction
        refit_id = store.save_prediction(
            pipeline_id=pipeline_id,
            chain_id=chain_id,
            dataset_name="ds",
            model_name="PLS",
            model_class="PLS",
            fold_id="final",
            partition="train",
            val_score=0.10,
            test_score=0.12,
            train_score=0.08,
            metric="rmse",
            task_type="regression",
            n_samples=100,
            n_features=200,
            scores={},
            best_params={},
            branch_id=None,
            branch_name=None,
            exclusion_count=0,
            exclusion_rate=0.0,
            refit_context=REFIT_CONTEXT_STANDALONE,
        )

        # Both should be queryable
        all_preds = store.query_predictions(pipeline_id=pipeline_id)
        assert len(all_preds) == 2

        cv_pred = store.get_prediction(cv_id)
        assert cv_pred["refit_context"] is None

        refit_pred = store.get_prediction(refit_id)
        assert refit_pred["refit_context"] == "standalone"
        store.close()

    def test_aggregated_view_excludes_refit_entries(self, tmp_path):
        """The v_aggregated_predictions view filters out refit entries."""
        store = _make_store(tmp_path)
        run_id = store.begin_run("run", config={}, datasets=[])
        pipeline_id = store.begin_pipeline(
            run_id=run_id,
            name="pipe",
            expanded_config=[],
            generator_choices=[],
            dataset_name="ds",
            dataset_hash="h",
        )

        # Need a chain for the aggregated view JOIN
        chain_id = store.save_chain(
            pipeline_id=pipeline_id,
            steps=[{"step_idx": 0, "operator_class": "PLS", "params": {}, "artifact_id": None, "stateless": False}],
            model_step_idx=0,
            model_class="PLS",
            preprocessings="",
            fold_strategy="per_fold",
            fold_artifacts={},
            shared_artifacts={},
        )

        # CV prediction (should appear in aggregated view)
        store.save_prediction(
            pipeline_id=pipeline_id,
            chain_id=chain_id,
            dataset_name="ds",
            model_name="PLS",
            model_class="PLS",
            fold_id="fold_0",
            partition="val",
            val_score=0.12,
            test_score=0.15,
            train_score=0.08,
            metric="rmse",
            task_type="regression",
            n_samples=80,
            n_features=200,
            scores={},
            best_params={},
            branch_id=None,
            branch_name=None,
            exclusion_count=0,
            exclusion_rate=0.0,
            refit_context=None,
        )

        # Refit prediction (should NOT appear in aggregated view)
        store.save_prediction(
            pipeline_id=pipeline_id,
            chain_id=chain_id,
            dataset_name="ds",
            model_name="PLS",
            model_class="PLS",
            fold_id="final",
            partition="train",
            val_score=0.10,
            test_score=0.12,
            train_score=0.08,
            metric="rmse",
            task_type="regression",
            n_samples=100,
            n_features=200,
            scores={},
            best_params={},
            branch_id=None,
            branch_name=None,
            exclusion_count=0,
            exclusion_rate=0.0,
            refit_context=REFIT_CONTEXT_STANDALONE,
        )

        # Update chain summary (populates cv_fold_count from CV predictions only)
        store.update_chain_summary(chain_id)

        agg = store.query_aggregated_predictions(pipeline_id=pipeline_id)
        # Should see 1 chain, with cv_fold_count=1 (only CV prediction, not refit)
        assert len(agg) == 1
        assert agg["cv_fold_count"][0] == 1
        store.close()

    def test_predictions_without_refit_context_are_not_upgraded(self):
        """An old predictions table keeps its existing columns and rows."""
        conn = sqlite3.connect(":memory:")
        try:
            conn.execute("CREATE TABLE predictions (prediction_id TEXT PRIMARY KEY, fold_id TEXT NOT NULL)")
            conn.execute("INSERT INTO predictions VALUES ('pr1', 'final')")
            conn.commit()

            with pytest.raises(RuntimeError, match="schema version 0 is unsupported"):
                create_schema(conn)

            assert conn.execute("SELECT * FROM predictions").fetchall() == [("pr1", "final")]
            assert [row[1] for row in conn.execute("PRAGMA table_info('predictions')")] == ["prediction_id", "fold_id"]
            assert conn.execute("PRAGMA user_version").fetchone()[0] == 0
        finally:
            conn.close()

# =========================================================================
# Task 2.1: Predictions class -- refit_context support
# =========================================================================

class TestPredictionsRefitContext:
    """Test that the Predictions class supports refit_context."""

    def test_add_prediction_with_refit_context(self):
        """add_prediction accepts refit_context parameter."""
        from nirs4all.data.predictions import Predictions

        preds = Predictions()
        pred_id = preds.add_prediction(
            dataset_name="wheat",
            model_name="PLS",
            fold_id="final",
            partition="train",
            refit_context=REFIT_CONTEXT_STANDALONE,
        )

        row = preds.get_prediction_by_id(pred_id)
        assert row is not None
        assert row["refit_context"] == "standalone"
        assert row["fold_id"] == "final"

    def test_add_prediction_without_refit_context(self):
        """add_prediction defaults refit_context to None."""
        from nirs4all.data.predictions import Predictions

        preds = Predictions()
        pred_id = preds.add_prediction(
            dataset_name="wheat",
            model_name="PLS",
            fold_id="0",
            partition="val",
        )

        row = preds.get_prediction_by_id(pred_id)
        assert row is not None
        assert row["refit_context"] is None

    def test_native_publication_preserves_refit_context(self, tmp_path):
        """Read the exact standalone REFIT row and its distinct CV observations."""
        import numpy as np
        from nirs4all_core import open_workspace
        from sklearn.linear_model import Ridge
        from sklearn.model_selection import KFold

        import nirs4all
        from nirs4all.workspace.store import WorkspaceStore as NativeWorkspaceStore

        rng = np.random.default_rng(42)
        x = rng.normal(size=(24, 4)).astype(np.float32)
        y = (x[:, 0] + x[:, 1] ** 2).astype(np.float32)
        path = tmp_path / "workspace"
        with nirs4all.run(
            [KFold(3), Ridge()], (x, y, {"train": 18}), workspace_path=path,
            engine="dag-ml", refit=True, save_artifacts=True, save_charts=False, verbose=0,
        ) as result:
            (run,) = result.per_dataset.values()
            chain_id = result.best_final["chain_id"]
            rows = result.predictions.to_dicts()
            (expected,) = [row for row in rows if row["partition"] == "train" and row["fold_id"] == "final"]
            assert expected["refit_context"] == REFIT_CONTEXT_STANDALONE

        with NativeWorkspaceStore.open_readonly(path) as store, open_workspace(path) as workspace:
            (stored,) = store.get_chain_predictions(chain_id, partition="train", fold_id="final").to_dicts()
            assert stored["prediction_id"] == expected["id"]
            assert stored["refit_context"] == REFIT_CONTEXT_STANDALONE
            assert stored["fold_id"] == "final"
            cv = store.get_chain_predictions(chain_id, partition="val").to_dicts()
            assert {row["prediction_id"] for row in cv} == {row["id"] for row in rows if row["partition"] == "val"}
            native = workspace.query_predictions(run["run_id"])
            cv_context = {row["fold_id"]: row["refit_context"] for row in native if row["partition"] == "val"}
            assert set(cv_context.values()) == {""}
            # As in SDK 1.10.0, a row that belongs to no refit has no context.
            assert {row["fold_id"]: row["refit_context"] for row in cv} == dict.fromkeys(cv_context)
            (block,) = [row for row in native if row["partition"] == "train" and row["fold_id"] == "final"]
            assert block["refit_context"] == REFIT_CONTEXT_STANDALONE
            arrays = store.get_prediction(stored["prediction_id"], load_arrays=True)
            assert arrays["sample_ids"] == block["sample_ids"]
            indices = np.asarray(arrays["sample_indices"])
            np.testing.assert_array_equal(np.sort(indices), np.arange(18))
            estimate = Ridge().fit(x[:18], y[:18]).predict(x[indices])
            np.testing.assert_allclose(np.ravel(arrays["y_pred"]), estimate, atol=2e-6, rtol=0)

# =========================================================================
# Task 2.2: refit_params keyword support
# =========================================================================

class TestRefitParamsKeyword:
    """Task 2.2: refit_params as a recognized keyword."""

    def test_refit_params_in_reserved_keywords(self):
        """refit_params is in the parser's RESERVED_KEYWORDS."""
        from nirs4all.pipeline.steps.parser import StepParser
        assert "refit_params" in StepParser.RESERVED_KEYWORDS

    def test_step_with_refit_params_parses_correctly(self):
        """A model step with refit_params parses without error."""
        from nirs4all.pipeline.steps.parser import StepParser

        parser = StepParser()
        step = {
            "model": {"class": "sklearn.cross_decomposition.PLSRegression", "params": {"n_components": 10}},
            "train_params": {"verbose": 0},
            "refit_params": {"verbose": 1, "warm_start": True},
        }

        parsed = parser.parse(step)
        assert parsed.keyword == "model"
        # refit_params should NOT be treated as an operator keyword
        assert parsed.keyword != "refit_params"

    def test_refit_params_not_treated_as_operator(self):
        """refit_params is not mistaken for an operator keyword."""
        from nirs4all.pipeline.steps.parser import StepParser

        parser = StepParser()
        # Step with only refit_params and model -- model should be the keyword
        step = {
            "model": {"class": "sklearn.linear_model.Ridge"},
            "refit_params": {"warm_start": True, "warm_start_fold": "best"},
        }

        parsed = parser.parse(step)
        assert parsed.keyword == "model"

    def test_pipeline_config_preserves_refit_params(self):
        """PipelineConfigs._preprocess_steps preserves refit_params."""
        from nirs4all.pipeline.config.pipeline_config import PipelineConfigs

        steps = [
            {
                "model": {"class": "sklearn.cross_decomposition.PLSRegression", "params": {"n_components": 10}},
                "train_params": {"verbose": 0},
                "refit_params": {"verbose": 1},
            }
        ]

        processed = PipelineConfigs._preprocess_steps(steps)
        # refit_params should be preserved in the step dict
        assert "refit_params" in processed[0]
        assert processed[0]["refit_params"] == {"verbose": 1}

    def test_resolve_refit_params_merges_correctly(self):
        """resolve_refit_params merges refit over train."""
        from nirs4all.pipeline.config.refit_params import resolve_refit_params

        config = {
            "train_params": {"verbose": 0, "n_jobs": 4, "learning_rate": 0.01},
            "refit_params": {"verbose": 1, "warm_start": True},
        }

        result = resolve_refit_params(config)
        assert result["verbose"] == 1  # Overridden by refit_params
        assert result["n_jobs"] == 4  # Inherited from train_params
        assert result["learning_rate"] == 0.01  # Inherited from train_params
        assert result["warm_start"] is True  # New from refit_params

    def test_resolve_refit_params_no_train_params(self):
        """resolve_refit_params works without train_params."""
        from nirs4all.pipeline.config.refit_params import resolve_refit_params

        config = {
            "refit_params": {"warm_start": True, "warm_start_fold": "best"},
        }

        result = resolve_refit_params(config)
        assert result["warm_start"] is True
        assert result["warm_start_fold"] == "best"

    def test_resolve_refit_params_no_refit_params(self):
        """resolve_refit_params returns train_params when no refit_params."""
        from nirs4all.pipeline.config.refit_params import resolve_refit_params

        config = {
            "train_params": {"verbose": 0, "n_jobs": 4},
        }

        result = resolve_refit_params(config)
        assert result == {"verbose": 0, "n_jobs": 4}

    def test_resolve_refit_params_empty_config(self):
        """resolve_refit_params returns empty dict for empty config."""
        from nirs4all.pipeline.config.refit_params import resolve_refit_params

        assert resolve_refit_params({}) == {}

    def test_resolve_refit_params_warm_start_fold_values(self):
        """resolve_refit_params supports special warm_start_fold values."""
        from nirs4all.pipeline.config.refit_params import resolve_refit_params

        for fold_spec in ("best", "last", "fold_0", "fold_3"):
            config = {"refit_params": {"warm_start_fold": fold_spec}}
            result = resolve_refit_params(config)
            assert result["warm_start_fold"] == fold_spec

# =========================================================================
# Task 2.3: Winning configuration extraction
# =========================================================================

class TestExtractWinningConfig:
    """Task 2.3: extract_winning_config function."""

    def test_single_variant_extraction(self, tmp_path):
        """Extract config from a run with a single pipeline variant."""
        from tests._legacy_refit import extract_winning_config

        store = _make_store(tmp_path)
        ids = _create_run_with_predictions(store, n_variants=1, best_variant_idx=0)

        config = extract_winning_config(store, ids["run_id"])

        assert config.variant_index == 0
        assert config.pipeline_id == ids["pipeline_ids"][0]
        assert config.metric == "rmse"
        assert config.selection_score == 0.05
        assert len(config.expanded_steps) > 0
        store.close()

    def test_multi_variant_selects_best(self, tmp_path):
        """Extract config from a run with multiple variants -- picks the best."""
        from tests._legacy_refit import extract_winning_config

        store = _make_store(tmp_path)
        ids = _create_run_with_predictions(store, n_variants=3, best_variant_idx=1)

        config = extract_winning_config(store, ids["run_id"])

        assert config.variant_index == 1
        assert config.pipeline_id == ids["pipeline_ids"][1]
        assert config.selection_score == 0.05  # Best variant always gets 0.05
        store.close()

    def test_extraction_includes_best_params(self, tmp_path):
        """Extracted config includes best_params from predictions."""
        from tests._legacy_refit import extract_winning_config

        store = _make_store(tmp_path)
        ids = _create_run_with_predictions(store, n_variants=2, best_variant_idx=0)

        config = extract_winning_config(store, ids["run_id"])

        # best_variant_idx=0 gets n_components=5
        assert config.best_params.get("n_components") == 5
        store.close()

    def test_extraction_includes_generator_choices(self, tmp_path):
        """Extracted config includes generator_choices."""
        from tests._legacy_refit import extract_winning_config

        store = _make_store(tmp_path)
        ids = _create_run_with_predictions(store, n_variants=2, best_variant_idx=0)

        config = extract_winning_config(store, ids["run_id"])

        assert config.generator_choices == [{"_or_": "variant_0"}]
        store.close()

    def test_extraction_includes_expanded_steps(self, tmp_path):
        """Extracted config includes the full expanded step list."""
        from tests._legacy_refit import extract_winning_config

        store = _make_store(tmp_path)
        ids = _create_run_with_predictions(store, n_variants=2, best_variant_idx=0)

        config = extract_winning_config(store, ids["run_id"])

        assert isinstance(config.expanded_steps, list)
        assert len(config.expanded_steps) == 2
        # The best variant (idx=0) has n_components=5
        model_step = config.expanded_steps[1]
        assert model_step.get("params", {}).get("n_components") == 5
        store.close()

    def test_extraction_raises_on_empty_run(self, tmp_path):
        """extract_winning_config raises ValueError for empty run."""
        from tests._legacy_refit import extract_winning_config

        store = _make_store(tmp_path)
        run_id = store.begin_run("empty", config={}, datasets=[])

        with pytest.raises(ValueError, match="has no pipelines"):
            extract_winning_config(store, run_id)
        store.close()

    def test_extraction_raises_on_no_completed_pipelines(self, tmp_path):
        """extract_winning_config raises ValueError when all pipelines failed."""
        from tests._legacy_refit import extract_winning_config

        store = _make_store(tmp_path)
        run_id = store.begin_run("run", config={}, datasets=[])
        pipeline_id = store.begin_pipeline(
            run_id=run_id,
            name="pipe",
            expanded_config=[],
            generator_choices=[],
            dataset_name="ds",
            dataset_hash="h",
        )
        store.fail_pipeline(pipeline_id, "test error")

        with pytest.raises(ValueError, match="has no completed pipelines"):
            extract_winning_config(store, run_id)
        store.close()

    def test_extraction_with_explicit_metric(self, tmp_path):
        """extract_winning_config respects explicit metric argument."""
        from tests._legacy_refit import extract_winning_config

        store = _make_store(tmp_path)
        ids = _create_run_with_predictions(store, n_variants=2, best_variant_idx=0)

        config = extract_winning_config(store, ids["run_id"], metric="rmse", ascending=True)

        assert config.metric == "rmse"
        assert config.pipeline_id == ids["pipeline_ids"][0]
        assert config.selection_score == 0.05
        store.close()

    def test_extraction_ignores_completed_refit_pipelines(self, tmp_path):
        """Winner selection must ignore persisted refit pipelines."""
        from tests._legacy_refit import extract_winning_config

        store = _make_store(tmp_path)
        ids = _create_run_with_predictions(store, n_variants=2, best_variant_idx=0)

        refit_pipeline_id = store.begin_pipeline(
            run_id=ids["run_id"],
            name="variant_0_refit",
            expanded_config=[{"step": "MinMaxScaler"}, {"model": "PLSRegression", "params": {"n_components": 5}}],
            generator_choices=[],
            dataset_name="wheat",
            dataset_hash="refit_hash",
        )
        refit_chain_id = store.save_chain(
            pipeline_id=refit_pipeline_id,
            steps=[{"step_idx": 0, "operator_class": "PLSRegression", "params": {}, "artifact_id": None, "stateless": False}],
            model_step_idx=0,
            model_class="sklearn.cross_decomposition.PLSRegression",
            preprocessings="MinMaxScaler",
            fold_strategy="single_refit",
            fold_artifacts={},
            shared_artifacts={},
        )
        store.save_prediction(
            pipeline_id=refit_pipeline_id,
            chain_id=refit_chain_id,
            dataset_name="wheat",
            model_name="PLSRegression",
            model_class="sklearn.cross_decomposition.PLSRegression",
            fold_id="final",
            partition="test",
            val_score=0.0,
            test_score=0.03,
            train_score=0.02,
            metric="rmse",
            task_type="regression",
            n_samples=100,
            n_features=200,
            scores={"test": {"rmse": 0.03}},
            best_params={"n_components": 5},
            branch_id=None,
            branch_name=None,
            exclusion_count=0,
            exclusion_rate=0.0,
            refit_context=REFIT_CONTEXT_STANDALONE,
        )
        store.complete_pipeline(
            pipeline_id=refit_pipeline_id,
            best_val=0.0,
            best_test=0.03,
            metric="rmse",
            duration_ms=50,
        )

        config = extract_winning_config(store, ids["run_id"])

        assert config.pipeline_id == ids["pipeline_ids"][0]
        assert config.config_name == "variant_0"
        assert config.selection_score == pytest.approx(0.05)
        store.close()

    def test_refit_config_dataclass(self):
        """RefitConfig dataclass works correctly."""
        from tests._legacy_refit import RefitConfig

        config = RefitConfig(
            expanded_steps=[{"model": "PLS"}],
            best_params={"n_components": 10},
            variant_index=2,
            generator_choices=[{"_or_": "SNV"}],
            pipeline_id="abc-123",
            metric="rmse",
            selection_score=0.05,
        )

        assert config.expanded_steps == [{"model": "PLS"}]
        assert config.best_params == {"n_components": 10}
        assert config.variant_index == 2
        assert config.generator_choices == [{"_or_": "SNV"}]
        assert config.pipeline_id == "abc-123"
        assert config.metric == "rmse"
        assert config.selection_score == 0.05

    def test_refit_config_defaults(self):
        """RefitConfig uses sensible defaults."""
        from tests._legacy_refit import RefitConfig

        config = RefitConfig(expanded_steps=[])

        assert config.best_params == {}
        assert config.variant_index == 0
        assert config.generator_choices == []
        assert config.pipeline_id == ""
        assert config.metric == ""
        assert config.selection_score == 0.0
