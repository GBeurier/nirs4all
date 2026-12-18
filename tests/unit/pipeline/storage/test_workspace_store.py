"""Comprehensive unit tests for WorkspaceStore (SQLite implementation).

Tests cover the full CRUD lifecycle, queries, export operations,
artifact deduplication, garbage collection, cascade deletion, and
concurrent access.  Every test uses ``tmp_path`` for isolation.
"""

from __future__ import annotations

import gc
import json
import sqlite3
import threading
import weakref
from datetime import datetime
from pathlib import Path
from uuid import UUID

import numpy as np
import polars as pl
import pytest
import yaml

from nirs4all.data.raw_multisource import RepresentationPlan
from nirs4all.data.relation_replay_manifest import build_relation_replay_manifest
from nirs4all.pipeline.dagml.host_container import BUNDLE_MANIFEST_MEMBER, open_n4a_source
from nirs4all.pipeline.dagml.tuning_contracts import TrialResult, TuningResult, parse_tuning_spec
from nirs4all.pipeline.storage.workspace_store import WorkspaceStore

# =========================================================================
# Helpers
# =========================================================================


class _WavelengthAwareAdder:
    """Simple transformer that requires wavelengths in transform()."""

    def transform(self, X, wavelengths=None):  # noqa: ANN001
        if wavelengths is None:
            raise ValueError("wavelengths are required")
        wl = np.asarray(wavelengths, dtype=float).reshape(1, -1)
        return np.asarray(X, dtype=float) + wl


class _SummingModel:
    """Simple model used for chain replay tests."""

    def predict(self, X):  # noqa: ANN001
        return np.asarray(X, dtype=float).sum(axis=1)


def _make_store(tmp_path: Path) -> WorkspaceStore:
    """Create a WorkspaceStore rooted at *tmp_path*."""
    return WorkspaceStore(tmp_path / "workspace")


def _create_full_run(store: WorkspaceStore, *, dataset_name: str = "wheat") -> dict:
    """Create a run -> pipeline -> chain -> prediction hierarchy and return all IDs."""
    run_id = store.begin_run("test_run", config={"metric": "rmse"}, datasets=[{"name": dataset_name}])
    pipeline_id = store.begin_pipeline(
        run_id=run_id,
        name="0001_pls_abc",
        expanded_config=[{"step": "MinMaxScaler"}, {"model": "PLSRegression"}],
        generator_choices=[{"_or_": "MinMaxScaler"}],
        dataset_name=dataset_name,
        dataset_hash="abc123",
    )

    # Save an artifact so the chain has something to reference
    from sklearn.preprocessing import MinMaxScaler

    art_id = store.save_artifact(MinMaxScaler(), "sklearn.preprocessing.MinMaxScaler", "transformer", "joblib")

    chain_id = store.save_chain(
        pipeline_id=pipeline_id,
        steps=[
            {"step_idx": 0, "operator_class": "MinMaxScaler", "params": {}, "artifact_id": art_id, "stateless": False},
            {"step_idx": 1, "operator_class": "PLSRegression", "params": {"n_components": 10}, "artifact_id": None, "stateless": False},
        ],
        model_step_idx=1,
        model_class="sklearn.cross_decomposition.PLSRegression",
        preprocessings="MinMax",
        fold_strategy="per_fold",
        fold_artifacts={"fold_0": art_id},
        shared_artifacts={"0": art_id},
    )

    pred_id = store.save_prediction(
        pipeline_id=pipeline_id,
        chain_id=chain_id,
        dataset_name=dataset_name,
        model_name="PLSRegression",
        model_class="sklearn.cross_decomposition.PLSRegression",
        fold_id="fold_0",
        partition="val",
        val_score=0.12,
        test_score=0.15,
        train_score=0.08,
        metric="rmse",
        task_type="regression",
        n_samples=100,
        n_features=200,
        scores={"val": {"rmse": 0.12}, "test": {"rmse": 0.15}},
        best_params={"n_components": 10},
        branch_id=None,
        branch_name=None,
        exclusion_count=0,
        exclusion_rate=0.0,
        preprocessings="MinMax",
    )

    return {
        "run_id": run_id,
        "pipeline_id": pipeline_id,
        "chain_id": chain_id,
        "pred_id": pred_id,
        "artifact_id": art_id,
    }


def _make_tuning_result() -> TuningResult:
    """Create a small deterministic native tuning result for workspace tests."""
    tuning = parse_tuning_spec(
        {
            "engine": "optuna",
            "space": {"model.n_components": [2, 3]},
            "metric": "rmse",
            "direction": "minimize",
            "n_trials": 2,
            "sampler": "grid",
            "seed": 7,
        }
    )
    return TuningResult(
        tuning=tuning,
        best_params={"model.n_components": 2},
        best_value=0.12,
        trials=(
            TrialResult(number=0, params={"model.n_components": 3}, value=0.2, state="COMPLETE", diagnostics={"metric": "rmse"}),
            TrialResult(number=1, params={"model.n_components": 2}, value=0.12, state="COMPLETE", diagnostics={"metric": "rmse"}),
        ),
        optimizer="optuna",
    )


# =========================================================================
# test_run_lifecycle
# =========================================================================


class TestRunLifecycle:
    """begin -> complete -> query."""

    def test_run_lifecycle(self, tmp_path):
        """Full run lifecycle: begin, query, complete, verify."""
        store = _make_store(tmp_path)

        run_id = store.begin_run("experiment_1", config={"k": 5}, datasets=[{"name": "wheat"}])
        assert isinstance(run_id, str)
        assert len(run_id) > 0

        # Query the run
        run = store.get_run(run_id)
        assert run is not None
        assert run["name"] == "experiment_1"
        assert run["status"] == "running"
        assert run["config"] == {"k": 5}
        assert run["datasets"] == [{"name": "wheat"}]

        # Complete
        store.complete_run(run_id, summary={"total": 5})
        run = store.get_run(run_id)
        assert run["status"] == "completed"
        assert run["summary"] == {"total": 5}
        assert run["completed_at"] is not None

        store.close()


# =========================================================================
# test_run_failure
# =========================================================================


class TestRunFailure:
    """begin -> fail -> verify no leaked data."""

    def test_run_failure(self, tmp_path):
        """Failed run records error and status."""
        store = _make_store(tmp_path)

        run_id = store.begin_run("fail_run", config={}, datasets=[])
        store.fail_run(run_id, error="OOM error")

        run = store.get_run(run_id)
        assert run["status"] == "failed"
        assert run["error"] == "OOM error"
        assert run["completed_at"] is not None

        store.close()


# =========================================================================
# test_pipeline_crud
# =========================================================================


class TestPipelineCrud:
    """Create, query, complete, fail pipelines."""

    def test_pipeline_crud(self, tmp_path):
        """Pipeline lifecycle: begin, query, complete."""
        store = _make_store(tmp_path)

        run_id = store.begin_run("run1", config={}, datasets=[])
        pid = store.begin_pipeline(
            run_id=run_id,
            name="pipe_001",
            expanded_config={"steps": ["scaler", "pls"]},
            original_template=[{"_or_": ["SNV", "MSC"]}, {"model": "PLSRegression"}],
            generator_choices=[],
            dataset_name="corn",
            dataset_hash="def456",
        )

        pipeline = store.get_pipeline(pid)
        assert pipeline is not None
        assert pipeline["name"] == "pipe_001"
        assert pipeline["status"] == "running"
        assert pipeline["dataset_name"] == "corn"
        assert pipeline["expanded_config"] == {"steps": ["scaler", "pls"]}
        assert pipeline["original_template"] == [{"_or_": ["SNV", "MSC"]}, {"model": "PLSRegression"}]

        # Complete
        store.complete_pipeline(pid, best_val=0.05, best_test=0.08, metric="rmse", duration_ms=1234)
        pipeline = store.get_pipeline(pid)
        assert pipeline["status"] == "completed"
        assert pipeline["best_val"] == 0.05
        assert pipeline["best_test"] == 0.08
        assert pipeline["metric"] == "rmse"
        assert pipeline["duration_ms"] == 1234

        store.close()

    def test_pipeline_failure(self, tmp_path):
        """Pipeline failure records error."""
        store = _make_store(tmp_path)

        run_id = store.begin_run("run1", config={}, datasets=[])
        pid = store.begin_pipeline(run_id, "pipe", {}, [], "ds", "hash")

        store.fail_pipeline(pid, error="convergence failure")

        pipeline = store.get_pipeline(pid)
        assert pipeline["status"] == "failed"
        assert pipeline["error"] == "convergence failure"

        store.close()

    def test_list_pipelines(self, tmp_path, monkeypatch):
        """list_pipelines with filters."""
        identifiers = iter(
            [
                UUID("ffffffff-ffff-ffff-ffff-ffffffffffff"),
                UUID("cccccccc-cccc-cccc-cccc-cccccccccccc"),
                UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"),
                UUID("bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"),
            ]
        )
        monkeypatch.setattr("nirs4all.pipeline.storage.workspace_store.uuid4", lambda: next(identifiers))
        store = _make_store(tmp_path)

        run_id = store.begin_run("run1", config={}, datasets=[])
        store.begin_pipeline(run_id, "p1", {}, [], "wheat", "h1")
        store.begin_pipeline(run_id, "p2", {}, [], "corn", "h2")
        store.begin_pipeline(run_id, "p3", {}, [], "wheat", "h3")

        store.close()
        with sqlite3.connect(tmp_path / "workspace" / "store.sqlite") as connection:
            connection.execute("UPDATE pipelines SET created_at = ?", ("2026-09-01 08:00:00",))
        store = _make_store(tmp_path)

        # All pipelines use an explicit ID tie-break when timestamps match.
        df = store.list_pipelines()
        assert len(df) == 3
        assert df["pipeline_id"].to_list() == sorted(df["pipeline_id"].to_list())

        # Filter by dataset
        df = store.list_pipelines(dataset_name="wheat")
        assert len(df) == 2
        assert df["pipeline_id"].to_list() == [
            "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb",
            "cccccccc-cccc-cccc-cccc-cccccccccccc",
        ]

        # Filter by run_id
        df = store.list_pipelines(run_id=run_id)
        assert len(df) == 3

        store.close()


# =========================================================================
# test_chain_save_load
# =========================================================================


class TestChainSaveLoad:
    """Save chain with fold_artifacts, shared_artifacts; load by ID."""

    def test_chain_save_load(self, tmp_path):
        """Chain round-trip: save and load."""
        store = _make_store(tmp_path)
        ids = _create_full_run(store)

        chain = store.get_chain(ids["chain_id"])
        assert chain is not None
        assert chain["model_class"] == "sklearn.cross_decomposition.PLSRegression"
        assert chain["model_step_idx"] == 1
        assert chain["preprocessings"] == "MinMax"
        assert chain["fold_strategy"] == "per_fold"
        assert isinstance(chain["steps"], list)
        assert len(chain["steps"]) == 2
        assert chain["fold_artifacts"] == {"fold_0": ids["artifact_id"]}
        assert chain["shared_artifacts"] == {"0": ids["artifact_id"]}

        store.close()

    def test_get_chain_not_found(self, tmp_path):
        """get_chain returns None for unknown chain_id."""
        store = _make_store(tmp_path)
        assert store.get_chain("nonexistent") is None
        store.close()

    def test_get_chains_for_pipeline(self, tmp_path):
        """get_chains_for_pipeline returns DataFrame."""
        store = _make_store(tmp_path)
        ids = _create_full_run(store)

        df = store.get_chains_for_pipeline(ids["pipeline_id"])
        assert isinstance(df, pl.DataFrame)
        assert len(df) == 1
        assert df["chain_id"][0] == ids["chain_id"]

        store.close()

    def test_chain_with_branch_path(self, tmp_path):
        """Chain with branch_path and source_index."""
        store = _make_store(tmp_path)
        run_id = store.begin_run("run", config={}, datasets=[])
        pid = store.begin_pipeline(run_id, "p", {}, [], "ds", "h")

        chain_id = store.save_chain(
            pipeline_id=pid,
            steps=[{"step_idx": 0, "operator_class": "M", "params": {}, "artifact_id": None, "stateless": True}],
            model_step_idx=0,
            model_class="Model",
            preprocessings="",
            fold_strategy="per_fold",
            fold_artifacts={},
            shared_artifacts={},
            branch_path=[0, 1],
            source_index=2,
        )

        chain = store.get_chain(chain_id)
        assert chain["branch_path"] == [0, 1]
        assert chain["source_index"] == 2

        store.close()

    def test_chain_relation_replay_manifest_round_trip(self, tmp_path):
        """Chain relation replay manifests are persisted with queryable metadata."""
        store = _make_store(tmp_path)
        run_id = store.begin_run("run", config={}, datasets=[])
        pid = store.begin_pipeline(run_id, "p", {}, [], "ds", "h")
        relation_manifest = build_relation_replay_manifest(
            representation_plan=RepresentationPlan("sample_aggregate"),
            extra_fingerprints={"relation": "abc123"},
        )

        chain_id = store.save_chain(
            pipeline_id=pid,
            steps=[{"step_idx": 0, "operator_class": "M", "params": {}, "artifact_id": None, "stateless": True}],
            model_step_idx=0,
            model_class="Model",
            preprocessings="",
            fold_strategy="per_fold",
            fold_artifacts={},
            shared_artifacts={},
            relation_replay_manifest=relation_manifest,
        )

        chain = store.get_chain(chain_id)
        assert chain is not None
        assert chain["relation_replay_manifest"]["representation_plan"]["representation"] == "sample_aggregate"
        assert chain["relation_replay_manifest"]["extra_fingerprints"] == {"relation": "abc123"}
        assert chain["relation_replay_version"] == relation_manifest.version
        assert chain["relation_replay_fingerprint"] == relation_manifest.fingerprint()

        store.close()


class TestChainReplay:
    """Chain replay behavior including wavelength passthrough."""

    def test_replay_chain_passes_wavelengths_to_transformers(self, tmp_path):
        """replay_chain forwards wavelengths when transformer supports it."""
        store = _make_store(tmp_path)
        run_id = store.begin_run("run", config={}, datasets=[])
        pipeline_id = store.begin_pipeline(run_id, "pipe", {}, [], "ds", "hash")

        transformer_id = store.save_artifact(
            _WavelengthAwareAdder(),
            "tests._WavelengthAwareAdder",
            "transformer",
            "joblib",
        )
        model_id = store.save_artifact(
            _SummingModel(),
            "tests._SummingModel",
            "model",
            "joblib",
        )

        chain_id = store.save_chain(
            pipeline_id=pipeline_id,
            steps=[
                {"step_idx": 0, "operator_class": "Adder", "params": {}, "artifact_id": transformer_id, "stateless": False},
                {"step_idx": 1, "operator_class": "Model", "params": {}, "artifact_id": model_id, "stateless": False},
            ],
            model_step_idx=1,
            model_class="tests._SummingModel",
            preprocessings="",
            fold_strategy="per_fold",
            fold_artifacts={"fold_0": model_id},
            shared_artifacts={"0": [transformer_id]},
        )

        X = np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])
        wavelengths = np.array([10.0, 20.0, 30.0])

        y_pred = store.replay_chain(chain_id=chain_id, X=X, wavelengths=wavelengths)

        expected = (X + wavelengths.reshape(1, -1)).sum(axis=1)
        np.testing.assert_allclose(y_pred, expected)
        store.close()


# =========================================================================
# test_prediction_save_query
# =========================================================================


class TestPredictionSaveQuery:
    """Save 100 predictions; query by dataset, model, partition."""

    def test_prediction_save_query(self, tmp_path):
        """Bulk prediction save and filtered queries."""
        store = _make_store(tmp_path)
        run_id = store.begin_run("run", config={}, datasets=[])
        pid = store.begin_pipeline(run_id, "p", {}, [], "wheat", "h")
        chain_id = store.save_chain(pid, [{"step_idx": 0, "operator_class": "M", "params": {}, "artifact_id": None, "stateless": True}], 0, "Model", "", "per_fold", {}, {})

        # Save 100 predictions: 50 val + 50 test
        # Each prediction has a unique natural key (pipeline_id, chain_id, fold_id, partition, model_name)
        pred_ids = []
        for i in range(100):
            part = "val" if i < 50 else "test"
            model_cls = "PLSRegression" if i % 2 == 0 else "Ridge"
            pred_id = store.save_prediction(
                pipeline_id=pid,
                chain_id=chain_id,
                dataset_name="wheat",
                model_name=f"{model_cls}_{i}",
                model_class=f"sklearn.{model_cls}",
                fold_id=f"fold_{i % 5}",
                partition=part,
                val_score=0.1 + i * 0.001,
                test_score=0.15 + i * 0.001,
                train_score=0.05 + i * 0.001,
                metric="rmse",
                task_type="regression",
                n_samples=100,
                n_features=200,
                scores={"val": {"rmse": 0.1 + i * 0.001}},
                best_params={},
                branch_id=None,
                branch_name=None,
                exclusion_count=0,
                exclusion_rate=0.0,
            )
            pred_ids.append(pred_id)

        # Query all
        df = store.query_predictions()
        assert len(df) == 100

        # By dataset
        df = store.query_predictions(dataset_name="wheat")
        assert len(df) == 100

        # By partition
        df = store.query_predictions(partition="val")
        assert len(df) == 50

        # By model_class (LIKE pattern)
        df = store.query_predictions(model_class="sklearn.PLS%")
        assert len(df) == 50

        # By fold
        df = store.query_predictions(fold_id="fold_0")
        assert len(df) == 20

        # With limit
        df = store.query_predictions(limit=10)
        assert len(df) == 10

        # By pipeline_id
        df = store.query_predictions(pipeline_id=pid)
        assert len(df) == 100

        # By run_id
        df = store.query_predictions(run_id=run_id)
        assert len(df) == 100

        store.close()

    def test_prediction_relation_metadata_round_trip(self, tmp_path):
        """Relation-aware prediction metadata is stored and can be grouped."""
        store = _make_store(tmp_path)
        run_id = store.begin_run("run", config={}, datasets=[])
        pid = store.begin_pipeline(run_id, "p", {}, [], "wheat", "h")
        chain_id = store.save_chain(pid, [{"step_idx": 0, "operator_class": "M", "params": {}, "artifact_id": None, "stateless": True}], 0, "Model", "", "per_fold", {}, {})

        pred_id = store.save_prediction(
            pipeline_id=pid,
            chain_id=chain_id,
            dataset_name="wheat",
            model_name="PLS",
            model_class="PLS",
            fold_id="fold_0",
            partition="val",
            val_score=0.1,
            test_score=0.2,
            train_score=0.05,
            metric="rmse",
            task_type="regression",
            n_samples=10,
            n_features=5,
            scores={"val": {"rmse": 0.1}},
            best_params={},
            branch_id=None,
            branch_name=None,
            exclusion_count=0,
            exclusion_rate=0.0,
            prediction_scope="relation",
            prediction_level="derived_unit",
            evaluation_scope="physical_sample",
            reduction_role="reduced",
            reduction_id="red_mean",
            physical_sample_id="phys_1",
            origin_sample_id="src_1",
            derived_unit_id="unit_1_aug_0",
            unit_level="derived_unit",
            unit_id="unit_1",
            row_id="row_1",
            sample_influence_weight=0.25,
        )

        pred = store.get_prediction(pred_id)
        assert pred is not None
        assert pred["prediction_scope"] == "relation"
        assert pred["prediction_level"] == "derived_unit"
        assert pred["evaluation_scope"] == "physical_sample"
        assert pred["reduction_role"] == "reduced"
        assert pred["reduction_id"] == "red_mean"
        assert pred["physical_sample_id"] == "phys_1"
        assert pred["origin_sample_id"] == "src_1"
        assert pred["derived_unit_id"] == "unit_1_aug_0"
        assert pred["unit_level"] == "derived_unit"
        assert pred["unit_id"] == "unit_1"
        assert pred["row_id"] == "row_1"
        assert pred["sample_influence_weight"] == pytest.approx(0.25)

        grouped = store.top_predictions(1, group_by="evaluation_scope")
        assert grouped["evaluation_scope"].to_list() == ["physical_sample"]

        store.close()

    def test_prediction_upsert_guard_for_explicit_prediction_id(self, tmp_path):
        """Explicit-ID writes with same natural key should update in-place."""
        store = _make_store(tmp_path)
        run_id = store.begin_run("run", config={}, datasets=[])
        pid = store.begin_pipeline(run_id, "p", {}, [], "wheat", "h")
        chain_id = store.save_chain(
            pid,
            [{"step_idx": 0, "operator_class": "M", "params": {}, "artifact_id": None, "stateless": True}],
            0,
            "Model",
            "",
            "per_fold",
            {},
            {},
        )

        first_id = store.save_prediction(
            pipeline_id=pid,
            chain_id=chain_id,
            dataset_name="wheat",
            model_name="PLS",
            model_class="PLS",
            fold_id="fold_0",
            partition="val",
            val_score=0.50,
            test_score=0.60,
            train_score=0.40,
            metric="rmse",
            task_type="regression",
            n_samples=10,
            n_features=5,
            scores={},
            best_params={},
            branch_id=None,
            branch_name=None,
            exclusion_count=0,
            exclusion_rate=0.0,
            prediction_id="pred_explicit",
        )

        second_id = store.save_prediction(
            pipeline_id=pid,
            chain_id=chain_id,
            dataset_name="wheat",
            model_name="PLS",
            model_class="PLS",
            fold_id="fold_0",
            partition="val",
            val_score=0.10,
            test_score=0.20,
            train_score=0.05,
            metric="rmse",
            task_type="regression",
            n_samples=10,
            n_features=5,
            scores={},
            best_params={},
            branch_id=None,
            branch_name=None,
            exclusion_count=0,
            exclusion_rate=0.0,
            prediction_id="pred_explicit_new",
        )

        df = store.query_predictions(pipeline_id=pid)
        assert len(df) == 1
        assert first_id == second_id
        assert df["prediction_id"][0] == "pred_explicit"
        assert df["val_score"][0] == pytest.approx(0.10)

        store.close()

    def test_save_prediction_rejects_coercive_prediction_ids(self, tmp_path):
        """Explicit workspace prediction ids are strict keys, including upsert calls."""
        store = _make_store(tmp_path)
        run_id = store.begin_run("run", config={}, datasets=[])
        pid = store.begin_pipeline(run_id, "p", {}, [], "wheat", "h")
        chain_id = store.save_chain(
            pid,
            [{"step_idx": 0, "operator_class": "M", "params": {}, "artifact_id": None, "stateless": True}],
            0,
            "Model",
            "",
            "per_fold",
            {},
            {},
        )
        kwargs = {
            "pipeline_id": pid,
            "chain_id": chain_id,
            "dataset_name": "wheat",
            "model_name": "PLS",
            "model_class": "PLS",
            "fold_id": "fold_0",
            "partition": "val",
            "val_score": 0.50,
            "test_score": 0.60,
            "train_score": 0.40,
            "metric": "rmse",
            "task_type": "regression",
            "n_samples": 10,
            "n_features": 5,
            "scores": {},
            "best_params": {},
            "branch_id": None,
            "branch_name": None,
            "exclusion_count": 0,
            "exclusion_rate": 0.0,
        }

        generated = store.save_prediction(**kwargs)
        assert isinstance(generated, str)
        assert generated

        for prediction_id in ("", " pred-main ", "bad\x00id", 123):
            with pytest.raises(ValueError, match="save_prediction.prediction_id must be a canonical non-empty string"):
                store.save_prediction(**kwargs, prediction_id=prediction_id)  # type: ignore[arg-type]
        store.close()

    def test_prediction_upsert_replaces_arrays(self, tmp_path):
        """Upsert with same natural key should replace array payloads cleanly."""
        store = _make_store(tmp_path)
        run_id = store.begin_run("run", config={}, datasets=[])
        pid = store.begin_pipeline(run_id, "p", {}, [], "wheat", "h")
        chain_id = store.save_chain(
            pid,
            [{"step_idx": 0, "operator_class": "M", "params": {}, "artifact_id": None, "stateless": True}],
            0,
            "Model",
            "",
            "per_fold",
            {},
            {},
        )

        first_id = store.save_prediction(
            pipeline_id=pid,
            chain_id=chain_id,
            dataset_name="wheat",
            model_name="PLS",
            model_class="PLS",
            fold_id="fold_0",
            partition="val",
            val_score=0.50,
            test_score=0.60,
            train_score=0.40,
            metric="rmse",
            task_type="regression",
            n_samples=3,
            n_features=2,
            scores={},
            best_params={},
            branch_id=None,
            branch_name=None,
            exclusion_count=0,
            exclusion_rate=0.0,
            prediction_id="pred_arrays",
        )
        store.array_store.save_batch(
            [
                {
                    "prediction_id": first_id,
                    "dataset_name": "wheat",
                    "model_name": "PLS",
                    "fold_id": "fold_0",
                    "partition": "val",
                    "metric": "rmse",
                    "val_score": 0.50,
                    "task_type": "regression",
                    "y_true": np.array([1.0, 2.0, 3.0]),
                    "y_pred": np.array([1.1, 2.1, 3.1]),
                }
            ]
        )

        second_id = store.save_prediction(
            pipeline_id=pid,
            chain_id=chain_id,
            dataset_name="wheat",
            model_name="PLS",
            model_class="PLS",
            fold_id="fold_0",
            partition="val",
            val_score=0.10,
            test_score=0.20,
            train_score=0.05,
            metric="rmse",
            task_type="regression",
            n_samples=2,
            n_features=2,
            scores={},
            best_params={},
            branch_id=None,
            branch_name=None,
            exclusion_count=0,
            exclusion_rate=0.0,
            prediction_id="pred_arrays_new",
        )
        store.array_store.save_batch(
            [
                {
                    "prediction_id": second_id,
                    "dataset_name": "wheat",
                    "model_name": "PLS",
                    "fold_id": "fold_0",
                    "partition": "val",
                    "metric": "rmse",
                    "val_score": 0.10,
                    "task_type": "regression",
                    "y_true": np.array([10.0, 20.0]),
                    "y_pred": np.array([10.5, 20.5]),
                }
            ]
        )

        # Compact to apply the tombstone from the upsert deletion
        store.array_store.compact("wheat")

        assert second_id == first_id
        pred = store.get_prediction(first_id, load_arrays=True)
        assert pred is not None
        assert pred["val_score"] == pytest.approx(0.10)
        np.testing.assert_array_equal(pred["y_true"], np.array([10.0, 20.0]))
        np.testing.assert_array_equal(pred["y_pred"], np.array([10.5, 20.5]))

        store.close()


# =========================================================================
# test_prediction_arrays
# =========================================================================


class TestPredictionArrays:
    """Save y_true/y_pred as DOUBLE[]; load; verify numpy roundtrip."""

    def test_prediction_arrays(self, tmp_path):
        """Array round-trip through Parquet sidecar files."""
        store = _make_store(tmp_path)
        ids = _create_full_run(store)

        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([1.1, 2.2, 2.9, 4.1, 5.2])
        sample_indices = np.array([0, 1, 2, 3, 4])
        weights = np.array([1.0, 1.0, 1.0, 1.0, 1.0])

        store.array_store.save_batch(
            [
                {
                    "prediction_id": ids["pred_id"],
                    "dataset_name": "wheat",
                    "model_name": "PLSRegression",
                    "fold_id": "fold_0",
                    "partition": "val",
                    "metric": "rmse",
                    "val_score": 0.12,
                    "task_type": "regression",
                    "y_true": y_true,
                    "y_pred": y_pred,
                    "sample_indices": sample_indices,
                    "weights": weights,
                }
            ]
        )

        pred = store.get_prediction(ids["pred_id"], load_arrays=True)
        assert pred is not None
        np.testing.assert_array_almost_equal(pred["y_true"], y_true)
        np.testing.assert_array_almost_equal(pred["y_pred"], y_pred)
        np.testing.assert_array_equal(pred["sample_indices"], sample_indices)
        np.testing.assert_array_almost_equal(pred["weights"], weights)

        store.close()

    def test_prediction_arrays_none_fields(self, tmp_path):
        """Arrays with None fields are handled correctly."""
        store = _make_store(tmp_path)
        ids = _create_full_run(store)

        store.array_store.save_batch(
            [
                {
                    "prediction_id": ids["pred_id"],
                    "dataset_name": "wheat",
                    "model_name": "PLSRegression",
                    "fold_id": "fold_0",
                    "partition": "val",
                    "metric": "rmse",
                    "val_score": 0.12,
                    "task_type": "regression",
                    "y_true": np.array([1.0, 2.0]),
                    "y_pred": np.array([1.1, 2.1]),
                }
            ]
        )

        pred = store.get_prediction(ids["pred_id"], load_arrays=True)
        assert pred["y_proba"] is None
        assert pred["sample_indices"] is None
        assert pred["weights"] is None

        store.close()

    def test_prediction_without_arrays(self, tmp_path):
        """get_prediction with load_arrays=False omits array fields."""
        store = _make_store(tmp_path)
        ids = _create_full_run(store)

        pred = store.get_prediction(ids["pred_id"], load_arrays=False)
        assert pred is not None
        assert "y_true" not in pred
        assert "y_pred" not in pred

        store.close()


def test_migration_arrays_require_exact_metadata_only_ids(tmp_path: Path) -> None:
    """Only explicitly declared absences may pass the offline check."""
    with _make_store(tmp_path) as store:
        missing = _create_full_run(store)["pred_id"]
        present = _create_full_run(store, dataset_name="oats")["pred_id"]
        # ArrayStore keeps superseded rows until compaction. Check the latest upsert.
        store.array_store.save_batch([{"prediction_id": present, "dataset_name": "oats", "y_pred": np.ones(3)}])
        store.array_store.save_batch([{"prediction_id": present, "dataset_name": "oats", "y_pred": np.ones((100, 2))}])

    workspace = tmp_path / "workspace"
    with pytest.raises(ValueError, match=f"Missing prediction arrays.*{missing}"):
        WorkspaceStore._qualify_migration_arrays(workspace)
    with pytest.raises(ValueError, match=f"Missing prediction arrays.*{missing}"):
        WorkspaceStore._qualify_migration_arrays(workspace, metadata_only_ids={present})
    assert WorkspaceStore._qualify_migration_arrays(workspace, metadata_only_ids={missing}) == 1
    with pytest.raises(ValueError, match="Unknown metadata-only prediction.*typo"):
        WorkspaceStore._qualify_migration_arrays(workspace, metadata_only_ids={missing, "typo"})


@pytest.mark.parametrize(("field", "values"), [
    ("y_pred", None), ("y_pred", np.zeros(99)), ("sample_indices", np.arange(99)),
    ("X", np.zeros((50, 2))), ("spectra", np.zeros((99, 2, 3))),
])
def test_migration_arrays_refuse_invalid_present_rows(tmp_path: Path, field: str, values: np.ndarray | None) -> None:
    """An exception for missing arrays must never bypass validation of a present row."""
    with _make_store(tmp_path) as store:
        prediction_id = _create_full_run(store)["pred_id"]
        row = {"prediction_id": prediction_id, "dataset_name": "wheat", "y_pred": np.zeros(100)}
        row[field] = values
        store.array_store.save_batch([row])
    with pytest.raises(ValueError, match=f"Invalid {field}.*{prediction_id}"):
        WorkspaceStore._qualify_migration_arrays(tmp_path / "workspace", metadata_only_ids={prediction_id})


@pytest.mark.parametrize(("field", "corrupt", "ordinary"), [
    ("y_proba_shape", [100, 2], (100,)),
    ("y_proba_shape", [99], (100,)),
    ("X_shape", [100, 3], (200,)),
    ("spectra_shape", [100, -1], (100, 2)),
    ("sample_metadata", "{invalid", {}),
    ("sample_metadata", '["not an object"]', ["not an object"]),
    ("result_metadata", "null", None),
    ("result_metadata", '{"nested":{"a":1,"a":2}}', {"nested": {"a": 2}}),
])
def test_migration_arrays_validate_only_latest_upsert(tmp_path: Path, field: str, corrupt: object, ordinary: object) -> None:
    """A damaged replacement must fail even when ordinary reads recover a usable value."""
    with _make_store(tmp_path) as store:
        pid = _create_full_run(store)["pred_id"]
        arrays = store.array_store
        arrays.save_batch([{
            "prediction_id": pid, "dataset_name": "wheat", "y_pred": np.ones(100),
            "y_proba": np.ones(100), "X": np.ones((100, 2)), "spectra": np.ones((100, 2)),
        }])
    path = arrays.arrays_dir / "wheat.parquet"
    original = pl.read_parquet(path)
    damaged = original.with_columns(pl.lit(corrupt, dtype=original.schema[field]).alias(field))
    pl.concat([original, damaged]).write_parquet(path)
    loaded = arrays.load_single(pid, dataset_name="wheat")
    assert loaded is not None
    value = loaded[field.removesuffix("_shape")].shape if field.endswith("_shape") else loaded[field]
    assert value == ordinary
    with pytest.raises(ValueError, match=f"Invalid {field}.*{pid}"):
        WorkspaceStore._qualify_migration_arrays(tmp_path / "workspace", metadata_only_ids={pid})

    pl.concat([damaged, original]).write_parquet(path)
    assert WorkspaceStore._qualify_migration_arrays(tmp_path / "workspace") == 1


@pytest.mark.parametrize(("mask", "refused"), [
    pytest.param(None, False, id="historical"),
    pytest.param([[True, False]] * 100, False, id="observed-zero"),
    pytest.param([[False, True]] * 100, True, id="inverted"),
    pytest.param([[1, 0]] * 100, True, id="non-boolean"),
    pytest.param([[True, False]], True, id="wrong-height"),
])
def test_migration_preserves_unknown_dag_target_validity_and_checks_declared_masks(tmp_path: Path, mask: list | None, refused: bool) -> None:
    """Zero may be a measured value or a historical placeholder. Only an explicit mask can say which."""
    with _make_store(tmp_path) as store:
        pid = _create_full_run(store)["pred_id"]
        truth = np.zeros((100, 2))
        projection = {}
        if mask is not None:
            truth[:, 1] = np.nan
            projection["validity_masks"] = mask
        store.array_store.save_batch([{
            "prediction_id": pid, "dataset_name": "wheat", "y_pred": np.ones((100, 2)), "y_true": truth,
            "result_metadata": {"dagml_projection": projection},
        }])
    missing: list[str] = []
    if refused:
        with pytest.raises(ValueError, match=f"Invalid target validity mask.*{pid}"):
            WorkspaceStore._qualify_migration_arrays(tmp_path / "workspace", multitarget_ids_without_masks=missing)
    else:
        assert WorkspaceStore._qualify_migration_arrays(tmp_path / "workspace", multitarget_ids_without_masks=missing) == 1
        assert missing == ([pid] if mask is None else [])


def test_migration_arrays_preserve_live_tombstone_and_missing_values(tmp_path: Path) -> None:
    """A live ID wins over a stale tombstone without compacting the source."""
    with _make_store(tmp_path) as store:
        pid = _create_full_run(store)["pred_id"]
        store.array_store.save_batch([{
            "prediction_id": pid, "dataset_name": "wheat", "y_pred": np.ones((100, 2)),
            "y_true": np.full((100, 2), np.nan), "spectra": np.ones((100, 2, 5)),
            "sample_metadata": {"group": ["A"] * 100, "temperature": [np.nan] * 100},
            "result_metadata": {"target_names": ["a", "b"], "target_mask": [[False, False]] * 100},
        }])
        store.array_store.delete_batch({pid})
        tombstones = store.array_store.arrays_dir / "_tombstones.json"
    before = tombstones.read_bytes()
    assert WorkspaceStore._qualify_migration_arrays(tmp_path / "workspace") == 1
    assert tombstones.read_bytes() == before


def test_migration_arrays_require_dataset_identity(tmp_path: Path) -> None:
    """A shared sanitized filename does not establish dataset identity."""
    with _make_store(tmp_path) as store:
        prediction_id = _create_full_run(store, dataset_name="winter wheat")["pred_id"]
        store.array_store.save_batch([{"prediction_id": prediction_id, "dataset_name": "winter_wheat", "y_pred": np.ones(100)}])
    with pytest.raises(ValueError, match=f"Unexpected dataset.*{prediction_id}"):
        WorkspaceStore._qualify_migration_arrays(tmp_path / "workspace")


def test_migration_arrays_refuse_unreadable_file(tmp_path: Path) -> None:
    """Normal reads tolerate a broken file, but offline qualification must surface it."""
    with _make_store(tmp_path) as store:
        prediction_id = _create_full_run(store)["pred_id"]
        (store.array_store.arrays_dir / "wheat.parquet").write_bytes(b"broken")
        assert "y_pred" not in store.get_prediction(prediction_id, load_arrays=True)
    with pytest.raises(ValueError, match="Cannot read prediction arrays.*wheat"):
        WorkspaceStore._qualify_migration_arrays(tmp_path / "workspace", metadata_only_ids={prediction_id})


# =========================================================================
# test_top_predictions
# =========================================================================


class TestTopPredictions:
    """Top-N with group_by, ascending/descending."""

    def test_top_predictions(self, tmp_path):
        """Top-N ranking returns correct order."""
        store = _make_store(tmp_path)
        run_id = store.begin_run("run", config={}, datasets=[])
        pid = store.begin_pipeline(run_id, "p", {}, [], "wheat", "h")
        cid = store.save_chain(pid, [{"step_idx": 0, "operator_class": "M", "params": {}, "artifact_id": None, "stateless": True}], 0, "M", "", "per_fold", {}, {})

        # Create predictions with different val_scores (unique fold_id per row)
        for i in range(20):
            store.save_prediction(
                pipeline_id=pid,
                chain_id=cid,
                dataset_name="wheat",
                model_name="PLS",
                model_class="PLS" if i < 10 else "Ridge",
                fold_id=f"f{i}",
                partition="val",
                val_score=float(i),
                test_score=float(i),
                train_score=float(i),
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

        # Top 5 ascending (lower is better)
        df = store.top_predictions(5, metric="val_score", ascending=True)
        assert len(df) == 5
        scores = df["val_score"].to_list()
        assert scores == sorted(scores)

        # Top 5 descending (higher is better)
        df = store.top_predictions(5, metric="val_score", ascending=False)
        assert len(df) == 5
        scores = df["val_score"].to_list()
        assert scores == sorted(scores, reverse=True)

        store.close()

    def test_top_predictions_with_group_by(self, tmp_path):
        """Top-N per group."""
        store = _make_store(tmp_path)
        run_id = store.begin_run("run", config={}, datasets=[])
        pid = store.begin_pipeline(run_id, "p", {}, [], "wheat", "h")
        cid = store.save_chain(pid, [{"step_idx": 0, "operator_class": "M", "params": {}, "artifact_id": None, "stateless": True}], 0, "M", "", "per_fold", {}, {})

        # 5 PLS + 5 Ridge predictions (unique fold_id per row)
        for i in range(10):
            model = "PLS" if i < 5 else "Ridge"
            store.save_prediction(
                pipeline_id=pid,
                chain_id=cid,
                dataset_name="wheat",
                model_name=model,
                model_class=model,
                fold_id=f"f{i}",
                partition="val",
                val_score=float(i),
                test_score=0.0,
                train_score=0.0,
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

        # Top 2 per model_class
        df = store.top_predictions(2, group_by="model_class", ascending=True)
        # Should have 2 PLS + 2 Ridge = 4 rows
        assert len(df) == 4

        store.close()

    def test_top_predictions_with_dataset_filter(self, tmp_path):
        """Top-N with dataset filter."""
        store = _make_store(tmp_path)
        run_id = store.begin_run("run", config={}, datasets=[])
        pid = store.begin_pipeline(run_id, "p", {}, [], "wheat", "h")
        cid = store.save_chain(pid, [{"step_idx": 0, "operator_class": "M", "params": {}, "artifact_id": None, "stateless": True}], 0, "M", "", "per_fold", {}, {})

        for i in range(10):
            ds = "wheat" if i < 5 else "corn"
            store.save_prediction(
                pipeline_id=pid,
                chain_id=cid,
                dataset_name=ds,
                model_name="PLS",
                model_class="PLS",
                fold_id=f"f{i}",
                partition="val",
                val_score=float(i),
                test_score=0.0,
                train_score=0.0,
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

        df = store.top_predictions(3, dataset_name="wheat")
        assert len(df) == 3
        assert all(ds == "wheat" for ds in df["dataset_name"].to_list())

        store.close()


# =========================================================================
# test_artifact_dedup
# =========================================================================


class TestArtifactDedup:
    """Save same binary twice -> same artifact_id, ref_count=2."""

    def test_artifact_dedup(self, tmp_path):
        """Content-addressed deduplication increments ref_count."""
        store = _make_store(tmp_path)
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler()
        scaler.mean_ = np.array([1.0, 2.0, 3.0])
        scaler.scale_ = np.array([0.5, 0.5, 0.5])

        aid1 = store.save_artifact(scaler, "sklearn.StandardScaler", "transformer", "joblib")
        aid2 = store.save_artifact(scaler, "sklearn.StandardScaler", "transformer", "joblib")

        assert aid1 == aid2

        # Check ref_count
        conn = store._ensure_open()
        result = conn.execute("SELECT ref_count FROM artifacts WHERE artifact_id = ?", [aid1]).fetchone()
        assert result[0] == 2

        store.close()


# =========================================================================
# test_artifact_gc
# =========================================================================


class TestArtifactGC:
    """Delete chain -> ref_count decrements -> gc removes file."""

    def test_artifact_gc(self, tmp_path):
        """Artifact garbage collection removes orphaned files."""
        store = _make_store(tmp_path)
        from sklearn.preprocessing import MinMaxScaler

        scaler = MinMaxScaler()
        scaler.data_min_ = np.array([0.0])
        scaler.data_max_ = np.array([1.0])

        aid = store.save_artifact(scaler, "sklearn.MinMaxScaler", "transformer", "joblib")
        artifact_path = store.get_artifact_path(aid)
        assert artifact_path.exists()

        # Decrement ref_count to 0
        conn = store._ensure_open()
        conn.execute("UPDATE artifacts SET ref_count = 0 WHERE artifact_id = ?", [aid])

        # GC should remove the file
        removed = store.gc_artifacts()
        assert removed == 1
        assert not artifact_path.exists()

        store.close()


# =========================================================================
# test_log_step
# =========================================================================


class TestLogStep:
    """Log events; query per pipeline; aggregate per run."""

    def test_log_step(self, tmp_path):
        """Log step events and query them."""
        store = _make_store(tmp_path)
        run_id = store.begin_run("run", config={}, datasets=[])
        pid = store.begin_pipeline(run_id, "p", {}, [], "ds", "h")

        store.log_step(pid, 0, "MinMaxScaler", "start", message="Starting")
        store.log_step(pid, 0, "MinMaxScaler", "end", duration_ms=42, message="Done")
        store.log_step(pid, 1, "PLSRegression", "start")
        store.log_step(pid, 1, "PLSRegression", "end", duration_ms=150)
        store.log_step(pid, 2, "Validator", "warning", message="Low R2", level="warning")

        # Pipeline log
        df = store.get_pipeline_log(pid)
        assert isinstance(df, pl.DataFrame)
        assert len(df) == 5

        # Run log summary
        summary = store.get_run_log_summary(run_id)
        assert isinstance(summary, pl.DataFrame)
        assert len(summary) == 1
        row = summary.row(0, named=True)
        assert row["log_count"] == 5
        assert row["warning_count"] == 1
        assert row["total_duration_ms"] == 192  # 42 + 150

        store.close()

    def test_log_with_details(self, tmp_path):
        """Log step with structured details."""
        store = _make_store(tmp_path)
        run_id = store.begin_run("run", config={}, datasets=[])
        pid = store.begin_pipeline(run_id, "p", {}, [], "ds", "h")

        store.log_step(
            pid,
            0,
            "Scaler",
            "end",
            duration_ms=10,
            details={"transform_shape": [100, 200]},
            level="info",
        )

        df = store.get_pipeline_log(pid)
        assert len(df) == 1

        store.close()


# =========================================================================
# test_delete_cascade
# =========================================================================


class TestDeleteCascade:
    """Delete run -> pipelines, chains, predictions, arrays deleted."""

    def test_delete_cascade(self, tmp_path):
        """Deleting a run cascades to all dependents."""
        store = _make_store(tmp_path)
        ids = _create_full_run(store)

        # Save arrays too
        store.array_store.save_batch(
            [
                {
                    "prediction_id": ids["pred_id"],
                    "dataset_name": "wheat",
                    "model_name": "PLSRegression",
                    "fold_id": "fold_0",
                    "partition": "val",
                    "metric": "rmse",
                    "val_score": 0.12,
                    "task_type": "regression",
                    "y_true": np.array([1.0, 2.0]),
                    "y_pred": np.array([1.1, 2.1]),
                }
            ]
        )

        # Also add a log entry
        store.log_step(ids["pipeline_id"], 0, "Scaler", "end", duration_ms=10)

        # Delete
        total_deleted = store.delete_run(ids["run_id"])
        assert total_deleted > 0

        # Verify everything is gone
        assert store.get_run(ids["run_id"]) is None
        assert store.get_pipeline(ids["pipeline_id"]) is None
        assert store.get_chain(ids["chain_id"]) is None
        assert store.get_prediction(ids["pred_id"]) is None

        # Check SQLite tables are empty
        conn = store._ensure_open()
        for table in ["runs", "pipelines", "chains", "predictions", "logs"]:
            count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            assert count == 0, f"{table} should be empty after delete_run"

        # Verify arrays are tombstoned (cleaned by compact)
        store.array_store.compact("wheat")
        assert store.array_store.load_single(ids["pred_id"], dataset_name="wheat") is None

        store.close()

    def test_delete_prediction(self, tmp_path):
        """Delete a single prediction and its arrays."""
        store = _make_store(tmp_path)
        ids = _create_full_run(store)

        store.array_store.save_batch(
            [
                {
                    "prediction_id": ids["pred_id"],
                    "dataset_name": "wheat",
                    "model_name": "PLSRegression",
                    "fold_id": "fold_0",
                    "partition": "val",
                    "metric": "rmse",
                    "val_score": 0.12,
                    "task_type": "regression",
                    "y_true": np.array([1.0]),
                    "y_pred": np.array([1.1]),
                }
            ]
        )

        result = store.delete_prediction(ids["pred_id"])
        assert result is True

        assert store.get_prediction(ids["pred_id"]) is None

        # Trying again returns False
        result = store.delete_prediction(ids["pred_id"])
        assert result is False

        store.close()

    def test_delete_prediction_group_prunes_empty_chain_pipeline_and_artifact(self, tmp_path):
        """Deleting the last fold group removes the empty chain and pipeline."""
        store = _make_store(tmp_path)
        ids = _create_full_run(store)

        artifact_path = store.get_artifact_path(ids["artifact_id"])
        assert artifact_path.exists()

        summary = store._delete_predictions_matching(
            chain_id=ids["chain_id"],
            fold_id="fold_0",
        )

        assert summary["deleted_predictions"] == 1
        assert summary["deleted_chains"] == 1
        assert summary["deleted_pipelines"] == 1
        assert summary["deleted_artifacts"] == 1
        assert store.get_prediction(ids["pred_id"]) is None
        assert store.get_chain(ids["chain_id"]) is None
        assert store.get_pipeline(ids["pipeline_id"]) is None
        assert store.get_run(ids["run_id"]) is not None
        assert not artifact_path.exists()

        store.close()

    def test_delete_prediction_group_updates_surviving_chain_summary(self, tmp_path):
        """Deleting one fold group refreshes the remaining chain summary."""
        store = _make_store(tmp_path)
        ids = _create_full_run(store)

        final_pred_id = store.save_prediction(
            pipeline_id=ids["pipeline_id"],
            chain_id=ids["chain_id"],
            dataset_name="wheat",
            model_name="PLSRegression",
            model_class="sklearn.cross_decomposition.PLSRegression",
            fold_id="final",
            partition="test",
            val_score=None,
            test_score=0.09,
            train_score=0.07,
            metric="rmse",
            task_type="regression",
            n_samples=100,
            n_features=200,
            scores={"test": {"rmse": 0.09}, "train": {"rmse": 0.07}},
            best_params={"n_components": 10},
            branch_id=None,
            branch_name=None,
            exclusion_count=0,
            exclusion_rate=0.0,
            preprocessings="MinMax",
            refit_context="standalone",
        )
        assert final_pred_id
        store.update_chain_summary(ids["chain_id"])

        summary = store._delete_predictions_matching(
            chain_id=ids["chain_id"],
            fold_id="final",
        )

        assert summary["deleted_predictions"] == 1
        assert summary["deleted_chains"] == 0
        assert summary["updated_chains"] == 1

        chain_df = store.query_chain_summaries(chain_id=ids["chain_id"])
        assert len(chain_df) == 1
        row = chain_df.row(0, named=True)
        assert row["cv_fold_count"] == 1
        assert row["cv_val_score"] == pytest.approx(0.12)
        assert row["final_test_score"] is None

        store.close()

    def test_delete_dataset_predictions_keeps_shared_artifact_until_last_reference(self, tmp_path):
        """Dataset deletion must not remove an artifact that is still referenced elsewhere."""
        store = _make_store(tmp_path)
        wheat_ids = _create_full_run(store, dataset_name="wheat")
        barley_ids = _create_full_run(store, dataset_name="barley")

        assert wheat_ids["artifact_id"] == barley_ids["artifact_id"]
        artifact_path = store.get_artifact_path(wheat_ids["artifact_id"])
        assert artifact_path.exists()

        wheat_summary = store._delete_predictions_matching(dataset_name="wheat")

        assert wheat_summary["deleted_predictions"] == 1
        assert wheat_summary["deleted_chains"] == 1
        assert wheat_summary["deleted_pipelines"] == 1
        assert wheat_summary["deleted_artifacts"] == 0
        assert store.get_prediction(wheat_ids["pred_id"]) is None
        assert store.get_chain(wheat_ids["chain_id"]) is None
        assert store.get_pipeline(wheat_ids["pipeline_id"]) is None
        assert store.get_prediction(barley_ids["pred_id"]) is not None
        assert store.get_chain(barley_ids["chain_id"]) is not None
        assert artifact_path.exists()

        barley_summary = store._delete_predictions_matching(dataset_name="barley")

        assert barley_summary["deleted_predictions"] == 1
        assert barley_summary["deleted_chains"] == 1
        assert barley_summary["deleted_pipelines"] == 1
        assert barley_summary["deleted_artifacts"] == 1
        assert not artifact_path.exists()

        store.close()


# =========================================================================
# test_export_chain_n4a
# =========================================================================


class TestExportChainN4a:
    """Export chain -> valid .n4a ZIP with manifest + artifacts."""

    def test_export_chain_n4a(self, tmp_path):
        """Exported .n4a is a valid ZIP with manifest.json and chain.json."""
        store = _make_store(tmp_path)
        ids = _create_full_run(store)

        output = tmp_path / "model.n4a"
        result_path = store.export_chain(ids["chain_id"], output)

        assert result_path.exists()
        assert result_path.suffix == ".n4a"

        # Verify host container contents
        with open_n4a_source(result_path) as source:
            zf = source.require_host()
            names = zf.namelist()
            assert BUNDLE_MANIFEST_MEMBER in names
            assert "chain.json" in names

            # Check manifest
            manifest = zf.bundle_manifest
            assert manifest["chain_id"] == ids["chain_id"]
            assert "model_class" in manifest
            assert "exported_at" in manifest

            # Check chain
            chain_data = zf.read_json("chain.json")
            assert "steps" in chain_data
            assert "fold_artifacts" in chain_data

            # Check artifacts are included
            artifact_files = [n for n in names if n.startswith("artifacts/")]
            assert len(artifact_files) > 0

        store.close()

    def test_export_chain_n4a_includes_relation_replay_manifest(self, tmp_path):
        """Optional relation replay manifests are exported additively."""
        store = _make_store(tmp_path)
        ids = _create_full_run(store)
        relation_manifest = build_relation_replay_manifest(
            representation_plan=RepresentationPlan("sample_aggregate"),
            extra_fingerprints={"relation": "abc123"},
        )

        output = tmp_path / "model.n4a"
        result_path = store.export_chain(
            ids["chain_id"],
            output,
            relation_replay_manifest=relation_manifest,
        )

        with open_n4a_source(result_path) as source:
            zf = source.require_host()
            names = zf.namelist()
            assert "relation_replay_manifest.json" in names
            manifest = zf.bundle_manifest
            relation_ref = manifest["relation_replay_manifest"]
            assert relation_ref["path"] == "relation_replay_manifest.json"
            assert relation_ref["fingerprint"] == relation_manifest.fingerprint()
            relation_payload = zf.read_json("relation_replay_manifest.json")
            assert relation_payload["representation_plan"]["representation"] == "sample_aggregate"
            assert relation_payload["extra_fingerprints"] == {"relation": "abc123"}

        store.close()

    def test_export_chain_not_found(self, tmp_path):
        """Exporting a nonexistent chain raises KeyError."""
        store = _make_store(tmp_path)
        with pytest.raises(KeyError):
            store.export_chain("nonexistent", tmp_path / "out.n4a")
        store.close()


# =========================================================================
# test_export_pipeline_config
# =========================================================================


class TestExportPipelineConfig:
    """Export pipeline config -> valid JSON."""

    def test_export_pipeline_config(self, tmp_path):
        """Exported pipeline config is valid JSON matching expanded_config."""
        store = _make_store(tmp_path)
        ids = _create_full_run(store)

        output = tmp_path / "config.json"
        result_path = store.export_pipeline_config(ids["pipeline_id"], output)

        assert result_path.exists()
        assert result_path.suffix == ".json"

        content = json.loads(result_path.read_text())
        assert isinstance(content, list)
        assert len(content) == 2

        store.close()

    def test_export_pipeline_config_not_found(self, tmp_path):
        """Exporting a nonexistent pipeline raises KeyError."""
        store = _make_store(tmp_path)
        with pytest.raises(KeyError):
            store.export_pipeline_config("nonexistent", tmp_path / "out.json")
        store.close()


# =========================================================================
# test_export_run
# =========================================================================


class TestExportRun:
    """Export run -> valid YAML with all pipelines."""

    def test_export_run(self, tmp_path):
        """Exported run YAML contains run metadata and pipeline list."""
        store = _make_store(tmp_path)
        ids = _create_full_run(store)
        store.complete_pipeline(ids["pipeline_id"], 0.12, 0.15, "rmse", 500)
        store.complete_run(ids["run_id"], summary={"best_rmse": 0.12})

        output = tmp_path / "run.yaml"
        result_path = store.export_run(ids["run_id"], output)

        assert result_path.exists()
        assert result_path.suffix == ".yaml"

        with open(result_path) as f:
            data = yaml.safe_load(f)

        assert data["run_id"] == ids["run_id"]
        assert data["name"] == "test_run"
        assert data["status"] == "completed"
        assert "pipelines" in data
        assert len(data["pipelines"]) == 1
        assert data["pipelines"][0]["pipeline_id"] == ids["pipeline_id"]

        store.close()

    def test_export_run_not_found(self, tmp_path):
        """Exporting a nonexistent run raises KeyError."""
        store = _make_store(tmp_path)
        with pytest.raises(KeyError):
            store.export_run("nonexistent", tmp_path / "out.yaml")
        store.close()


# =========================================================================
# test_concurrent_read_write
# =========================================================================


class TestConcurrentReadWrite:
    """Two threads: one writing, one reading -> no corruption."""

    def test_concurrent_read_write(self, tmp_path):
        """Concurrent read and write threads do not corrupt data."""
        workspace = tmp_path / "workspace"

        # SQLite WAL allows concurrent readers but serialises writes.
        # Test that a single store can be used safely from multiple
        # threads (the connection serialises access via RLock).
        store = WorkspaceStore(workspace)
        errors = []

        def writer():
            try:
                for i in range(20):
                    run_id = store.begin_run(f"run_{i}", config={}, datasets=[])
                    store.complete_run(run_id, summary={"i": i})
            except Exception as e:
                errors.append(("writer", e))

        def reader():
            try:
                for _ in range(20):
                    store.list_runs()
            except Exception as e:
                errors.append(("reader", e))

        t1 = threading.Thread(target=writer)
        t2 = threading.Thread(target=reader)

        t1.start()
        t2.start()

        t1.join(timeout=30)
        t2.join(timeout=30)
        store.close()

        assert errors == [], f"Concurrent access errors: {errors}"


# =========================================================================
# test_empty_workspace
# =========================================================================


class TestEmptyWorkspace:
    """All queries return empty DataFrames on fresh store."""

    def test_empty_workspace(self, tmp_path):
        """Fresh store returns empty results for all queries."""
        store = _make_store(tmp_path)

        # Runs
        assert store.get_run("nonexistent") is None
        df = store.list_runs()
        assert isinstance(df, pl.DataFrame)
        assert len(df) == 0

        # Pipelines
        assert store.get_pipeline("nonexistent") is None
        df = store.list_pipelines()
        assert isinstance(df, pl.DataFrame)
        assert len(df) == 0

        # Predictions
        assert store.get_prediction("nonexistent") is None
        df = store.query_predictions()
        assert isinstance(df, pl.DataFrame)
        assert len(df) == 0

        df = store.top_predictions(10)
        assert isinstance(df, pl.DataFrame)
        assert len(df) == 0

        # Chains
        assert store.get_chain("nonexistent") is None
        df = store.get_chains_for_pipeline("nonexistent")
        assert isinstance(df, pl.DataFrame)
        assert len(df) == 0

        # Logs
        df = store.get_pipeline_log("nonexistent")
        assert isinstance(df, pl.DataFrame)
        assert len(df) == 0

        df = store.get_run_log_summary("nonexistent")
        assert isinstance(df, pl.DataFrame)
        assert len(df) == 0

        store.close()


# =========================================================================
# test_schema_creation (via WorkspaceStore)
# =========================================================================


class TestSchemaCreationViaStore:
    """Create store from scratch; verify all tables exist."""

    def test_schema_creation(self, tmp_path):
        """WorkspaceStore constructor creates all tables and the chain summary VIEW."""
        store = _make_store(tmp_path)
        conn = store._ensure_open()

        result = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name").fetchall()
        tables = sorted([row[0] for row in result])

        from nirs4all.pipeline.storage.store_schema import TABLE_NAMES

        assert tables == sorted(TABLE_NAMES)

        # Verify chain summary VIEW exists
        views = conn.execute("SELECT name FROM sqlite_master WHERE type = 'view'").fetchall()
        view_names = [row[0] for row in views]
        assert "v_chain_summary" in view_names

        store.close()

    def test_artifacts_directory_created(self, tmp_path):
        """WorkspaceStore constructor creates artifacts/ directory."""
        store = _make_store(tmp_path)
        artifacts_dir = tmp_path / "workspace" / "artifacts"
        assert artifacts_dir.exists()
        assert artifacts_dir.is_dir()
        store.close()

    def test_store_sqlite_file_created(self, tmp_path):
        """WorkspaceStore constructor creates store.sqlite file."""
        store = _make_store(tmp_path)
        db_path = tmp_path / "workspace" / "store.sqlite"
        assert db_path.exists()
        store.close()

    def test_wal_mode_active(self, tmp_path):
        """WorkspaceStore uses WAL journal mode for concurrent access."""
        import sqlite3

        store = _make_store(tmp_path)
        db_path = tmp_path / "workspace" / "store.sqlite"
        store.close()

        conn = sqlite3.connect(str(db_path))
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        conn.close()
        assert mode == "wal"

    def test_foreign_keys_enabled(self, tmp_path):
        """WorkspaceStore enables foreign key enforcement."""
        store = _make_store(tmp_path)
        conn = store._ensure_open()
        fk = conn.execute("PRAGMA foreign_keys").fetchone()[0]
        assert fk == 1
        store.close()


# =========================================================================
# test_export_predictions_parquet
# =========================================================================


class TestExportPredictionsParquet:
    """Export filtered predictions via Polars write_parquet."""

    def test_export_predictions_parquet(self, tmp_path):
        """Exported parquet is readable by Polars."""
        store = _make_store(tmp_path)
        ids = _create_full_run(store)

        output = tmp_path / "preds.parquet"
        result_path = store.export_predictions_parquet(output, dataset_name="wheat")

        assert result_path.exists()
        df = pl.read_parquet(result_path)
        assert len(df) == 1
        assert df["dataset_name"][0] == "wheat"

        store.close()

    def test_export_empty_predictions(self, tmp_path):
        """Exporting with no matching predictions produces an empty parquet."""
        store = _make_store(tmp_path)
        output = tmp_path / "empty.parquet"
        result_path = store.export_predictions_parquet(output)
        assert result_path.exists()
        df = pl.read_parquet(result_path)
        assert len(df) == 0
        store.close()


# =========================================================================
# test_artifact_load
# =========================================================================


class TestArtifactLoad:
    """Save and load artifact round-trip."""

    def test_artifact_save_load(self, tmp_path):
        """Artifact round-trip: save object, load back, verify equality."""
        store = _make_store(tmp_path)
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler()
        scaler.mean_ = np.array([1.0, 2.0, 3.0])
        scaler.scale_ = np.array([0.5, 0.5, 0.5])

        aid = store.save_artifact(scaler, "sklearn.StandardScaler", "transformer", "joblib")
        loaded = store.load_artifact(aid)

        assert type(loaded).__name__ == "StandardScaler"
        np.testing.assert_array_equal(loaded.mean_, scaler.mean_)
        np.testing.assert_array_equal(loaded.scale_, scaler.scale_)

        store.close()

    def test_load_unknown_artifact(self, tmp_path):
        """Loading an unknown artifact raises KeyError."""
        store = _make_store(tmp_path)
        with pytest.raises(KeyError):
            store.load_artifact("nonexistent")
        store.close()

    def test_get_artifact_path(self, tmp_path):
        """get_artifact_path returns a valid Path."""
        store = _make_store(tmp_path)
        from sklearn.preprocessing import MinMaxScaler

        aid = store.save_artifact(MinMaxScaler(), "sklearn.MinMaxScaler", "scaler", "joblib")
        path = store.get_artifact_path(aid)
        assert isinstance(path, Path)
        assert path.exists()

        store.close()

    def test_get_artifact_path_unknown(self, tmp_path):
        """get_artifact_path for unknown ID raises KeyError."""
        store = _make_store(tmp_path)
        with pytest.raises(KeyError):
            store.get_artifact_path("nonexistent")
        store.close()


# =========================================================================
# test_close
# =========================================================================


class TestClose:
    """Verify close and post-close behavior."""

    def test_close_idempotent(self, tmp_path):
        """close() can be called multiple times."""
        store = _make_store(tmp_path)
        store.close()
        store.close()  # Should not raise

    def test_operations_after_close_raise(self, tmp_path):
        """Operations after close raise RuntimeError."""
        store = _make_store(tmp_path)
        store.close()
        with pytest.raises(RuntimeError):
            store.begin_run("test", config={}, datasets=[])

    def test_closed_store_is_not_retained_by_atexit(self, tmp_path):
        """Closing a store unregisters its atexit hook so notebooks do not leak stores."""
        store = _make_store(tmp_path)
        store_ref = weakref.ref(store)

        store.close()
        del store
        gc.collect()

        assert store_ref() is None

    def test_unclosed_store_is_not_retained_by_atexit(self, tmp_path):
        """The atexit hook keeps only a weak reference to the store."""
        store = _make_store(tmp_path)
        store_ref = weakref.ref(store)

        del store
        gc.collect()

        assert store_ref() is None


# =========================================================================
# test_tuning_results
# =========================================================================


class TestTuningResults:
    """Persist and reload native DAG-ML tuning results."""

    def test_save_and_load_tuning_result_by_id_and_fingerprint(self, tmp_path):
        """TuningResult round-trips through the workspace store with fingerprint checks."""
        store = _make_store(tmp_path)
        ids = _create_full_run(store)
        result = _make_tuning_result()

        tuning_id = store.save_tuning_result(
            result,
            name="pls hpo",
            run_id=ids["run_id"],
            pipeline_id=ids["pipeline_id"],
            chain_id=ids["chain_id"],
            tuning_id="tune-main",
            metadata={"purpose": "unit-test"},
        )
        restored = store.load_tuning_result(tuning_id)
        restored_by_fingerprint = store.load_tuning_result(result.fingerprint)

        assert tuning_id == "tune-main"
        assert restored.to_dict() == result.to_dict()
        assert restored_by_fingerprint.to_dict() == result.to_dict()
        store.close()

    def test_list_tuning_results(self, tmp_path):
        """Persisted TuningResult rows are listable for CLI/workspace inspection."""
        store = _make_store(tmp_path)
        first = _make_tuning_result()
        second = TuningResult(
            tuning=first.tuning,
            best_params={"model.n_components": 3},
            best_value=0.2,
            trials=first.trials,
            optimizer="optuna",
        )

        store.save_tuning_result(first, tuning_id="tune-a", name="first tuning")
        store.save_tuning_result(second, tuning_id="tune-b", name="second tuning")

        rows = store.list_tuning_results(limit=10).to_dicts()

        assert {row["tuning_id"] for row in rows} == {"tune-a", "tune-b"}
        assert {row["result_fingerprint"] for row in rows} == {first.fingerprint, second.fingerprint}
        assert all(row["engine"] == "optuna" for row in rows)
        store.close()

    def test_save_tuning_result_metadata_is_strict_json_native(self, tmp_path):
        """Workspace tuning metadata is not silently stringified."""
        store = _make_store(tmp_path)
        result = _make_tuning_result()

        tuning_id = store.save_tuning_result(
            result,
            tuning_id="tune-json",
            metadata={"site": "north", "nested": {"ok": [1, True, None]}},
        )
        rows = store.list_tuning_results(limit=10).to_dicts()

        assert tuning_id == "tune-json"
        assert json.loads(rows[0]["metadata"]) == {"site": "north", "nested": {"ok": [1, True, None]}}

        for metadata, message in (
            ({" bad": 1}, "save_tuning_result.metadata keys must be canonical non-empty strings"),
            ({"bad": object()}, r"save_tuning_result.metadata\[bad\] must be JSON-native"),
            ({"bad": float("nan")}, r"save_tuning_result.metadata\[bad\] must be JSON-native and finite"),
            ({"bad": (1, 2)}, r"save_tuning_result.metadata\[bad\] must be JSON-native"),
        ):
            with pytest.raises(ValueError, match=message):
                store.save_tuning_result(result, metadata=metadata)
        store.close()

    def test_save_tuning_result_rejects_coercive_tuning_ids(self, tmp_path):
        """Caller-provided workspace tuning ids are strict identifiers, not display labels."""
        store = _make_store(tmp_path)
        result = _make_tuning_result()

        generated = store.save_tuning_result(result)
        assert isinstance(generated, str)
        assert generated

        for tuning_id in ("", " tune-main ", "bad\x00id", 123):
            with pytest.raises(ValueError, match="save_tuning_result.tuning_id must be a canonical non-empty string"):
                store.save_tuning_result(result, tuning_id=tuning_id)  # type: ignore[arg-type]
        store.close()

    def test_save_tuning_result_rejects_wrong_type(self, tmp_path):
        """Only typed TuningResult objects can be persisted."""
        store = _make_store(tmp_path)
        with pytest.raises(TypeError, match="TuningResult"):
            store.save_tuning_result({"not": "typed"})
        store.close()


# =========================================================================
# test_vacuum
# =========================================================================


class TestVacuum:
    """Verify vacuum runs without error."""

    def test_vacuum(self, tmp_path):
        """vacuum() executes without raising."""
        store = _make_store(tmp_path)
        ids = _create_full_run(store)
        store.delete_run(ids["run_id"])
        store.vacuum()  # Should not raise
        store.close()


# =========================================================================
# test_list_runs
# =========================================================================


class TestListRuns:
    """Verify list_runs filtering."""

    def test_list_runs_by_status(self, tmp_path):
        """Filter runs by status."""
        store = _make_store(tmp_path)

        r1 = store.begin_run("run1", config={}, datasets=[])
        r2 = store.begin_run("run2", config={}, datasets=[])
        store.complete_run(r1, summary={})

        df = store.list_runs(status="completed")
        assert len(df) == 1
        assert df["run_id"][0] == r1

        df = store.list_runs(status="running")
        assert len(df) == 1
        assert df["run_id"][0] == r2

        store.close()

    def test_list_runs_pagination(self, tmp_path):
        """Pagination with limit and offset."""
        store = _make_store(tmp_path)

        for i in range(10):
            store.begin_run(f"run_{i}", config={}, datasets=[])

        df = store.list_runs(limit=3, offset=0)
        assert len(df) == 3

        df = store.list_runs(limit=3, offset=7)
        assert len(df) == 3

        df = store.list_runs(limit=100, offset=0)
        assert len(df) == 10

        store.close()

    def test_list_runs_by_dataset(self, tmp_path):
        """Filter runs by dataset name in datasets JSON."""
        store = _make_store(tmp_path)

        store.begin_run("run1", config={}, datasets=[{"name": "wheat"}])
        store.begin_run("run2", config={}, datasets=[{"name": "corn"}])
        store.begin_run("run3", config={}, datasets=[{"name": "wheat"}, {"name": "corn"}])

        df = store.list_runs(dataset="wheat")
        assert len(df) == 2  # run1 and run3

        store.close()

    def test_run_timestamps_are_datetimes(self, tmp_path):
        """SQLite reads preserve timestamp columns as datetime objects."""
        store = _make_store(tmp_path)

        run_id = store.begin_run("run1", config={}, datasets=[])
        run = store.get_run(run_id)
        assert run is not None
        assert isinstance(run["created_at"], datetime)

        df = store.list_runs()
        assert len(df) == 1
        assert isinstance(df["created_at"][0], datetime)

        store.close()


# =========================================================================
# test_sql_injection_guard
# =========================================================================


class TestSQLInjectionGuard:
    """Verify that metric and group_by parameters are validated."""

    def test_invalid_metric_rejected(self, tmp_path):
        """top_predictions rejects invalid metric column names."""
        store = _make_store(tmp_path)
        with pytest.raises(ValueError, match="Invalid metric column"):
            store.top_predictions(5, metric="val_score; DROP TABLE runs--")
        store.close()

    def test_invalid_group_by_rejected(self, tmp_path):
        """top_predictions rejects invalid group_by column names."""
        store = _make_store(tmp_path)
        with pytest.raises(ValueError, match="Invalid group_by column"):
            store.top_predictions(5, group_by="1; DROP TABLE runs--")
        store.close()
