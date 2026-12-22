"""Check Core workspace reader lifetime and retain historical SQLite witnesses."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
from nirs4all_core import native_workspace
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.api.result import PredictResult, RunResult
from nirs4all.data import SpectroDataset
from nirs4all.data.predictions import Predictions
from nirs4all.pipeline.storage.workspace_store import WorkspaceStore

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_store(tmp_path: Path) -> WorkspaceStore:
    """Create a WorkspaceStore rooted at *tmp_path*."""
    return WorkspaceStore(tmp_path / "workspace")


def _setup_store_hierarchy(store: WorkspaceStore, dataset_name: str = "wheat") -> tuple[str, str, str]:
    """Create run -> pipeline -> chain hierarchy.

    Returns:
        Tuple of (run_id, pipeline_id, chain_id).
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
    return run_id, pipeline_id, chain_id


def _add_predictions_and_flush(store: WorkspaceStore, n: int = 10, dataset_name: str = "wheat") -> Predictions:
    """Create predictions, add entries, flush to store, and return the Predictions."""
    _run_id, pipeline_id, chain_id = _setup_store_hierarchy(store, dataset_name)
    preds = Predictions(store=store)
    for i in range(n):
        preds.add_prediction(
            dataset_name=dataset_name,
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
            y_pred=np.array([1.1, 2.1, 3.1, 4.1, 5.1]),
            val_score=0.1 * (i + 1),
            test_score=0.12 * (i + 1),
            train_score=0.08 * (i + 1),
            metric="rmse",
            task_type="regression",
            n_samples=5,
            n_features=100,
        )
    preds.flush(pipeline_id=pipeline_id, chain_id=chain_id)
    return preds


def _native_run(path, name="wheat", *, variants=1, retain=False):
    x = np.random.default_rng(42).normal(size=(30, 4)).astype(np.float32)
    y = (x[:, 0] + x[:, 1] ** 2 + (10 if name == "corn" else 0)).astype(np.float32)
    data = SpectroDataset(name)
    data.set_task_type("regression")
    data.add_samples(x[:25], {"partition": "train"})
    data.add_samples(x[25:], {"partition": "test"})
    data.add_targets(y)
    models = [Ridge(i + 1) for i in range(variants)]
    model = models[0] if variants == 1 else {"model": {"_or_": models}}
    return nirs4all.run(
        [KFold(5), model], data, engine="dag-ml", workspace_path=path,
        save_artifacts=retain, save_charts=False, verbose=0,
    ), x, y


@pytest.fixture
def native_project(tmp_path):
    path = tmp_path / "workspace"
    native_workspace(path, "create", project_id="predictions-lifecycle")
    return path


def _snapshot(path):
    return {entry.relative_to(path): entry.read_bytes() for entry in path.rglob("*") if entry.is_file()}


def _observe_readers(monkeypatch):
    opened = []
    actual_open = WorkspaceStore.open_readonly

    def remember(cls, path):
        store = actual_open(path)
        # Exercise the actual pinned Core handle. Keep it alive so this test
        # can distinguish explicit release from garbage collection.
        assert store.query_chain_summaries().height > 0
        opened.append(store)
        return store

    monkeypatch.setattr(WorkspaceStore, "open_readonly", classmethod(remember))
    return opened


def _assert_closed(store):
    with pytest.raises(RuntimeError, match="workspace is closed"):
        store.query_chain_summaries()


def _assert_arrays(expected, actual):
    assert len(actual) == len(expected)
    by_id = {row["id"]: row for row in expected}
    assert {row["id"] for row in actual} == by_id.keys()
    for restored in actual:
        original = by_id[restored["id"]]
        for field in ("y_true", "y_pred", "sample_indices"):
            np.testing.assert_array_equal(restored[field], original[field])
        assert restored["metadata"]["physical_sample_id"] == original["metadata"]["physical_sample_id"]
        assert restored["chain_id"] == original["chain_id"]


# ===========================================================================
# T-01: RunResult does not maintain an open connection
# ===========================================================================


class TestRunResultLifecycle:
    """Workspace reads and temporary exports have separate lifetimes."""

    def test_chain_export_reopens_and_closes_store(self, native_project, tmp_path, monkeypatch):
        result, _, _ = _native_run(native_project, retain=True)
        try:
            chain = result.best["chain_id"]
            assert not hasattr(result, "_runner")
            catalog = native_workspace(native_project, "list", read_only=True)
            (entry,) = [row for row in catalog["result"]["runs"] if row["run_id"] == chain]
            source = native_project / "objects" / entry["members"]["host_state"]["sha256"]
            before = _snapshot(native_project)
            opened = _observe_readers(monkeypatch)

            def forbid_hydration(*args, **kwargs):
                pytest.fail("Workspace archive export hydrated fitted state")

            monkeypatch.setattr("joblib.load", forbid_hydration)
            output = tmp_path / "model.n4a"
            with pytest.raises(ValueError, match="does not belong to this result"):
                result.export(output, chain_id="foreign")
            assert not opened and not output.exists()
            with pytest.raises(NotImplementedError, match="n4a archives"):
                result.export(output, format="n4a.py", chain_id=chain)
            assert len(opened) == 1
            _assert_closed(opened[0])
            assert not output.exists()
            result.close()
            assert result.artifacts_path == native_project
            assert result.export(output, chain_id=chain) == output
            assert output.read_bytes() == source.read_bytes()
            assert len(opened) == 2 and opened[1] is not opened[0]
            _assert_closed(opened[1])
            assert _snapshot(native_project) == before
        finally:
            result.close()


    def test_context_cleans_only_temporary_exports(self, tmp_path: Path) -> None:
        saved = tmp_path / "saved"
        saved.mkdir()
        directory = TemporaryDirectory(dir=tmp_path)
        temporary = Path(directory.name)
        with RunResult(Predictions(), {}, _dagml_results_dir=temporary, _dagml_export_directory=directory) as result:
            assert temporary.is_dir()
        result.close()
        assert not temporary.exists()
        assert result._dagml_results_dir is None

        with RunResult(Predictions(), {}, _dagml_results_dir=saved) as durable:
            assert durable._dagml_results_dir == saved
        assert saved.is_dir()
        assert durable._dagml_results_dir == saved


# ===========================================================================
# T-02: Predictions.from_workspace() does not maintain an open connection
# ===========================================================================


class TestPredictionsConnectionLifecycle:
    """Verify the lifetime of a detached public Predictions table."""

    def test_from_workspace_no_open_store(self, native_project, monkeypatch):
        result, _, _ = _native_run(native_project, retain=True)
        with result:
            original = result.predictions.to_dicts()
        catalog = native_workspace(native_project, "list", read_only=True)
        (run,) = catalog["result"]["runs"]
        assert run["model_retained"]
        opened = _observe_readers(monkeypatch)

        def forbid_hydration(*args, **kwargs):
            pytest.fail("Predictions loading hydrated fitted state")

        monkeypatch.setattr("joblib.load", forbid_hydration)
        before = _snapshot(native_project)
        predictions = Predictions.from_workspace(native_project)
        assert len(opened) == 1
        _assert_closed(opened[0])
        assert predictions.num_predictions == len(original)
        predictions.close()
        _assert_arrays(original, predictions.to_dicts())
        assert len(opened) == 1 and _snapshot(native_project) == before


    def test_from_workspace_workspace_path_stored(self, native_project):
        result, _, _ = _native_run(native_project)
        with result:
            original = result.predictions.to_dicts()
        by_id = {row["id"]: row for row in original}
        # Detached predictions carry source provenance per row.
        with Predictions.from_workspace(native_project) as preds:
            for row in preds.to_dicts():
                assert row["workspace_path"] == str(native_project)
                assert row["result_metadata"]["workspace_run"] == by_id[row["id"]]["result_metadata"]["workspace_run"]


    def test_from_file_accepts_sqlite_suffix(self, tmp_path: Path) -> None:
        """_open_from_path treats .sqlite and .duckdb suffixes as DB files."""
        store = _make_store(tmp_path)
        _add_predictions_and_flush(store, n=2)
        store.close()

        ws = tmp_path / "workspace"

        # Verify from_file with directory path works (baseline)
        preds = Predictions.from_file(ws)
        assert preds.num_predictions == 2
        assert preds._store is None  # Closed after loading

        # Verify that .sqlite suffix is accepted by the path detection
        # code (it should derive workspace from parent).
        preds2 = Predictions()
        preds2._open_from_path(
            ws / "store.sqlite",
            load_arrays=False,
        )
        assert preds2.num_predictions == 2

    def test_store_stats_works_without_open_store(self, tmp_path: Path) -> None:
        """store_stats() re-opens the store temporarily in detached mode."""
        store = _make_store(tmp_path)
        _add_predictions_and_flush(store, n=5)
        store.close()

        preds = Predictions.from_workspace(tmp_path / "workspace")

        # store_stats() should work despite no open store
        stats = preds.store_stats()

        assert "db_file_bytes" in stats
        assert stats["db_file_bytes"] > 0
        assert "tables" in stats
        assert stats["tables"]["predictions"] == 5
        assert "arrays" in stats

        # After store_stats(), the store should still be closed
        assert preds._store is None

    def test_store_stats_detects_db_file(self, tmp_path: Path) -> None:
        """store_stats() finds the DB file regardless of name."""
        store = _make_store(tmp_path)
        _add_predictions_and_flush(store, n=2)
        store.close()

        preds = Predictions.from_workspace(tmp_path / "workspace")
        stats = preds.store_stats()
        assert stats["db_file_bytes"] > 0


# ===========================================================================
# T-03: Batch loading of arrays
# ===========================================================================


class TestBatchArrayLoading:
    """Verify detached array, metadata and prediction identity round trips."""

    def test_batch_loading_produces_correct_arrays(self, native_project):
        result, x, y = _native_run(native_project)
        with result:
            original = result.predictions.to_dicts()
        with Predictions.from_workspace(native_project) as preds:
            entries = preds.filter_predictions()
        _assert_arrays(original, entries)
        final, = [row for row in entries if row["partition"] == "test" and row["fold_id"] == "final"]
        expected = Ridge().fit(x[:25], y[:25]).predict(x[25:])
        assert np.ravel(final["y_true"]).shape == np.ravel(final["y_pred"]).shape == (5,)
        np.testing.assert_array_equal(final["sample_indices"], np.arange(25, 30))
        np.testing.assert_array_equal(np.ravel(final["y_true"]), y[25:])
        np.testing.assert_allclose(np.ravel(final["y_pred"]), expected, rtol=0, atol=1e-6)


    def test_batch_loading_preserves_spectral_replay_evidence(self, native_project):
        x = np.array([[1.0, 10.0], [2.0, 20.0]])
        result = PredictResult(
            y_pred=np.array([1.1, 1.9]), model_name="PLSRegression",
            sample_ids=["lot.10", "lot.20"], sample_indices=np.array([10, 20]),
        )
        tuning = {"source": "tuning.winner", "score_data_role": "hpo_objective_only", "score_data_used": False}
        evidence = {"X": "prediction_arrays.X", "predictor_bundle": "models/pls.n4a"}
        prediction_id = nirs4all.save_workspace_predict_result(
            native_project, result, dataset_name="dataset-a", X=x,
            metadata={"operator": "pipeline"},
            result_metadata={"robustness_evidence": evidence, "tuning_calibration_source": tuning},
        )
        one = nirs4all.load_workspace_predict_result(native_project, prediction_id)
        (batch,) = nirs4all.load_workspace_predict_results(native_project, dataset_name="dataset-a")
        for restored in (one, batch):
            np.testing.assert_array_equal(restored.y_pred, result.y_pred)
            np.testing.assert_array_equal(restored.metadata["X"], x)
            np.testing.assert_array_equal(restored.sample_indices, [10, 20])
            assert restored.sample_ids == ["lot.10", "lot.20"]
            assert restored.model_name == "PLSRegression"
            assert restored.metadata["operator"] == "pipeline"
            assert restored.metadata["result_metadata"]["robustness_evidence"] == evidence
            assert restored.tuning_calibration_source == tuning
            assert restored.spectral_replay_evidence_status["status"] == "ready_for_spectral_replay"
            assert restored.spectral_replay_evidence_status["predictor_bundle"] == "models/pls.n4a"
        catalog = native_workspace(native_project, "list", read_only=True)
        (descriptor,) = catalog["result"]["predictions"]
        assert descriptor["prediction_id"] == prediction_id
        assert {"prediction", "y_pred", "input_dataset", "X", "spectra"}.isdisjoint(descriptor)


    def test_batch_loading_multiple_datasets(self, native_project):
        original = []
        for name in ("wheat", "corn"):
            result, _, _ = _native_run(native_project, name)
            with result:
                original.extend(result.predictions.to_dicts())
        with Predictions.from_workspace(native_project) as all_preds:
            _assert_arrays(original, all_preds.to_dicts())
            for name in ("wheat", "corn"):
                expected = [row for row in original if row["dataset_name"] == name]
                _assert_arrays(expected, all_preds.filter_predictions(dataset_name=name))
                with Predictions.from_workspace(native_project, dataset_name=name) as selected:
                    _assert_arrays(expected, selected.to_dicts())


    def test_batch_loading_with_many_predictions(self, native_project):
        result, _, _ = _native_run(native_project, variants=12)
        with result:
            original = result.predictions.to_dicts()
        assert len(original) >= 120
        with Predictions.from_workspace(native_project) as preds:
            assert preds.num_predictions == len(original)
            _assert_arrays(original, preds.filter_predictions())


    def test_batch_loading_load_arrays_false(self, native_project):
        result, _, _ = _native_run(native_project)
        with result:
            original = result.predictions.to_dicts()
        with Predictions.from_workspace(native_project, load_arrays=False) as preds:
            assert preds.num_predictions == len(original)
            entries = preds.filter_predictions()
        assert {entry["id"] for entry in entries} == {entry["id"] for entry in original}
        for entry in entries:
            y_true, y_pred = entry.get("y_true"), entry.get("y_pred")
            assert y_true is None or len(y_true) == 0
            assert y_pred is None or len(y_pred) == 0
