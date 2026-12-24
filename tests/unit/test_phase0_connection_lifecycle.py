"""Check Core workspace reader lifetime through public prediction APIs."""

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
from nirs4all.workspace.compat import UnsupportedWorkspace

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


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
            result.close()
            assert result.artifacts_path == native_project
            assert result.export(output, chain_id=chain) == output
            assert output.read_bytes() == source.read_bytes()
            assert len(opened) == 1
            _assert_closed(opened[0])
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


    def test_from_file_reads_native_directory_and_its_database_file(self, native_project, monkeypatch):
        result, _, _ = _native_run(native_project)
        with result:
            original = result.predictions.to_dicts()
        opened = _observe_readers(monkeypatch)
        before = _snapshot(native_project)

        with Predictions.from_file(native_project) as preds:
            _assert_arrays(original, preds.to_dicts())
        assert len(opened) == 1
        _assert_closed(opened[0])
        assert _snapshot(native_project) == before

        # The database file stands for its workspace, as in SDK 1.10.0.
        with Predictions.from_file(native_project / "catalog.sqlite") as preds:
            _assert_arrays(original, preds.to_dicts())
        assert _snapshot(native_project) == before

        for filename, reason in (("store.sqlite", "nirs4all 1.10 or an earlier version wrote it"), ("store.duckdb", "DuckDB workspaces are unsupported")):
            candidate = native_project.parent / Path(filename).suffix[1:] / filename
            candidate.parent.mkdir()
            candidate.write_bytes(b"retired database file")
            with pytest.raises(UnsupportedWorkspace, match=reason):
                Predictions.from_file(candidate, load_arrays=False)
            with pytest.raises(UnsupportedWorkspace, match=f"{reason}.*Rename this folder"):
                nirs4all.predict(chain_id="chain", workspace_path=candidate.parent, data=np.zeros((2, 5)))
            assert candidate.read_bytes() == b"retired database file"
        assert _snapshot(native_project) == before

    def test_detached_prediction_count_agrees_with_pinned_reader(self, native_project, monkeypatch):
        result, _, _ = _native_run(native_project)
        with result:
            original = result.predictions.to_dicts()
        before = _snapshot(native_project)
        opened = _observe_readers(monkeypatch)

        with Predictions.from_workspace(native_project, load_arrays=False) as predictions:
            assert len(opened) == 1
            _assert_closed(opened[0])
            assert predictions.num_predictions == len(original)
            assert {row["id"] for row in predictions.to_dicts()} == {row["id"] for row in original}
            with WorkspaceStore.open_readonly(native_project) as reader:
                records = list(reader.iter_prediction_records(load_arrays=False))
                assert {row["prediction_id"] for row in records} == {row["id"] for row in original}
            _assert_closed(reader)
        assert len(opened) == 2
        assert _snapshot(native_project) == before

    def test_detached_reader_keeps_the_verified_object_inventory(self, native_project):
        result, _, _ = _native_run(native_project)
        with result:
            ids = {row["id"] for row in result.predictions.to_dicts()}
        before = _snapshot(native_project)
        with Predictions.from_workspace(native_project) as detached:
            assert {row["id"] for row in detached.to_dicts()} == ids
        receipt = native_workspace(native_project, "verify_objects", read_only=True)
        objects = [data for path, data in before.items() if path.parts[0] == "objects"]
        assert objects and all(objects)
        assert receipt["result"] == {"object_count": len(objects), "total_bytes": sum(map(len, objects))}
        assert _snapshot(native_project) == before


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
