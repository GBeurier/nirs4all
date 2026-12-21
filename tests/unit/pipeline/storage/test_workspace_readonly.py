"""Real workspace readers preserve data and see consistent committed WAL state."""

import sqlite3

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from nirs4all.pipeline.storage.array_store import ArrayStore
from nirs4all.pipeline.storage.workspace_store import WorkspaceStore


def test_readonly_store_predictions_arrays_and_wal_snapshot(tmp_path):
    import nirs4all

    X = np.random.default_rng(18).normal(size=(30, 5))
    with nirs4all.run([KFold(3), Ridge()], (X, X[:, 0]), workspace_path=tmp_path, save_charts=False, verbose=0) as run:
        assert run.num_predictions > 0
    with WorkspaceStore(tmp_path) as writer:
        with WorkspaceStore.open_readonly(tmp_path) as reader:
            assert reader.query_predictions().height > 0
            assert reader.query_chain_summaries().height == 1
            prediction_id = reader.query_predictions(partition="val")["prediction_id"][0]
            prediction = reader.get_prediction(prediction_id, load_arrays=True)
            assert prediction is not None and np.isfinite(prediction["y_pred"]).all()
            original_count = reader.list_runs().height
            writer.begin_run("Concurrent", {}, [])
            assert reader.list_runs().height == original_count
        with WorkspaceStore.open_readonly(tmp_path) as reader:
            assert reader.list_runs().height == original_count + 1
            expected = reader.query_predictions().select("prediction_id", "n_samples")
    # Inspect the closed sidecars without opening another SQLite WAL reader.
    before = {p.name: p.read_bytes() for p in tmp_path.glob("store.sqlite*")}
    arrays = ArrayStore(tmp_path, read_only=True).load_batch(expected["prediction_id"].to_list())
    assert len(arrays) == expected.height
    for key, count in expected.iter_rows():
        assert len(arrays[key]["y_pred"]) == count
        assert len(arrays[key]["y_true"]) == count
    np.testing.assert_array_equal(arrays[prediction_id]["y_pred"], prediction["y_pred"])
    assert {p.name: p.read_bytes() for p in tmp_path.glob("store.sqlite*")} == before


def test_readonly_store_never_initializes_or_reconciles_files(tmp_path, monkeypatch):
    import nirs4all.pipeline.storage.workspace_store as module

    with WorkspaceStore(tmp_path):
        pass
    (tmp_path / "artifacts").rmdir()
    sentinel = tmp_path / "arrays" / "writer.parquet.tmp"
    sentinel.write_bytes(b"uncommitted arrays")
    tombstones = tmp_path / "arrays" / "_tombstones.json"
    tombstones.write_text('{"pending": "2026-09-19"}')
    monkeypatch.setattr(module, "create_schema", lambda *a: pytest.fail("reader migrated schema"))
    monkeypatch.setattr(WorkspaceStore, "compact_arrays", lambda *a: pytest.fail("reader reconciled arrays"))
    with WorkspaceStore.open_readonly(tmp_path) as reader:
        assert reader.query_predictions().is_empty()
        with pytest.raises(RuntimeError, match="read-only"):
            reader.begin_run("Forbidden", {}, [])
        with pytest.raises(RuntimeError, match="read-only"):
            reader.save_artifact({}, "dict", "model", "joblib")
        with pytest.raises(RuntimeError, match="read-only"):
            reader.array_store.save_batch([])
        with pytest.raises(sqlite3.OperationalError):
            reader._ensure_open().execute("DELETE FROM runs")
    assert not (tmp_path / "artifacts").exists()
    assert sentinel.read_bytes() == b"uncommitted arrays"
    assert tombstones.read_text() == '{"pending": "2026-09-19"}'


def test_readonly_missing_workspace_is_not_created(tmp_path):
    absent = tmp_path / "missing"
    with pytest.raises(FileNotFoundError):
        WorkspaceStore.open_readonly(absent)
    assert not absent.exists()


@pytest.mark.parametrize(
    ("loader_name", "message"),
    [
        ("load_workspace_calibrated_result", "conformal result"),
        ("load_workspace_calibrated_predict_result", "conformal result"),
        ("load_workspace_robustness_report", "robustness report"),
        ("load_workspace_tuning_result", "tuning result"),
    ],
)
@pytest.mark.parametrize("exists", [False, True])
def test_public_result_lookup_does_not_initialize_storage(tmp_path, monkeypatch, loader_name, message, exists):
    import nirs4all
    import nirs4all_core

    path = tmp_path / "workspace"
    if exists:
        nirs4all_core.native_workspace(path, "create", project_id="read-only")
    original = nirs4all_core.native_workspace

    def checked(root, operation, **kwargs):
        assert kwargs["read_only"] is True, "reader opened a writer"
        return original(root, operation, **kwargs)

    before = {p.name: p.read_bytes() for p in path.rglob("*") if p.is_file()}
    monkeypatch.setattr(nirs4all_core, "native_workspace", checked)
    load = getattr(nirs4all, loader_name)
    with pytest.raises(KeyError, match=f"{message} not found: unknown"):
        load(path, "unknown")
    assert path.exists() == exists
    assert not (path / "artifacts").exists()
    assert before == {p.name: p.read_bytes() for p in path.rglob("*") if p.is_file()}
