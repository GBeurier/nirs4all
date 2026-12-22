"""Read-only native workspace inspection pins revisions and preserves project files."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from nirs4all.workspace.store import WorkspaceStore
from tests._core_reads import needs_read_at_revision


def _snapshot(root):
    return {
        path.relative_to(root): (path.read_bytes(), path.stat().st_mtime_ns, path.stat().st_ctime_ns)
        for path in root.rglob("*") if path.is_file()
    }


@needs_read_at_revision
def test_readonly_store_predictions_arrays_and_wal_snapshot(tmp_path):
    import nirs4all

    X = np.random.default_rng(18).normal(size=(30, 5))
    with nirs4all.run([KFold(3), Ridge()], (X, X[:, 0]), workspace_path=tmp_path, save_charts=False, verbose=0) as run:
        assert run.num_predictions > 0
    with WorkspaceStore(tmp_path) as writer, WorkspaceStore.open_readonly(tmp_path) as reader:
        assert reader.query_predictions().height > 0
        assert reader.query_chain_summaries().height == 1
        prediction_id = reader.query_predictions(partition="val")["prediction_id"][0]
        prediction = reader.get_prediction(prediction_id, load_arrays=True)
        assert prediction is not None and np.isfinite(prediction["y_pred"]).all()
        original = set(reader.list_runs()["run_id"])
        concurrent = writer.begin_run("Concurrent", {}, [])
        assert set(reader.list_runs()["run_id"]) == original
        repeated = reader.get_prediction(prediction_id, load_arrays=True)
        np.testing.assert_array_equal(repeated["y_pred"], prediction["y_pred"])

    before = _snapshot(tmp_path)
    assert (tmp_path / "catalog.sqlite").relative_to(tmp_path) in before
    with WorkspaceStore.open_readonly(tmp_path) as reader:
        assert set(reader.list_runs()["run_id"]) == original | {concurrent}
        expected = reader.query_predictions().select("prediction_id", "n_samples")
        arrays = {record["prediction_id"]: record for record in reader.iter_prediction_records()}
        assert len(arrays) == expected.height
        for key, count in expected.iter_rows():
            assert len(arrays[key]["y_pred"]) == count
            assert len(arrays[key]["y_true"]) == count
        for field in ("y_pred", "y_true", "sample_indices"):
            np.testing.assert_array_equal(arrays[prediction_id][field], prediction[field])
    assert _snapshot(tmp_path) == before


def test_readonly_store_never_initializes_or_reconciles_files(tmp_path):
    from nirs4all_core import native_workspace

    with WorkspaceStore(tmp_path):
        pass
    sentinel = tmp_path / "writer.tmp"
    sentinel.write_bytes(b"uncommitted data")
    assert not (tmp_path / "store.sqlite").exists()
    assert not (tmp_path / "artifacts").exists()
    before = _snapshot(tmp_path)
    with WorkspaceStore.open_readonly(tmp_path) as reader:
        assert reader.query_predictions().is_empty()
        with pytest.raises(RuntimeError, match="read-only"):
            reader.begin_run("Forbidden", {}, [])
        with pytest.raises(RuntimeError, match="read_only"):
            native_workspace(tmp_path, "append_record", read_only=True, profile="note", record_id="forbidden",
                             fingerprint="proof", payload_json='{"name":"uncommitted"}')
    assert sentinel.read_bytes() == b"uncommitted data"
    assert _snapshot(tmp_path) == before
    assert not (tmp_path / "store.sqlite").exists()
    assert not (tmp_path / "artifacts").exists()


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
    import nirs4all_core

    import nirs4all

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
