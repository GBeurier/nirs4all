"""A persisted native run is visible to ordinary workspace result readers."""

import json

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from tests._core_reads import needs_read_at_revision
from tests._runner_guard import forbid_pipeline_runner


def test_general_run_populates_chain_summaries(tmp_path):
    import nirs4all
    from nirs4all.pipeline.storage.workspace_store import WorkspaceStore

    rng = np.random.default_rng(17)
    X = rng.normal(size=(30, 5))
    result = nirs4all.run(
        [StandardScaler(), KFold(3), Ridge()], (X, X @ np.arange(1.0, 6.0)),
        workspace_path=tmp_path, save_artifacts=True,
    )
    with WorkspaceStore(tmp_path) as store:
        chains = store.query_chain_summaries().to_dicts()
        for chain in chains:
            store.update_chain_summary(chain["chain_id"])
        assert store.query_chain_summaries().to_dicts() == chains, "Single and bulk summaries must retain identical evidence"
    assert chains
    cv_chains = [chain for chain in chains if chain["cv_fold_count"] == 3]
    assert len(cv_chains) == 1, chains
    assert len(chains) == 1, "CV and REFIT of the same native variant must share one chain"
    assert cv_chains[0]["model_name"] == "Ridge"
    assert cv_chains[0]["model_class"].endswith(".Ridge")
    assert cv_chains[0]["preprocessings"] == "StandardScaler"
    assert cv_chains[0]["metric"] == "rmse"
    assert cv_chains[0]["dataset_name"] == "array_dataset"
    assert np.isfinite(cv_chains[0]["cv_val_score"])
    assert cv_chains[0]["final_train_score"] is not None
    assert cv_chains[0]["final_test_score"] is None, "No independent test cohort exists"
    assert "accuracy" not in str(cv_chains[0]["cv_scores"])
    assert result.execution_engine == "dag-ml"
    result.close()


def test_cv_and_independent_test_scores_share_the_selected_native_chain(tmp_path):
    import nirs4all
    from nirs4all.pipeline.storage.workspace_store import WorkspaceStore

    rng = np.random.default_rng(31)
    X = rng.normal(size=(40, 5))
    y = X @ np.arange(1.0, 6.0)
    result = nirs4all.run(
        [StandardScaler(), KFold(3), Ridge()], (X, y, {"train": 30}),
        name="user_refit", workspace_path=tmp_path, save_artifacts=True,
    )
    final_rows = result.predictions.filter_predictions(fold_id="final", partition="test", load_arrays=True)
    assert len(final_rows) == 1
    with WorkspaceStore(tmp_path) as store:
        chains = store.query_chain_summaries().to_dicts()
        selected_chain = store.get_chain(result.best["chain_id"])
        store.update_chain_summary(result.best["chain_id"])
        updated = store.query_chain_summaries().to_dicts()
        for key, value in chains[0].items():
            if key.endswith("scores") and isinstance(value, str):
                assert json.loads(updated[0][key]) == json.loads(value), key
            else:
                assert updated[0][key] == value, key
    assert len(chains) == 1
    assert chains[0]["cv_fold_count"] == 3
    assert chains[0]["final_test_score"] == final_rows[0]["test_score"]
    assert chains[0]["chain_id"] == result.best["chain_id"]
    assert selected_chain is not None and selected_chain["fold_artifacts"].get("final")
    result.close()


def test_public_workspace_chain_and_best_dict_replay_captured_refit(tmp_path, monkeypatch):
    import nirs4all

    rng = np.random.default_rng(27)
    X = rng.normal(size=(30, 5))
    result = nirs4all.run(
        [StandardScaler(), {"y_processing": StandardScaler()}, KFold(3), Ridge()],
        (X, X @ np.arange(1.0, 6.0)), workspace_path=tmp_path, save_artifacts=True,
    )
    selected = result.best
    assert selected["chain_id"]
    artifact = result._dagml_refit_artifacts[0]
    scaled = artifact["estimator"].predict(X)
    expected = artifact["y_transform"].inverse_transform(np.asarray(scaled, dtype=float).reshape(-1, 1)).ravel()
    monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("workspace replay fitted a model"))
    forbid_pipeline_runner(monkeypatch)
    for prediction in (
        nirs4all.predict(chain_id=selected["chain_id"], workspace_path=tmp_path, data=X),
        nirs4all.predict(selected, X),
    ):
        # Persisted replay can present the same fitted estimator with a
        # different contiguous layout to platform BLAS. Bound last-bit noise
        # while retaining the no-refit and artifact-scope invariants below.
        np.testing.assert_allclose(prediction.y_pred, expected, rtol=2e-6, atol=2e-6)
        assert len(prediction.metadata["sample_ids"]) == len(X)
        assert prediction.sample_ids == prediction.metadata["sample_ids"]
        assert prediction.metadata["phase"] == "PREDICT"
        assert prediction.metadata["artifact_scope"] == "full_training_refit"
        assert prediction.metadata["cv_artifacts_available"] is False
        assert prediction.metadata["training_performed"] is False
    result.close()


def test_corrupted_workspace_artifact_is_rejected_before_deserialization(tmp_path, monkeypatch):
    import hashlib

    import joblib
    from nirs4all_core import native_workspace

    import nirs4all

    X = np.arange(120.0).reshape(30, 4)
    native_workspace(tmp_path, "create", project_id="corrupt-chain", allow_existing_directory=True)
    with nirs4all.run(
        [KFold(3), Ridge()], (X, X[:, 0] + 0.12), workspace_path=tmp_path, save_artifacts=True, save_charts=False,
    ) as result:
        selected = result.best

    catalog = native_workspace(tmp_path, "list", read_only=True)
    (entry,) = catalog["result"]["runs"]
    assert entry["run_id"] == selected["chain_id"]
    digest = entry["members"]["host_state"]["sha256"]
    path = tmp_path / "objects" / digest
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    verified = nirs4all.predict(selected, X, trust_host_state=True)
    assert verified.metadata["artifact_integrity_verified"] is True
    path.write_bytes(b"corrupted fitted payload")
    monkeypatch.setattr(joblib, "load", lambda *args, **kwargs: pytest.fail("unverified pickle loaded"))
    before = _workspace_files(tmp_path)
    with pytest.raises(ValueError, match=r"\bobject_integrity\b"):
        nirs4all.predict(selected, X, trust_host_state=True)
    assert _workspace_files(tmp_path) == before
    path.unlink()
    with pytest.raises(FileNotFoundError, match=digest):
        nirs4all.predict(selected, X, trust_host_state=True)


def test_portable_native_selection_never_deserializes_general_workspace(tmp_path, monkeypatch):
    import joblib

    import nirs4all
    from nirs4all.pipeline.dagml.rt import RtError

    X = np.arange(120.0).reshape(30, 4)
    result = nirs4all.run([KFold(3), Ridge()], (X, X[:, 0] + 0.12), workspace_path=tmp_path)
    monkeypatch.setattr(joblib, "load", lambda *args, **kwargs: pytest.fail("portable profile loaded Python workspace artifact"))
    with pytest.raises(RtError):
        nirs4all.predict(result.best, X, engine="native")
    result.close()


def _workspace_files(workspace):
    import hashlib

    return {
        path.relative_to(workspace).as_posix(): (path.stat().st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest())
        for path in workspace.rglob("*") if path.is_file()
    }


def _append_concurrent_record(native_workspace, workspace, identity):
    import hashlib

    payload = '{"actor":"concurrent writer"}'
    return native_workspace(
        workspace, "append_record", profile="nirs4all.test.writer.v1", record_id="concurrent-writer", payload_json=payload,
        fingerprint=hashlib.sha256(payload.encode()).hexdigest(),
        expected_workspace_id=identity["workspace_id"], expected_revision=identity["revision"],
    )


def test_repeated_array_and_file_replay_never_mutates_persisted_workspace_data(tmp_path, monkeypatch):
    import joblib
    from nirs4all_core import native_workspace

    import nirs4all
    from nirs4all.data.config import DatasetConfigs
    from nirs4all.pipeline.storage.model_catalogue import read_model_catalogue
    from nirs4all.workspace.store import WorkspaceStore

    rng = np.random.default_rng(123)
    X = rng.normal(size=(30, 5))
    workspace = tmp_path / "workspace"
    native_workspace(workspace, "create", project_id="repeat-chain")
    with nirs4all.run(
        [StandardScaler(), KFold(3), Ridge()], (X, X @ np.arange(1.0, 6.0)),
        workspace_path=workspace, save_artifacts=True, save_charts=False,
    ) as result:
        selected = result.best

    csv = tmp_path / "prediction.csv"
    np.savetxt(csv, X, delimiter=",")
    dataset = DatasetConfigs.from_io({"test_x": str(csv), "global_params": {"has_header": False, "delimiter": ","}}).get_dataset_at(0)

    store_init = WorkspaceStore.__init__

    def read_only_store(self, path, *, read_only=False):
        assert read_only, "Prediction and catalogue inspection must open a read-only store"
        return store_init(self, path, read_only=read_only)

    def verify_catalogue_without_hydration():
        with monkeypatch.context() as scoped:
            scoped.setattr(joblib, "load", lambda *args, **kwargs: pytest.fail("catalogue inspection hydrated state"))
            return read_model_catalogue(workspace)

    before = _workspace_files(workspace)
    assert "catalog.sqlite" in before and "store.sqlite" not in before
    assert not any(name.endswith(("-wal", "-shm", "-journal")) for name in before)
    pinned = native_workspace(workspace, "identity", read_only=True)
    monkeypatch.setattr(WorkspaceStore, "__init__", read_only_store)
    monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("prediction fitted a model"))
    catalogue = verify_catalogue_without_hydration()
    (model,) = catalogue
    assert model["summary"]["chain_id"] == model["chain"]["chain_id"] == selected["chain_id"]
    predictions = []
    for data in (X, dataset, X, dataset):
        predictions.append(nirs4all.predict(selected, data, trust_host_state=True))
        assert verify_catalogue_without_hydration() == catalogue
        assert native_workspace(workspace, "identity", read_only=True) == pinned
        assert _workspace_files(workspace) == before
    for prediction in predictions[1:]:
        np.testing.assert_array_equal(prediction.y_pred, predictions[0].y_pred)
    for first, repeated in zip(predictions[:2], predictions[2:], strict=True):
        assert len(set(first.sample_ids)) == len(X)
        assert repeated.sample_ids == first.sample_ids


@pytest.mark.parametrize("writer_state", ["idle", "committed", "reserved"])
def test_workspace_replay_reads_committed_snapshot_with_active_writer(tmp_path, monkeypatch, writer_state):
    import sqlite3
    from contextlib import closing

    import joblib
    from nirs4all_core import native_workspace

    import nirs4all
    from nirs4all.pipeline.storage.model_catalogue import read_model_catalogue

    X = np.arange(120.0).reshape(30, 4)
    native_workspace(tmp_path, "create", project_id="locked-chain", allow_existing_directory=True)
    with nirs4all.run(
        [KFold(3), Ridge()], (X, X[:, 0] + 0.12), workspace_path=tmp_path, save_artifacts=True, save_charts=False,
    ) as result:
        selected = result.best
    expected = nirs4all.predict(selected, X, trust_host_state=True)
    original = native_workspace(tmp_path, "list", read_only=True)
    if writer_state == "committed":
        commit = _append_concurrent_record(native_workspace, tmp_path, original)
        assert commit["revision"] == original["revision"] + 1
    committed = native_workspace(tmp_path, "list", read_only=True)
    assert committed["result"]["runs"] == original["result"]["runs"]

    monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("workspace replay fitted a model"))
    with closing(sqlite3.connect(tmp_path / "catalog.sqlite", timeout=0)) as writer:
        if writer_state != "idle":
            # Use only the database locking primitive: all catalog reads and
            # publications use the Core owner API.
            writer.execute("BEGIN IMMEDIATE")

        def verify_writer_lock():
            with closing(sqlite3.connect(tmp_path / "catalog.sqlite", timeout=0)) as contender:
                with pytest.raises(sqlite3.OperationalError, match="locked"):
                    contender.execute("BEGIN IMMEDIATE")

        if writer_state != "idle":
            verify_writer_lock()
        before = _workspace_files(tmp_path)
        with monkeypatch.context() as scoped:
            scoped.setattr(joblib, "load", lambda *args, **kwargs: pytest.fail("read-only catalogue hydrated state"))
            (model,) = read_model_catalogue(tmp_path)
        assert model["summary"]["chain_id"] == model["chain"]["chain_id"] == selected["chain_id"]
        actual = nirs4all.predict(selected, X, trust_host_state=True)
        np.testing.assert_array_equal(actual.y_pred, expected.y_pred)
        assert actual.sample_ids == expected.sample_ids
        assert native_workspace(tmp_path, "list", read_only=True) == committed
        assert _workspace_files(tmp_path) == before
        if writer_state != "idle":
            assert writer.in_transaction
            verify_writer_lock()


@needs_read_at_revision
def test_workspace_replay_keeps_one_snapshot_during_concurrent_commit(tmp_path, monkeypatch):
    import nirs4all_core

    import nirs4all

    native_workspace = nirs4all_core.native_workspace
    X = np.arange(120.0).reshape(30, 4)
    native_workspace(tmp_path, "create", project_id="stale-chain", allow_existing_directory=True)
    with nirs4all.run(
        [KFold(3), Ridge()], (X, X[:, 0] + 0.12), workspace_path=tmp_path, save_artifacts=True, save_charts=False,
    ) as result:
        selected = result.best
    expected = nirs4all.predict(selected, X, trust_host_state=True)
    original = native_workspace(tmp_path, "list", read_only=True)
    commits = []
    attempted_exports = []

    def commit_after_verification(path, operation, **fields):
        if operation == "export_run":
            attempted_exports.append((fields["expected_workspace_id"], fields["at_revision"]))
        response = native_workspace(path, operation, **fields)
        if operation == "verify_installations":
            assert response["revision"] == original["revision"]
            assert fields["run_id"] == selected["chain_id"]
            commits.append(_append_concurrent_record(native_workspace, tmp_path, response))
        return response

    monkeypatch.setattr(nirs4all_core, "native_workspace", commit_after_verification)
    monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("workspace replay fitted a model"))
    actual = nirs4all.predict(selected, X, trust_host_state=True)
    np.testing.assert_array_equal(actual.y_pred, expected.y_pred)
    assert actual.sample_ids == expected.sample_ids

    (commit,) = commits
    assert commit["revision"] == original["revision"] + 1
    assert attempted_exports == [(original["workspace_id"], original["revision"])]
    current = native_workspace(tmp_path, "list", read_only=True)
    assert current["revision"] == commit["revision"]
    assert current["result"]["runs"] == original["result"]["runs"]
    record = native_workspace(tmp_path, "read_record", read_only=True, profile="nirs4all.test.writer.v1", record_id="concurrent-writer")
    assert json.loads(record["result"]["payload_json"]) == {"actor": "concurrent writer"}
