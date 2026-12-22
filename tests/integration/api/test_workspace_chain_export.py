"""Export retained Core workspace archives without loading Python state."""

import hashlib

import joblib
import numpy as np
import pytest
from nirs4all_core import native_workspace
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.workspace.store import WorkspaceStore
from tests._core_reads import needs_read_at_revision


@needs_read_at_revision
def test_chain_export_copies_exact_retained_archive_and_refuses_stale_or_corrupt_state(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    native_workspace(workspace, "create", project_id="chain-export")
    rng = np.random.default_rng(42)
    X = rng.normal(size=(30, 4)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] ** 2).astype(np.float32)
    held_out = rng.normal(size=(5, 4)).astype(np.float32)
    ids = ["scan.10", "scan.2", "scan.01", "scan.4", "scan.3"]
    transform = StandardScaler().fit(X)
    expected = Ridge(alpha=2).fit(transform.transform(X), y).predict(transform.transform(held_out))

    pipeline = [StandardScaler(), KFold(3), Ridge(alpha=2)]
    with nirs4all.run(
        pipeline, (X, y), engine="dag-ml", workspace_path=workspace,
        save_artifacts=True, save_charts=False, verbose=0,
    ) as result:
        chain_id = result.best["chain_id"]
    with nirs4all.run(
        pipeline, (X, y), engine="dag-ml", workspace_path=workspace,
        save_artifacts=False, save_charts=False, verbose=0,
    ) as result:
        score_only = result.best["chain_id"]

    catalog = native_workspace(workspace, "list", read_only=True)
    (entry,) = [row for row in catalog["result"]["runs"] if row["run_id"] == chain_id]
    digest = entry["members"]["host_state"]["sha256"]
    source = workspace / "objects" / digest
    original = source.read_bytes()
    target = tmp_path / "exports" / "copied model.n4a"
    invalid = tmp_path / "refused" / "model"

    def forbid_state(*args, **kwargs):
        pytest.fail("Archive export inspected Python fitted state")

    with monkeypatch.context() as scoped:
        scoped.setattr(joblib, "load", forbid_state)
        scoped.setattr(joblib, "dump", forbid_state)
        with WorkspaceStore.open_readonly(workspace) as store:
            assert store.export_chain(chain_id, target.with_suffix("")) == target
            with pytest.raises(ValueError, match="retained experiment differs"):
                store.export_chain(chain_id, invalid, expected_experiment_sha256="0" * 64)
            with pytest.raises(KeyError, match="Chain not found"):
                store.export_chain("missing.chain", invalid)
            with pytest.raises(ValueError, match="no retained Python host REFIT"):
                store.export_chain(score_only, invalid)
            with pytest.raises(ValueError, match=r"exported as \.n4a archives"):
                store.export_chain(chain_id, invalid, format="n4a.py")
            assert not invalid.parent.exists()
        assert target.read_bytes() == original
        assert hashlib.sha256(original).hexdigest() == digest
        assert native_workspace(workspace, "list", read_only=True) == catalog

        with WorkspaceStore.open_readonly(workspace) as stale:
            payload = '{"actor":"another writer"}'
            receipt = native_workspace(
                workspace, "append_record", profile="nirs4all.test.writer.v1", record_id="advance",
                payload_json=payload, fingerprint=hashlib.sha256(payload.encode()).hexdigest(),
                expected_workspace_id=catalog["workspace_id"], expected_revision=catalog["revision"],
            )
            assert receipt["revision"] == catalog["revision"] + 1
            assert stale.export_chain(chain_id, target) == target
        assert target.read_bytes() == original

        with WorkspaceStore.open_readonly(workspace) as current:
            source.write_bytes(b"corrupted retained archive")
            with pytest.raises(RuntimeError, match=r"\bobject_integrity\b"):
                current.export_chain(chain_id, target)
        assert target.read_bytes() == original

    monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("Exported archive replay refitted Ridge"))
    replay = nirs4all.predict(target, {"X": held_out, "sample_ids": ids}, verbose=0)
    assert replay.sample_ids == ids
    np.testing.assert_allclose(replay.y_pred, expected, rtol=2e-6, atol=2e-6)
    assert not (workspace / "store.sqlite").exists()
