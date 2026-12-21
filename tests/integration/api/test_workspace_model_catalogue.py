"""Model catalogue inspection and trusted replay on a native Core project."""

from unittest.mock import patch

import numpy as np
import pytest
from nirs4all_core import native_workspace
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.pipeline.storage.model_catalogue import read_model_catalogue
from nirs4all.workspace.store import WorkspaceStore


def test_native_model_catalogue_returns_only_the_retained_replay_selection(tmp_path, monkeypatch):
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    project = tmp_path / "native"
    native_workspace(project, "create", project_id="model-catalogue")
    x = np.random.default_rng(16).normal(size=(40, 6)).astype(np.float32)
    y = (2 * x[:, 0] + np.sin(x[:, 1])).astype(np.float32)
    pipeline = [StandardScaler(), KFold(3), {"model": {"_or_": [Ridge(alpha=40), Ridge(alpha=0.1)]}}]
    with nirs4all.run(
        pipeline, (x, y, {"train": 30}), engine="dag-ml", workspace_path=project, save_artifacts=True, save_charts=False, verbose=0,
    ) as result:
        original = result.best
        final_ids = list(original["metadata"]["physical_sample_id"])
        final_expected = original["y_pred"].copy()

    def snapshot():
        return {path.relative_to(project): (path.read_bytes(), path.stat().st_mtime_ns) for path in project.rglob("*") if path.is_file()}

    before = snapshot()
    initialize = WorkspaceStore.__init__

    def guarded_initialize(store, path, *, read_only=False):
        assert read_only, "catalogue opened a writable workspace"
        initialize(store, path, read_only=read_only)

    monkeypatch.setattr(WorkspaceStore, "__init__", guarded_initialize)
    with patch("joblib.load", side_effect=AssertionError("catalogue hydrated a fitted model")):
        with patch.object(WorkspaceStore, "get_chain", side_effect=AssertionError("host bound checked after reading replay descriptors")):
            with pytest.raises(ValueError, match="exceeds the host bound of 1"):
                read_model_catalogue(project, max_models=1)
        entries = read_model_catalogue(project, max_models=2)
        assert read_model_catalogue(project) == entries
    assert len(entries) == 2
    assert [entry["chain"]["chain_id"] for entry in entries] == sorted(entry["chain"]["chain_id"] for entry in entries)
    retained, = [entry for entry in entries if entry["chain"]["replay"] is not None]
    other, = [entry for entry in entries if entry["chain"]["replay"] is None]
    for entry in entries:
        summary, chain = entry["summary"], entry["chain"]
        for field in ("chain_id", "pipeline_id", "producer_node", "producer_port", "variant_id", "model_step_idx", "cv_val_score"):
            assert chain[field] == summary[field]
        assert chain["steps"] is None
        assert summary["created_at"] == chain["created_at"]
    assert other["chain"]["fold_artifacts"] == {}
    assert other["chain"]["fold_strategy"] == "score_only"
    assert retained["chain"]["fold_strategy"] == "refit_only"
    assert retained["summary"]["final_test_score"] == original["test_score"]
    assert retained["summary"]["model_name"] == "Ridge" and retained["summary"]["preprocessings"] == "StandardScaler"

    replay = retained["chain"]["replay"]
    selection = replay["selection"]
    assert replay["runtime"] == "python" and replay["artifact_scope"] == "full_training_refit"
    assert replay["target_names"] == original["result_metadata"]["dagml_projection"]["target_names"]
    assert replay["artifact_fingerprint"] == "sha256:" + retained["chain"]["fold_artifacts"]["final"]
    assert selection["chain_id"] == original["chain_id"] and selection["prediction_id"] == original["id"]
    assert selection["result_metadata"]["workspace_run"] == original["result_metadata"]["workspace_run"]
    assert replay["cv_artifacts_available"] is False
    data = {"X": x[30:][::-1], "sample_ids": final_ids[::-1]}
    prediction = nirs4all.predict(model=selection, data=data, trust_host_state=True)
    assert prediction.sample_ids == final_ids[::-1]
    np.testing.assert_array_equal(prediction.y_pred.ravel(), final_expected[::-1])
    assert snapshot() == before


def test_native_model_catalogue_refuses_absent_workspace_without_creating_it(tmp_path):
    project = tmp_path / "native"
    with pytest.raises(FileNotFoundError):
        read_model_catalogue(project)
    assert not project.exists()
    created = native_workspace(project, "create", project_id="empty-catalogue")
    expected_id, revision = created["workspace_id"], created["revision"]
    assert read_model_catalogue(project, expected_workspace_id=expected_id, expected_revision=revision) == []
    with pytest.raises(ValueError, match="requires both"):
        read_model_catalogue(project, expected_revision=revision)
    with pytest.raises(RuntimeError, match="workspace_identity_mismatch"):
        read_model_catalogue(project, expected_workspace_id="other-project", expected_revision=revision)
    with pytest.raises(RuntimeError, match="revision_conflict"):
        read_model_catalogue(project, expected_workspace_id=expected_id, expected_revision=revision + 1)
    with pytest.raises(ValueError, match="max_models"):
        read_model_catalogue(project, max_models=True)
