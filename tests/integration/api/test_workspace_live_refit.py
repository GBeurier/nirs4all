"""Verify that only a live publisher can replay its original model without loading state."""

import hashlib
import os
from unittest.mock import patch

import numpy as np
import pytest
from nirs4all_core import native_workspace
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all


def test_publisher_reuses_only_its_exact_exported_wrapper(tmp_path):
    workspace = tmp_path / "workspace"
    x = np.random.default_rng(42).normal(size=(30, 5)).astype("float32")
    y = (7 + x[:, 2] * 2 - x[:, 4]).astype("float32")
    pipeline = [StandardScaler(), KFold(3), Ridge(alpha=2.0)]
    scale = StandardScaler().fit(x)
    expected = Ridge(alpha=2.0).fit(scale.transform(x), y).predict(scale.transform(x[:5]))
    with nirs4all.run(pipeline, (x, y), workspace_path=workspace, save_artifacts=True) as original:
        selected = original.best
        run_id = selected["chain_id"]
        with nirs4all.run(pipeline, (x, -3 * y), workspace_path=workspace, save_artifacts=True) as other:
            with pytest.raises(ValueError, match="does not belong"):
                other.export(tmp_path / "other.n4a", chain_id=run_id)
        pipeline[-1].fit(x, y + 100)
        backup = tmp_path / "backup"
        native_workspace(workspace, "backup", read_only=True, destination=str(backup))
        with patch("joblib.load", side_effect=AssertionError("unexpected deserialization")):
            prediction = nirs4all.predict(selected, x[:5])
            np.testing.assert_allclose(np.ravel(prediction.y_pred), expected, atol=2e-6, rtol=2e-6)
            assert not prediction.metadata["training_performed"]
            with pytest.raises(ValueError, match="trust_host_state"):
                nirs4all.predict(selected, x[:5], workspace_path=backup)
            with patch("nirs4all.pipeline.dagml.host_workspace.os.getpid", return_value=os.getpid() + 1):
                with pytest.raises(ValueError, match="trust_host_state"):
                    nirs4all.predict(selected, x[:5])
            with patch("nirs4all.pipeline.dagml.host_workspace.installation", side_effect=ValueError("changed installation")):
                with pytest.raises(ValueError, match="changed installation"):
                    nirs4all.predict(selected, x[:5], trust_host_state=True)
    with patch("joblib.load", side_effect=AssertionError("unexpected deserialization")):
        with pytest.raises(ValueError, match="trust_host_state"):
            nirs4all.predict({"chain_id": run_id, "workspace_path": workspace}, x[:5])
        copied = original.export(tmp_path / "saved.n4a", chain_id=run_id)
        rows = native_workspace(workspace, "list", read_only=True)["result"]["runs"]
        entry = next(row for row in rows if row["run_id"] == run_id)
        assert hashlib.sha256(copied.read_bytes()).hexdigest() == entry["members"]["host_state"]["sha256"]


def test_live_replay_checks_published_host_bytes(tmp_path):
    x = np.arange(120.0).reshape(30, 4)
    with nirs4all.run([KFold(3), Ridge()], (x, x[:, 0]), workspace_path=tmp_path, save_artifacts=True) as result:
        entry, = native_workspace(tmp_path, "list", read_only=True)["result"]["runs"]
        digest = entry["members"]["host_state"]["sha256"]
        blob, = [path for path in (tmp_path / "objects").rglob("*") if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest]
        blob.write_bytes(b"corrupt")
        with patch("joblib.load", side_effect=AssertionError("unexpected deserialization")):
            with pytest.raises(RuntimeError, match="object_integrity"):
                nirs4all.predict(result.best, x[:4])
