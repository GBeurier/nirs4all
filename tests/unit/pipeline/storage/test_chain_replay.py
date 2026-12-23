"""Replay a retained Python REFIT through a verified native workspace handle."""

import hashlib
from unittest.mock import patch

import numpy as np
import pytest
from nirs4all_core import native_workspace, open_workspace
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.pipeline.storage import WorkspaceStore, replay_chain


@pytest.fixture
def retained_chain(tmp_path):
    project = tmp_path / "workspace"
    native_workspace(project, "create", project_id="chain-replay")
    x = np.random.default_rng(18).normal(size=(29, 5)).astype(np.float32)
    y = (2 * x[:, 0] - x[:, 1] + np.sin(x[:, 3])).astype(np.float32)
    with nirs4all.run(
        [KFold(3), Ridge(alpha=0.25)], (x, y, {"train": 24}), engine="dag-ml",
        workspace_path=project, save_artifacts=True, save_charts=False, verbose=0,
    ) as result:
        original, = [
            row for row in result.predictions.to_dicts()
            if row["partition"] == "test" and row["fold_id"] == "final"
        ]
    with open_workspace(project) as workspace:
        pin = {"expected_workspace_id": workspace.workspace_id, "expected_revision": workspace.revision}
    reference = Ridge(alpha=0.25).fit(x[:24], y[:24])
    return project, original, x[24:], reference, pin


def _snapshot(path):
    return {entry.relative_to(path): entry.read_bytes() for entry in path.rglob("*") if entry.is_file()}


class TestReplayChain:
    """Require explicit trust and the requested project revision."""

    def test_delegates_to_store(self, retained_chain):
        project, original, held_out, reference, pin = retained_chain
        chain_id = original["chain_id"]
        order = np.array([3, 0, 4])
        before = _snapshot(project)
        with WorkspaceStore.open_readonly(project) as store:
            with patch("joblib.load", side_effect=AssertionError("unapproved replay reached hydration")):
                with pytest.raises(ValueError, match="trust_host_state"):
                    replay_chain(store, chain_id, held_out[order], **pin)
                with pytest.raises(RuntimeError, match="workspace_identity_mismatch"):
                    replay_chain(store, chain_id, held_out[order], trust_host_state=True, **{**pin, "expected_workspace_id": "foreign"})
            with patch.object(Ridge, "fit", side_effect=AssertionError("workspace replay refitted Ridge")):
                actual = replay_chain(store, chain_id, held_out[order], trust_host_state=True, **pin)
            np.testing.assert_array_equal(actual, original["y_pred"][order])
            np.testing.assert_allclose(actual, reference.predict(held_out[order]), rtol=0, atol=1e-6)
            assert _snapshot(project) == before

            payload = "{}"
            native_workspace(
                project, "append_record", profile="example.replay-audit.v1", record_id="another-writer",
                payload_json=payload, fingerprint=hashlib.sha256(payload.encode()).hexdigest(), **pin,
            )
            after = _snapshot(project)
            with patch("joblib.load", side_effect=AssertionError("a stale replay reached hydration")):
                with pytest.raises(RuntimeError, match="revision_conflict"):
                    replay_chain(store, chain_id, held_out[order], trust_host_state=True, **pin)
            assert _snapshot(project) == after

    def test_passes_wavelengths(self, retained_chain):
        project, original, held_out, _, pin = retained_chain
        # The former override would change the feature contract of the retained fit.
        wavelengths = np.linspace(400, 2500, held_out.shape[1])
        before = _snapshot(project)
        with WorkspaceStore.open_readonly(project) as store, patch(
            "joblib.load", side_effect=AssertionError("wavelength override reached hydration"),
        ):
            with pytest.raises(ValueError, match="wavelength override"):
                replay_chain(store, original["chain_id"], held_out[:1], wavelengths, trust_host_state=True, **pin)
        assert _snapshot(project) == before

    def test_returns_numpy_array(self, retained_chain):
        project, original, held_out, reference, pin = retained_chain
        with WorkspaceStore.open_readonly(project) as store:
            result = replay_chain(store, original["chain_id"], held_out, trust_host_state=True, **pin)
            np.testing.assert_array_equal(replay_chain(store, original["chain_id"], held_out, trust_host_state=True), result)
        assert isinstance(result, np.ndarray)
        assert result.shape == (5,)
        np.testing.assert_allclose(result, reference.predict(held_out), rtol=0, atol=1e-6)
