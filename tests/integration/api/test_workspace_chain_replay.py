"""Retained chain replay through the public SDK storage helper."""

from unittest.mock import patch

import numpy as np
import pytest
from nirs4all_core import native_workspace, open_workspace
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.pipeline.storage import WorkspaceStore, replay_chain


@pytest.mark.parametrize("retained", [True, False], ids=["retained", "score-only"])
def test_workspace_chain_replay_requires_trust_and_pinned_retained_state(tmp_path, retained):
    project = tmp_path / "workspace"
    native_workspace(project, "create", project_id="chain-replay")
    x = np.random.default_rng(42).normal(size=(30, 5)).astype(np.float32)
    y = (2 * x[:, 0] - x[:, 1]).astype(np.float32)
    with nirs4all.run(
        [KFold(3), {"model": Ridge(alpha=0.25)}], (x, y, {"train": 24}), engine="dag-ml",
        workspace_path=project, save_artifacts=retained, save_charts=False, verbose=0,
    ) as result:
        original, = [
            row for row in result.predictions.to_dicts()
            if row["partition"] == "test" and row["fold_id"] == "final"
        ]
    chain_id = original["chain_id"]
    perm = np.array([4, 2, 0, 5, 1, 3])
    held_out = x[24:][perm]
    with open_workspace(project) as workspace:
        pin = {"expected_workspace_id": workspace.workspace_id, "expected_revision": workspace.revision}

    with WorkspaceStore.open_readonly(project) as store:
        with patch("joblib.load", side_effect=AssertionError("refusals must precede hydration")):
            with pytest.raises(ValueError, match="trust_host_state"):
                replay_chain(store, chain_id, held_out, **pin)
            with pytest.raises(RuntimeError, match="workspace_identity_mismatch"):
                replay_chain(store, chain_id, held_out, trust_host_state=True, **{**pin, "expected_workspace_id": "foreign"})
            with pytest.raises(ValueError, match="wavelength override"):
                replay_chain(store, chain_id, held_out, np.arange(x.shape[1]), trust_host_state=True, **pin)
            with pytest.raises(KeyError, match="missing-chain"):
                replay_chain(store, "missing-chain", held_out, trust_host_state=True, **pin)
            if not retained:
                with pytest.raises(ValueError, match="no retained Python host REFIT"):
                    replay_chain(store, chain_id, held_out, trust_host_state=True, **pin)
        if retained:
            predicted = replay_chain(store, chain_id, held_out, trust_host_state=True, **pin)
            np.testing.assert_allclose(predicted.ravel(), original["y_pred"].ravel()[perm], rtol=0, atol=1e-8)
            native_workspace(project, "append_record", profile="example.chain-replay.v1", record_id="later", fingerprint="later", payload_json="{}", **pin)
            with patch("joblib.load", side_effect=AssertionError("a stale pin must precede hydration")):
                with pytest.raises(RuntimeError, match="revision_conflict"):
                    replay_chain(store, chain_id, held_out, trust_host_state=True, **pin)
