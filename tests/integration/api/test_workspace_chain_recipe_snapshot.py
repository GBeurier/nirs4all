"""Inert editable recipes for fixed native workspace REFITs."""

from unittest.mock import patch

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.api.workspace_chain_snapshot import workspace_chain_snapshot
from nirs4all.data import SpectroDataset
from nirs4all.pipeline.config.component_serialization import deserialize_component


def _cohort(count):
    x = np.random.default_rng(42).normal(size=(count, 5))
    dataset = SpectroDataset("grouped")
    dataset.add_samples(x, {"partition": "train"})
    dataset.add_targets(2 * x[:, 0] - x[:, 1])
    dataset.add_metadata(np.repeat(np.arange(count // 3), 3).reshape(-1, 1), headers=["batch"])
    return dataset


def test_native_chain_snapshot_keeps_authoring_order_and_group_controls(tmp_path, monkeypatch):
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    project = tmp_path / "source"
    pipeline = [StandardScaler(with_std=False), {"split": GroupKFold(3), "group_by": "batch"}, {"model": Ridge(0.25)}]
    with nirs4all.run(
        pipeline, _cohort(30), engine="dag-ml", workspace_path=project, save_artifacts=True, save_charts=False, verbose=0,
    ) as result:
        chain_id = result.best["chain_id"]
    before = {path.relative_to(project): path.read_bytes() for path in project.rglob("*") if path.is_file()}
    with (
        patch("joblib.load", side_effect=AssertionError("snapshot hydrated fitted state")),
        patch("nirs4all.pipeline.config.component_serialization.deserialize_component",
              side_effect=AssertionError("snapshot instantiated a constructor")),
    ):
        recipe = workspace_chain_snapshot(project, chain_id)
        assert recipe is not None
        assert workspace_chain_snapshot(project, "missing-chain") is None
        edited = workspace_chain_snapshot(project, chain_id)
        edited[-1]["model"]["params"]["alpha"] = 2.0
        assert workspace_chain_snapshot(project, chain_id) == recipe
    assert {path.relative_to(project): path.read_bytes() for path in project.rglob("*") if path.is_file()} == before
    restored = deserialize_component(edited)
    assert isinstance(restored[0], StandardScaler) and restored[0].with_std is False
    assert isinstance(restored[1]["split"], GroupKFold)
    assert restored[1]["group_by"] == "batch"
    assert restored[-1]["model"].alpha == 2.0 and not hasattr(restored[-1]["model"], "coef_")
    with nirs4all.run(
        edited, _cohort(24), engine="dag-ml", workspace_path=tmp_path / "rerun", save_artifacts=True, save_charts=False, verbose=0,
    ) as rerun:
        assert rerun.best["chain_id"] != chain_id
        assert np.isfinite(rerun.cv_best_score)


def test_native_chain_snapshot_refuses_unrecorded_generated_selection(tmp_path, monkeypatch):
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    project = tmp_path / "source"
    pipeline = [KFold(3), {"model": {"_or_": [Ridge(0.1), Ridge(10.0)]}}]
    with nirs4all.run(
        pipeline, _cohort(30), engine="dag-ml", workspace_path=project, save_artifacts=True, save_charts=False, verbose=0,
    ) as result:
        chain_id = result.best["chain_id"]
    with pytest.raises(ValueError, match="requires a recorded concrete recipe"):
        workspace_chain_snapshot(project, chain_id)
