"""A native workspace can replay a stack REFIT that has no test measurement."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from nirs4all_core import open_workspace
from sklearn.cross_decomposition import PLSRegression
from sklearn.datasets import make_regression
from sklearn.linear_model import Lasso, Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.operators.models.meta import MetaModel
from nirs4all.pipeline.storage import WorkspaceStore, replay_chain

_TERMINAL = "merge:stack.level2"


def _recipe():
    return [
        KFold(3, shuffle=True, random_state=42),
        PLSRegression(n_components=2),
        Ridge(alpha=100),
        {"model": MetaModel(Ridge(), source_models=["PLSRegression", "Ridge"], name="first")},
        {"model": MetaModel(Lasso(alpha=0.1), source_models=["first"], name="second")},
    ]


@pytest.fixture
def training_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    x, y = make_regression(n_samples=48, n_features=6, noise=0.1, random_state=42)
    project = tmp_path / "training-only"
    with nirs4all.run(_recipe(), (x, y), workspace_path=project, refit=True, save_charts=False, verbose=0) as result:
        (metadata,) = result.per_dataset.values()
        run_id = metadata["run_id"]
        score_set = result._dagml_score_set
        (terminal,) = [
            frame for frame in result._dagml_node_results
            if frame.get("node_id") == _TERMINAL and frame.get("lineage", {}).get("phase") == "REFIT"
        ]
        archive = result.export(tmp_path / "selected-stack.n4a")
    return project, run_id, archive, x, y, score_set, terminal


def test_training_only_stack_keeps_real_oof_and_replays_its_retained_refit(training_only, tmp_path: Path) -> None:
    project, run_id, archive, x, y, score_set, terminal = training_only
    assert not terminal["predictions"]
    with open_workspace(project) as workspace:
        (entry,) = workspace.runs()
        assert entry["run_id"] == run_id and entry["model_retained"]
        assert entry["validation_level"] == "native_results_and_unmeasured_host_refit"
        pin = {"expected_workspace_id": workspace.workspace_id, "expected_revision": workspace.revision}
        experiment = workspace.experiment(run_id).view
        assert experiment["score_set"] == score_set
        lineage = experiment["manifest"]["refit_lineage"]
        assert lineage["schema"] == "dag-ml.refit-lineage.v1"
        for field in ("record_id", "run_id", "node_id", "phase", "controller_id", "controller_version", "variant_id"):
            assert lineage[field] == terminal["lineage"][field]
        (artifact,) = terminal["artifacts"]
        for field in ("id", "kind", "controller_id", "backend"):
            assert lineage["artifact"][field] == artifact[field]
        assert lineage["run_id"] != run_id
        rows = workspace.query_predictions(run_id)
    assert [(row["partition"], row["fold_id"]) for row in rows] == [
        ("val", "0"), ("val", "1"), ("val", "2"), ("val", "avg"), ("val", "w_avg"),
    ]
    assert [len(row["sample_ids"]) for row in rows] == [16, 16, 16, 48, 48]
    assert all(row["arrays_present"] and row["test_score"] is None for row in rows)
    for row in rows:
        key = row["score_links"]["val"]["report"]
        assert key["producer_node"] == _TERMINAL and key["producer_port"] == "oof"
        assert key["partition"] == "validation"
    avg = rows[3]
    oof_rmse = np.sqrt(np.mean(np.square(np.asarray(avg["y_pred"]) - np.asarray(avg["y_true"]))))
    request = x[[9, 2, 19, 3]]
    expected = nirs4all.predict(archive, request, verbose=0).y_pred
    with WorkspaceStore.open_readonly(project) as store:
        chain = store.get_chain(run_id)
        assert chain is not None
        assert chain["selection_basis"] == "oof" and chain["cv_fold_count"] == 3
        assert chain["selection_val_score"] == pytest.approx(oof_rmse, rel=1e-12, abs=1e-10)
        assert chain["final_test_score"] is None and chain["final_train_score"] is None
        with pytest.raises(ValueError, match="validation score"):
            store.query_top_chains(run_id=run_id, score_column="final_test_score")
        with patch("joblib.load", side_effect=AssertionError("untrusted or stale replay must not hydrate state")):
            with pytest.raises(ValueError, match="trust_host_state"):
                replay_chain(store, run_id, request, **pin)
            with pytest.raises(RuntimeError, match="revision_conflict"):
                replay_chain(store, run_id, request, trust_host_state=True, **{**pin, "expected_revision": pin["expected_revision"] + 1})
        predicted = replay_chain(store, run_id, request, trust_host_state=True, **pin)
    np.testing.assert_array_equal(predicted, expected)
    direct = nirs4all.predict(chain_id=run_id, workspace_path=project, data=request, trust_host_state=True, verbose=0)
    np.testing.assert_array_equal(direct.y_pred, expected)

    measured = tmp_path / "held-out"
    with nirs4all.run(_recipe(), (x, y, {"train": 36}), workspace_path=measured, refit=True, save_charts=False, verbose=0):
        with open_workspace(measured) as workspace:
            (entry,) = workspace.runs()
            assert entry["validation_level"] == "native_results_and_opaque_host_bytes"
            manifest = workspace.experiment(entry["run_id"]).view["manifest"]
            assert "refit_lineage" not in manifest
            assert any(row["partition"] == "test" and row["fold_id"] == "final" for row in workspace.query_predictions(entry["run_id"]))


def test_training_only_stack_refuses_mismatched_archive_artifact_before_hydration(training_only) -> None:
    project, run_id, _, x, _, _, _ = training_only
    inspect = nirs4all.inspect_n4a

    def change_terminal_artifact(*args, **kwargs):
        inventory = inspect(*args, **kwargs)
        (manifest,) = [item["json"] for item in inventory["documents"] if item["role"] == "bundle_manifest"]
        stage_ids = manifest["dagml_stacking_stage_artifact_ids"]
        stage_ids[-1] = stage_ids[0]
        return inventory

    with open_workspace(project) as workspace:
        pin = {"expected_workspace_id": workspace.workspace_id, "expected_revision": workspace.revision}
    with (
        WorkspaceStore.open_readonly(project) as store,
        patch("nirs4all.inspect_n4a", side_effect=change_terminal_artifact) as observed,
        patch("joblib.load", side_effect=AssertionError("archive identity must be checked before hydration")),
    ):
        with pytest.raises(ValueError, match="archive does not identify"):
            replay_chain(store, run_id, x[:2], trust_host_state=True, **pin)
        observed.assert_called_once()
