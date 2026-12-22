"""Publish measured composite estimators and replay their pinned REFIT state."""

import json
from copy import deepcopy
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from nirs4all_core import native_workspace
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.operators.models import MetaModel, ResidualModel, StackingConfig, StackingLevel
from nirs4all.workspace.store import WorkspaceStore


@pytest.mark.parametrize(
    ("profile", "terminal"),
    [
        pytest.param("multi-stage", "merge:stack.level2", id="multi-stage"),
        pytest.param("residual", "model:residual.learner.residual_fusion", id="residual"),
    ],
)
def test_composite_workspace_live_and_cold_pinned_replay(tmp_path: Path, profile: str, terminal: str) -> None:
    rng = np.random.default_rng(44)
    x = rng.normal(size=(38, 5)).astype(np.float32)
    y = 2 * x[:, 0] + np.sin(2 * x[:, 1]) - x[:, 2] + rng.normal(0, 0.1, size=len(x))
    train_size = 30
    splitter = KFold(3, shuffle=True, random_state=1)
    if profile == "multi-stage":
        steps = [
            splitter, Ridge(alpha=4.0), PLSRegression(n_components=2),
            {"model": MetaModel(Ridge(alpha=0.1), name="stage_one")},
            {"model": MetaModel(
                Ridge(alpha=0.8), name="stage_two", source_models=["stage_one", "Ridge"],
                stacking_config=StackingConfig(level=StackingLevel.LEVEL_2),
            )},
        ]
    else:
        steps = [splitter, {"model": ResidualModel(
            base=PLSRegression(n_components=2), learner=Ridge(alpha=0.25), lam=-0.5, gate=False,
        )}]
    order = np.asarray([35, 30, 37, 32])
    ids = ["scan.Z", "lot_12-b", "scan.A", "scan.17"]
    data = {"X": x[order], "sample_ids": ids}
    project = tmp_path / "workspace"
    native_workspace(project, "create", project_id=f"composite-{profile}")
    with nirs4all.run(
        steps, (x, y, {"train": train_size}), workspace_path=project, engine="dag-ml",
        refit=True, save_artifacts=True, save_charts=False, verbose=0,
    ) as training:
        catalog = native_workspace(project, "list", read_only=True)
        (receipt,) = training.per_dataset.values()
        run_id = receipt["run_id"]
        (entry,) = [row for row in catalog["result"]["runs"] if row["run_id"] == run_id]
        assert entry["model_retained"]
        experiment = native_workspace(
            project, "query", read_only=True, run_id=run_id,
            expected_workspace_id=catalog["workspace_id"], expected_revision=catalog["revision"],
        )["result"]
        replay_key = "stacking_replay" if profile == "multi-stage" else "residual_replay"
        original_manifest = json.loads((training._dagml_results_dir / "manifest.json").read_bytes())
        composite = experiment["manifest"][replay_key]
        assert composite == original_manifest[replay_key]
        assert composite["producer_node"] == terminal
        assert experiment["manifest"]["host_refit"]["requirement"]["node"] == terminal
        with WorkspaceStore.open_readonly(project) as workspace:
            workspace.check_identity(catalog["workspace_id"], catalog["revision"])
            (descriptor,) = workspace.get_chain_predictions(run_id, partition="test", fold_id="final").to_dicts()
            selected = workspace.get_prediction(descriptor["prediction_id"], load_arrays=True)
        assert selected["result_metadata"]["workspace_run"] == {
            "workspace_id": catalog["workspace_id"], "run_id": run_id, "sha256": entry["sha256"],
        }
        (original,) = [
            row for row in training.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)
            if row["id"] == descriptor["prediction_id"]
        ]
        report = selected["result_metadata"]["dagml_projection"]["score_provenance"]["test"]
        assert report["producer_node"] == terminal
        (stored,) = [
            row for row in experiment["predictions"]
            if row["score_links"].get("test", {}).get("report", {}).get("producer_node") == terminal
            and row["partition"] == "test" and row["fold_id"] == "final"
        ]
        assert stored["sample_ids"] == original["metadata"]["physical_sample_id"]
        assert set(original["sample_indices"]) == set(range(train_size, len(x)))
        measured = dict(zip(original["sample_indices"], np.ravel(original["y_pred"]), strict=True))
        # Compose the captured fitted estimators directly using the recipe's
        # column order and signed residual, independent of the export wrapper.
        models = [artifact["estimator"] for artifact in training._dagml_refit_artifacts]
        ridges = {model.alpha: model for model in models if isinstance(model, Ridge)}
        (pls,) = [model for model in models if isinstance(model, PLSRegression)]
        raw = x[order]
        pls_points = pls.predict(raw).ravel()
        if profile == "multi-stage":
            ridge_points = ridges[4.0].predict(raw).ravel()
            stage_one = ridges[0.1].predict(np.column_stack((ridge_points, pls_points)))
            expected = ridges[0.8].predict(np.column_stack((stage_one, ridge_points)))
        else:
            expected = pls_points - 0.5 * ridges[0.25].predict(raw).ravel()
        np.testing.assert_allclose(expected, [measured[i] for i in order], rtol=1e-6, atol=1e-7)
        assert len(np.unique(expected)) == len(ids)

        with (
            patch.object(Ridge, "fit", side_effect=AssertionError("live replay fitted Ridge")),
            patch.object(PLSRegression, "fit", side_effect=AssertionError("live replay fitted PLS")),
            patch("joblib.load", side_effect=AssertionError("live replay hydrated serialized state")),
        ):
            live = nirs4all.predict(model=selected, data=data, workspace_path=project, engine="dag-ml")
        assert list(live.sample_ids) == ids
        np.testing.assert_allclose(live.y_pred.ravel(), expected, rtol=1e-6, atol=1e-7)

    with (
        patch.object(Ridge, "fit", side_effect=AssertionError("cold replay fitted Ridge")),
        patch.object(PLSRegression, "fit", side_effect=AssertionError("cold replay fitted PLS")),
    ):
        with pytest.raises(ValueError, match="trust_host_state"):
            nirs4all.predict(chain_id=selected["chain_id"], data=data, workspace_path=project, engine="dag-ml")
        forged = deepcopy(selected)
        forged["result_metadata"]["workspace_run"]["sha256"] = "0" * 64
        with (
            patch("joblib.load", side_effect=AssertionError("invalid pin hydrated serialized state")),
            pytest.raises(ValueError, match="(?i)(selection|experiment|pin)"),
        ):
            nirs4all.predict(model=forged, data=data, workspace_path=project, engine="dag-ml", trust_host_state=True)
        cold = nirs4all.predict(model=selected, data=data, workspace_path=project, engine="dag-ml", trust_host_state=True)
    assert list(cold.sample_ids) == ids
    assert cold.metadata["artifact_integrity_verified"] is True
    assert cold.metadata["run_sha256"] == entry["sha256"]
    np.testing.assert_allclose(cold.y_pred.ravel(), expected, rtol=1e-6, atol=1e-7)
    np.testing.assert_array_equal(live.y_pred, cold.y_pred)

    committed = native_workspace(
        project, "query", read_only=True, run_id=run_id,
        expected_workspace_id=catalog["workspace_id"], expected_revision=catalog["revision"],
    )["result"]
    assert committed["manifest"][replay_key] == composite
    inspect = nirs4all.inspect_n4a

    def tampered(*args: Any, **kwargs: Any) -> Any:
        inventory = inspect(*args, **kwargs)
        (manifest,) = (document["json"] for document in inventory["documents"] if document["role"] == "bundle_manifest")
        closure = manifest[f"dagml_{replay_key}"]
        assert closure == composite
        if mutation == "residual-order":
            members = manifest["dagml_residual_artifact_ids"]
            members[0], members[1] = members[1], members[0]
        elif mutation == "residual-feature":
            closure["feature_producer_nodes"] = [closure["learner_producer_node"]]
        elif mutation == "residual-gate":
            closure["gate"] = 0.25
        elif mutation == "stack-first-base":
            closure["stages"][0]["base_producers"][0]["artifact_id"] = "artifact:wrong-base"
        else:
            closure["stages"][0]["meta_artifact_id"] = "artifact:wrong-meta"
        return inventory

    mutations = (
        ("stack-first-base", "stack-intermediate-meta")
        if profile == "multi-stage"
        else ("residual-order", "residual-feature", "residual-gate")
    )
    for mutation in mutations:
        with (
            patch.object(nirs4all, "inspect_n4a", tampered),
            patch("joblib.load", side_effect=AssertionError(f"{mutation} reached Python state hydration")),
            pytest.raises(ValueError, match="captured (stacking|residual) dependencies"),
        ):
            nirs4all.predict(model=selected, data=data, workspace_path=project, engine="dag-ml", trust_host_state=True)
    assert native_workspace(project, "list", read_only=True) == catalog
