"""Publish measured native classifier training evidence to a Core project."""

import json
import sys
from pathlib import Path

import dag_ml
import n4m
import pytest
from nirs4all_core import native_workspace
from nirs4all_core.methods import classification, multimodal
from sklearn.model_selection import GroupKFold

import nirs4all
from nirs4all.pipeline.dagml import methods_classification, methods_multimodal
from tests.integration.api.test_structural_hpo_classification import example


def test_native_classifier_publishes_measured_score_and_observation_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    project = tmp_path / "workspace"
    created = native_workspace(project, "create", project_id="typed-classifier")
    cohort = example.make_dataset(n_classes=3, numeric=True)
    run = nirs4all.run(
        [GroupKFold(3), {"model": example.make_model(("nir",))}], cohort, engine="dag-ml",
        workspace_path=project, random_state=17, save_charts=False, verbose=0,
    )
    assert isinstance(run, methods_multimodal.MethodsMultimodalRunResult)
    with run:
        (metadata,) = run.per_dataset.values()
        outcome = run._methods_multimodal_outcome.to_dict()
        request = run.methods_multimodal_training_request
        package = run._methods_multimodal_package.to_dict()
        assert run.classes_.tolist() == [-9, 17, 103]
        assert metadata["workspace_id"] == created["workspace_id"]
        assert metadata["workspace_revision"] == created["revision"] + 1
        assert metadata["run_id"] == outcome["run_id"]
    run_id = outcome["run_id"]
    (entry,) = native_workspace(project, "list", read_only=True)["result"]["runs"]
    assert entry["run_id"] == run_id
    assert entry["training_request_fingerprint"] == outcome["training_request_fingerprint"]
    assert entry["predictor_node_ids"] == package["predictor_node_ids"]
    assert entry["prediction"] == "unavailable_controller"
    (inventory,) = entry["inventories"]
    assert entry["requirements"] == [
        {"node": node, "runtime": "python", "lock_sha256": inventory["lock_sha256"]} for node in entry["predictor_node_ids"]
    ]
    assert native_workspace(project, "query", read_only=True, run_id=run_id)["result"]["score_set"] == outcome["score_set"]
    observed = native_workspace(project, "query_observations", read_only=True, run_id=run_id)["result"]
    assert observed["blocks"] and observed["blocks"] == outcome["oof_averages"] + outcome["ensemble_averages"]

    exported = tmp_path / "training"
    native_workspace(project, "export_training", read_only=True, run_id=run_id, destination=str(exported))
    assert json.loads((exported / "training_request.json").read_text()) == request
    assert json.loads((exported / "outcome.json").read_text()) == outcome
    assert json.loads((exported / "package.json").read_text()) == package

    components = {
        "controller": multimodal.__file__,
        "n4m": n4m.library_path(),
        "sdk-controller": methods_multimodal.__file__,
        "dag-ml": dag_ml._dag_ml.__file__,
        "classifier-controller": classification.__file__,
        "sdk-classifier-controller": methods_classification.__file__,
    }

    def verify() -> dict[str, int]:
        receipt = native_workspace(project, "verify_installations", read_only=True, run_id=run_id, installations=[{
            "runtime": "python",
            "executable": str(Path(sys.executable).resolve()),
            "components": [{"id": key, "path": str(Path(value).resolve())} for key, value in components.items()],
        }])
        return dict(receipt["result"]["installation_indices"])

    assert verify() == dict.fromkeys(entry["predictor_node_ids"], 0)
    components["classifier-controller"] = multimodal.__file__
    with pytest.raises(RuntimeError, match="runtime_inventory_mismatch"):
        verify()
