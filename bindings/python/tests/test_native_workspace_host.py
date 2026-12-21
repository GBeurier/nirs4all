"""Publish an experiment and its opaque host state as one catalog entry."""

import hashlib
import json
import os
import sys

import dag_ml
import pytest
from nirs4all_core import native_workspace, open_workspace_experiment, save_experiment

pytestmark = pytest.mark.skipif(
    not os.environ.get("NIRS4ALL_CORE_CLI"),
    reason="native CLI required",
)


@pytest.mark.parametrize(
    ("partition", "fold"), [("final", None), ("validation", "0"), ("final", "0")]
)
def test_host_refit_is_bound_to_the_experiment_and_never_executed(
    tmp_path, partition, fold
):
    root = tmp_path / "workspace"
    project = native_workspace(root, "create", project_id="test")
    triple = tmp_path / "results"
    run_id = "run:opaque"
    triple.mkdir()
    winner, producer = "variant:base", "model:base"
    scores = {
        "reports": [
            {
                "variant_id": winner,
                "producer_node": producer,
                "partition": partition,
                "fold_id": fold,
                "metrics": {"rmse": 0.5},
            }
        ]
    }
    manifest_path = triple / "manifest.json"
    manifest = {
        "schema_version": 2,
        "engine": "dag-ml",
        "run_id": run_id,
        "selected_variant_id": winner,
        "files": {"score_set": "score_set.json", "predictions": "predictions.parquet"},
        "score_set_hash": hashlib.sha256(
            json.dumps(scores, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    }
    prediction = {
        "dataset": "example",
        "config_name": "base",
        "variant_id": winner,
        "model_name": "base",
        "partition": "train",
        "fold_id": "final",
        "refit_context": "refit",
        "sample_indices": [0, 1],
        "sample_ids": ["b", "a"],
        "y_true": [1.0, 2.0],
        "y_pred": [1.5, 1.5],
        "y_true_shape": [2],
        "y_pred_shape": [2],
        "y_proba": [],
        "y_proba_shape": [],
        "weights": [],
        "arrays_present": True,
        "val_score": None,
        "test_score": None,
        "train_score": 0.5,
        "scores": {"rmse": 0.5},
        "metric": "rmse",
        "task_type": "regression",
        "target_width": 1,
        "target_names": ["y"],
    }
    dag_ml.write_native_results_v2(triple, manifest, scores, [prediction])
    marker = tmp_path / "executed"
    state = f"open({str(marker)!r},'w').close()".encode()
    runtime = tmp_path / "controller.py"
    runtime.write_bytes(state)
    installation = {
        "runtime": "python",
        "executable": os.path.realpath(sys.executable),
        "components": [{"id": "controller", "path": str(runtime)}],
    }
    lock = native_workspace(root, "runtime_inventory", installation=installation)[
        "result"
    ]
    refit = {
        "sha256": hashlib.sha256(state).hexdigest(),
        "codec": "test-inert",
        "controller_id": "test:controller",
        "controller_version": "1.0.0",
        "requirement": {
            "node": producer,
            "runtime": "python",
            "lock_sha256": lock["lock_sha256"],
        },
    }

    def prepare(name, node):
        refit["requirement"]["node"] = node
        manifest["host_refit"] = refit
        manifest_path.write_text(json.dumps(manifest))
        directory = tmp_path / name
        save_experiment(triple, directory, run_id=run_id, winner_variant_id=winner)
        (directory / "host_state").write_bytes(state)
        return directory

    invalid = prepare("unrelated", "missing:producer")
    source = prepare("valid", producer)
    request = {
        "artifact": str(source),
        "workspace_id": project["workspace_id"],
        "expected_revision": 0,
    }

    def publish(**changes):
        return native_workspace(
            root, "import_host_experiment", **{**request, **changes}
        )

    if partition != "final" or fold is not None:
        with pytest.raises(RuntimeError, match="host_refit_producer_mismatch"):
            publish()
        assert native_workspace(root, "list")["revision"] == 0
        return

    with pytest.raises(RuntimeError, match="host_refit_profile_mismatch"):
        native_workspace(root, "import_experiment", artifact=str(source))
    with pytest.raises(RuntimeError, match="revision_required"):
        native_workspace(
            root,
            "import_host_experiment",
            artifact=str(source),
            workspace_id=project["workspace_id"],
        )
    with pytest.raises(RuntimeError, match="workspace_identity_mismatch"):
        publish(workspace_id="other")
    with pytest.raises(RuntimeError, match="host_refit_producer_mismatch"):
        publish(artifact=str(invalid))
    (source / "host_state").write_bytes(b"replaced")
    with pytest.raises(RuntimeError, match="object_integrity"):
        publish()
    empty = native_workspace(root, "list")
    assert empty["revision"] == 0 and not empty["result"]["runs"]
    (source / "host_state").write_bytes(state)
    assert publish()["revision"] == 1
    with pytest.raises(RuntimeError, match="require manifest.score_links"):
        native_workspace(root, "query_score_summaries", read_only=True, run_id=run_id)
    with pytest.raises(RuntimeError, match="revision_conflict"):
        publish()
    assert publish(expected_revision=1)["revision"] == 1
    [entry] = native_workspace(root, "list")["result"]["runs"]
    assert entry["host_refit"] == refit
    assert entry["model_retained"] is True
    with pytest.raises(RuntimeError, match="export_experiment_for_replay"):
        native_workspace(
            root, "predict", artifact_id=run_id, dataset={}, prediction_id="inert"
        )
    assert entry["validation_level"] == "native_results_and_opaque_host_bytes"
    assert (
        native_workspace(root, "query", run_id=run_id)["result"]["score_set"] == scores
    )
    assert native_workspace(root, "verify_objects")["result"]["object_count"] == 6
    backup = tmp_path / "backup"
    native_workspace(root, "backup", destination=str(backup))
    plan = native_workspace(backup, "plan_installations", run_id=run_id)["result"]
    assert plan["controllers"][producer]["controller_id"] == refit["controller_id"]
    verify = {"run_id": run_id, "installations": [installation]}
    native_workspace(backup, "verify_installations", **verify)
    runtime.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="runtime_inventory_mismatch"):
        native_workspace(backup, "verify_installations", **verify)
    destination = tmp_path / "export"
    native_workspace(backup, "export_run", run_id=run_id, destination=str(destination))
    assert (destination / "host_state").read_bytes() == state
    (backup / "objects" / refit["sha256"]).write_bytes(b"changed")
    catalog = native_workspace(backup, "list", read_only=True)
    exact = native_workspace(backup, "query", run_id=run_id, read_only=True)["result"]
    experiment = open_workspace_experiment(backup, run_id, expected_revision=1)
    assert experiment.workspace_id == catalog["workspace_id"]
    assert experiment.workspace_revision == 1
    assert experiment.winner_variant_id == winner
    assert experiment.view == exact
    assert experiment.predictions() == [prediction]
    assert experiment.compare() == [{**scores["reports"][0], "is_winner": True}]
    assert experiment.model_archive is None
    with pytest.raises(RuntimeError, match="revision_conflict"):
        open_workspace_experiment(backup, run_id, expected_revision=0)
    assert open_workspace_experiment(backup, run_id).view == exact
    assert native_workspace(backup, "list", read_only=True) == catalog
    with pytest.raises(RuntimeError, match="object_integrity"):
        native_workspace(
            backup, "export_run", run_id=run_id, destination=str(tmp_path / "bad")
        )
    assert not (tmp_path / "bad").exists()
    assert not marker.exists()
