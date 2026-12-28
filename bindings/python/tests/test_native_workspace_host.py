"""Publish an experiment and its opaque host state as one catalog entry."""

import hashlib
import json
import os
import sys

import dag_ml
import pytest
from nirs4all_core._native_workspace import native_workspace
from nirs4all_core._results import open_workspace_experiment, save_experiment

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
    # A new run needs no revision: another writer cannot make it wrong.
    receipt = native_workspace(
        root,
        "import_host_experiment",
        artifact=str(source),
        workspace_id=project["workspace_id"],
    )
    assert receipt["revision"] == 1
    with pytest.raises(RuntimeError, match="require manifest.score_links"):
        native_workspace(root, "query_score_summaries", read_only=True, run_id=run_id)
    with pytest.raises(RuntimeError, match="revision_conflict"):
        publish()
    assert publish(expected_revision=1)["revision"] == 1
    [entry] = native_workspace(root, "list")["result"]["runs"]
    assert entry["host_refit"] == refit
    assert entry["model_retained"] is True
    source_ref = {"run_id": run_id, "sha256": entry["sha256"]}
    prediction_request = {
        "prediction_id": "standalone.single-host",
        "prediction": {"schema_version": 1, "points": [[1.0]]},
        "expected_workspace_id": project["workspace_id"],
        "expected_revision": 1,
    }
    with pytest.raises(RuntimeError, match="prediction_source_mismatch"):
        native_workspace(
            root, "append_prediction", **prediction_request,
            source_run={**source_ref, "output_binding_id": "output:base"},
        )
    with pytest.raises(RuntimeError, match="export_experiment_for_replay"):
        native_workspace(
            root, "predict", artifact_id=run_id, dataset={}, prediction_id="inert"
        )
    assert entry["validation_level"] == "native_results_and_opaque_host_bytes"
    assert (
        native_workspace(root, "query", run_id=run_id)["result"]["score_set"] == scores
    )
    assert native_workspace(root, "verify_objects")["result"]["object_count"] == 5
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


def test_unmeasured_host_refit_requires_selected_lineage_before_commit(tmp_path):
    root = tmp_path / "workspace"
    project = native_workspace(root, "create", project_id="unmeasured")
    run_id, winner, producer = "run:opaque-unmeasured", "variant:winner", "model:terminal"
    state_path = tmp_path / "controller.py"
    executed = tmp_path / "executed"
    state = f"open({str(executed)!r},'w').close()".encode()
    state_path.write_bytes(state)
    installation = {
        "runtime": "python",
        "executable": os.path.realpath(sys.executable),
        "components": [{"id": "controller", "path": str(state_path)}],
    }
    lock = native_workspace(root, "runtime_inventory", installation=installation)["result"]
    refit = {
        "sha256": hashlib.sha256(state).hexdigest(),
        "codec": "test-inert",
        "controller_id": "test:controller",
        "controller_version": "1.0.0",
        "requirement": {"node": producer, "runtime": "python", "lock_sha256": lock["lock_sha256"]},
    }
    lineage = {
        "schema": "dag-ml.refit-lineage.v1",
        "record_id": "lineage:terminal:REFIT:winner",
        "run_id": "run:publisher-dag",
        "node_id": producer,
        "phase": "REFIT",
        "controller_id": refit["controller_id"],
        "controller_version": refit["controller_version"],
        "variant_id": winner,
        "params_fingerprint": "a" * 64,
        "artifact": {
            "id": "artifact:terminal:refit:winner",
            "kind": "mock_model",
            "controller_id": refit["controller_id"],
        },
    }
    key = {
        "producer_node": producer, "producer_port": "oof", "variant_id": winner,
        "partition": "validation", "fold_id": "fold:0", "level": "sample",
    }
    scores = {
        "schema_version": 2, "plan_id": "plan:opaque", "selection_metric": "rmse",
        "reports": [{**key, "row_count": 2, "target_width": 1, "target_names": ["y"], "metrics": {"rmse": 0.5}}],
    }
    row = {
        "dataset": "example", "config_name": "base", "variant_id": winner, "model_name": "terminal",
        "partition": "val", "fold_id": "fold:0", "refit_context": "",
        "sample_indices": [0, 1], "sample_ids": ["b", "a"],
        "y_true": [1.0, 2.0], "y_pred": [1.5, 1.5], "y_true_shape": [2], "y_pred_shape": [2],
        "y_proba": [], "y_proba_shape": [], "weights": [], "arrays_present": True,
        "val_score": 0.5, "test_score": None, "train_score": None,
        "scores": {"val": {"rmse": 0.5}}, "metric": "rmse", "task_type": "regression",
        "target_width": 1, "target_names": ["y"],
        "score_links": {"val": {"report": key, "purpose": "measurement"}},
    }
    manifest = {
        "schema_version": 2, "engine": "dag-ml", "run_id": run_id, "selected_variant_id": winner,
        "files": {"score_set": "score_set.json", "predictions": "predictions.parquet"},
        "score_set_hash": hashlib.sha256(json.dumps(scores, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "score_links": "dag-ml.score-links.v1", "refit_lineage": lineage,
    }

    def prepare(name, descriptor):
        triple = tmp_path / f"results-{name}"
        triple.mkdir()
        dag_ml.write_native_results_v2(triple, {**manifest, "host_refit": descriptor}, scores, [row])
        source = tmp_path / name
        save_experiment(triple, source, run_id=run_id, winner_variant_id=winner)
        (source / "host_state").write_bytes(state)
        return source

    def publish(source):
        return native_workspace(
            root, "import_host_experiment", artifact=str(source),
            workspace_id=project["workspace_id"], expected_revision=project["revision"],
        )

    empty = native_workspace(root, "list", read_only=True)
    for name, descriptor in (
        ("wrong-controller", {**refit, "controller_id": "test:another"}),
        ("wrong-version", {**refit, "controller_version": "2.0.0"}),
        ("wrong-producer", {**refit, "requirement": {**refit["requirement"], "node": "model:another"}}),
    ):
        source = prepare(name, descriptor)
        with pytest.raises(RuntimeError, match="host_refit_lineage_mismatch"):
            publish(source)
        assert native_workspace(root, "list", read_only=True) == empty
        assert not list((root / "objects").iterdir())

    wrong_winner = prepare("wrong-winner", refit)
    index_path = wrong_winner / "experiment.json"
    index = json.loads(index_path.read_bytes())
    index["winner_variant_id"] = "variant:other"
    index_path.write_text(json.dumps(index), encoding="utf-8")
    with pytest.raises(RuntimeError, match="native result identity disagrees with experiment"):
        publish(wrong_winner)
    assert native_workspace(root, "list", read_only=True) == empty
    assert not list((root / "objects").iterdir())

    source = prepare("valid-unmeasured", refit)
    published = publish(source)
    assert published["revision"] == project["revision"] + 1
    [entry] = native_workspace(root, "list", read_only=True)["result"]["runs"]
    assert entry["host_refit"] == refit
    assert entry["model_retained"]
    assert entry["validation_level"] == "native_results_and_unmeasured_host_refit"
    view = open_workspace_experiment(root, run_id, expected_revision=published["revision"])
    assert view.winner_variant_id == winner and view.model_archive is None
    assert view.view["manifest"]["refit_lineage"] == lineage
    assert view.view["score_set"] == scores
    [validation] = view.predictions()
    assert validation["partition"] == "val" and validation["fold_id"] == "fold:0"
    assert validation["sample_ids"] == ["b", "a"]
    assert validation["y_pred"] == [1.5, 1.5]
    assert validation["test_score"] is None and validation["train_score"] is None
    destination = tmp_path / "export-unmeasured"
    native_workspace(root, "export_run", read_only=True, run_id=run_id, destination=str(destination))
    assert (destination / "host_state").read_bytes() == state
    assert not executed.exists()


def test_named_host_refits_bind_repeated_producer_to_exact_measured_outputs(tmp_path):
    root = tmp_path / "workspace"
    project = native_workspace(root, "create", project_id="named-host")
    run_id, producer = "run:named-host", "model:source"
    winner, runner_up = "variant:winner", "variant:runner-up"
    marker = tmp_path / "executed"
    state = f"open({str(marker)!r},'w').close()".encode()
    runtime = tmp_path / "controller.py"
    runtime.write_bytes(state)
    installation = {
        "runtime": "python",
        "executable": os.path.realpath(sys.executable),
        "components": [{"id": "controller", "path": str(runtime)}],
    }
    lock = native_workspace(root, "runtime_inventory", installation=installation)["result"]
    requirement = {"node": producer, "runtime": "python", "lock_sha256": lock["lock_sha256"]}
    reports, rows, outputs = [], [], []
    for rank, (variant, partition, role) in enumerate(
        ((winner, "final", "train"), (runner_up, "test", "test")), start=1,
    ):
        key = {
            "producer_node": producer, "producer_port": "oof", "variant_id": variant,
            "partition": partition, "fold_id": None, "level": "sample",
        }
        reports.append({**key, "row_count": 2, "target_width": 1, "target_names": ["y"], "metrics": {"rmse": 0.5}})
        rows.append({
            "dataset": "example", "config_name": f"rank-{rank}", "variant_id": variant,
            "model_name": "source", "partition": role, "fold_id": "final", "refit_context": "refit",
            "sample_indices": [0, 1], "sample_ids": ["b", "a"],
            "y_true": [1.0, 2.0], "y_pred": [1.5, 1.5], "y_true_shape": [2], "y_pred_shape": [2],
            "y_proba": [], "y_proba_shape": [], "weights": [], "arrays_present": True,
            "val_score": None, "test_score": 0.5 if role == "test" else None,
            "train_score": 0.5 if role == "train" else None, "scores": {role: {"rmse": 0.5}},
            "metric": "rmse", "task_type": "regression", "target_width": 1, "target_names": ["y"],
            "score_links": {role: {"report": key, "purpose": "measurement"}},
        })
        outputs.append({
            "output_binding_id": "output:source_0" if rank == 1 else "output:source_0:rank:2",
            "artifact_id": f"artifact:{producer}:nirs4all:refit:{variant}",
            "variant_id": variant, "producer_port": "oof", "controller_id": "test:controller",
            "controller_version": "1.0.0", "requirement": requirement,
        })
    scores = {"schema_version": 2, "plan_id": "plan:named-host", "selection_metric": "rmse", "reports": reports}
    state_sha256 = hashlib.sha256(state).hexdigest()
    manifest = {
        "schema_version": 2, "engine": "dag-ml", "run_id": run_id, "selected_variant_id": winner,
        "files": {"score_set": "score_set.json", "predictions": "predictions.parquet"},
        "score_set_hash": hashlib.sha256(json.dumps(scores, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "score_links": "dag-ml.score-links.v1",
    }

    def prepare(name, named_outputs, *, linked=True):
        triple = tmp_path / f"results-{name}"
        triple.mkdir()
        descriptor = {"codec": "test-inert", "sha256": state_sha256, "outputs": named_outputs}
        header = {**manifest, "host_refit": descriptor}
        if linked:
            predictions = rows
        else:
            del header["score_links"]
            predictions = [{k: v for k, v in row.items() if k != "score_links"} for row in rows]
        dag_ml.write_native_results_v2(triple, header, scores, predictions)
        source = tmp_path / name
        save_experiment(triple, source, run_id=run_id, winner_variant_id=winner)
        (source / "host_state").write_bytes(state)
        return source

    def publish(source):
        return native_workspace(
            root, "import_host_experiment", artifact=str(source),
            workspace_id=project["workspace_id"], expected_revision=project["revision"],
        )

    first, second = outputs
    empty = native_workspace(root, "list", read_only=True)
    invalid_outputs = "invalid_host_refit_outputs"
    mismatch = "host_refit_controller_mismatch"
    for name, invalid, error in (
        ("wrong-port", [first, {**second, "producer_port": "proba"}], invalid_outputs),
        ("missing-port", [first, {k: v for k, v in second.items() if k != "producer_port"}], "HostDeclaration"),
        ("wrong-variant", [first, {**second, "variant_id": "variant:absent"}], invalid_outputs),
        ("duplicate-binding", [first, {**second, "output_binding_id": first["output_binding_id"]}], invalid_outputs),
        ("duplicate-scope", [first, {**first, "output_binding_id": second["output_binding_id"],
                                     "artifact_id": "artifact:alias"}], invalid_outputs),
        ("duplicate-artifact", [first, {**second, "artifact_id": first["artifact_id"]}], invalid_outputs),
        ("conflicting-controller", [first, {**second, "controller_id": "test:other-controller"}], mismatch),
        ("conflicting-controller-version", [first, {**second, "controller_version": "2.0.0"}], mismatch),
        ("conflicting-runtime-lock", [first, {**second, "requirement": {**requirement, "lock_sha256": "b" * 64}}], mismatch),
        ("one-output", [first], invalid_outputs),
        ("unlinked-report", outputs, invalid_outputs),
    ):
        source = prepare(name, invalid, linked=name != "unlinked-report")
        with pytest.raises(RuntimeError, match=error):
            publish(source)
        assert native_workspace(root, "list", read_only=True) == empty, name
        assert not list((root / "objects").iterdir()), name

    source = prepare("valid", outputs)
    published = publish(source)
    assert published["revision"] == project["revision"] + 1
    [entry] = native_workspace(root, "list", read_only=True)["result"]["runs"]
    assert entry["model_retained"]
    assert entry["validation_level"] == "native_results_and_opaque_host_bytes"
    assert entry["host_refit"] == {"codec": "test-inert", "sha256": state_sha256, "outputs": outputs}
    assert entry["requirements"] == [requirement]
    plan = native_workspace(root, "plan_installations", read_only=True, run_id=run_id)["result"]
    assert set(plan["controllers"]) == {producer}
    assert plan["controllers"][producer]["controller_id"] == first["controller_id"]
    assert plan["controllers"][producer]["controller_version"] == first["controller_version"]
    native_workspace(root, "verify_installations", read_only=True, run_id=run_id, installations=[installation])
    experiment = open_workspace_experiment(root, run_id, expected_revision=published["revision"])
    assert experiment.view["score_set"] == scores
    assert experiment.predictions() == rows
    destination = tmp_path / "export-named"
    native_workspace(root, "export_run", read_only=True, run_id=run_id, destination=str(destination))
    assert (destination / "host_state").read_bytes() == state
    catalog = native_workspace(root, "list", read_only=True)
    pin = {
        "expected_workspace_id": project["workspace_id"],
        "expected_revision": published["revision"],
    }
    prediction_request = {
        "prediction_id": "standalone.named-host",
        "prediction": {"schema_version": 1, "points": [[0.5], [2.5]], "sample_labels": ["b", "a"]},
    }
    source_ref = {"run_id": run_id, "sha256": entry["sha256"]}
    selected = {**source_ref, "output_binding_id": second["output_binding_id"]}
    for invalid_source in (
        source_ref,
        {**source_ref, "output_binding_id": "output:missing"},
        {**selected, "sha256": "0" * 64},
    ):
        with pytest.raises(RuntimeError, match="prediction_source_mismatch"):
            native_workspace(
                root, "append_prediction", **prediction_request, **pin, source_run=invalid_source,
            )
    assert native_workspace(root, "list", read_only=True) == catalog

    receipt = native_workspace(root, "append_prediction", **prediction_request, **pin, source_run=selected)
    assert receipt["result"]["source_run"] == selected
    with pytest.raises(RuntimeError, match="revision_conflict"):
        native_workspace(root, "append_prediction", **prediction_request, **pin, source_run=selected)
    [original] = native_workspace(root, "read_predictions", read_only=True)["result"]
    assert original["source_run"] == selected
    assert original["prediction"]["sample_labels"] == ["b", "a"]
    native_workspace(
        root, "remove_run", run_id=run_id,
        workspace_id=project["workspace_id"], expected_revision=receipt["revision"],
    )
    restored = native_workspace(
        root, "read_prediction", prediction_id=prediction_request["prediction_id"], read_only=True,
    )
    assert restored["result"] == original
    assert not marker.exists()
