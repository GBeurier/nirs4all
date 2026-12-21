"""Private single-worker RAW transport and Python Methods regression entry point."""

from __future__ import annotations

import json
import os
import shlex
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, TextIO

from .methods_multimodal import PYTHON_CONTROLLER, _validate_regression_targets, controller_for_graph
from .process_adapter import _error, describe
from .worker_environment import controlled_python


def _version(frame: dict[str, Any]) -> None:
    version = frame.get("schema_version")
    if type(version) is not int or version != 1:
        raise ValueError("Expected DAG process schema version 1")


def _artifact(controller: Any, task: dict[str, Any]) -> dict[str, Any]:
    """Translate the DAG transport enum to the installed Core callback."""
    _version(task)
    op = task["operation"]
    fields = task.keys() - {"schema_version", "operation"}
    if controller.allow_fit and op == "export_artifact_payload" and fields == {"artifact_id"}:
        payload = controller.artifact({"operation": "export", "artifact_id": task["artifact_id"]})
        return {"operation": "exported_artifact_payload", "schema_version": 1, "payload": payload}
    if not controller.allow_fit:
        if op == "hydrate_artifact_payload" and fields == {"request", "payload"}:
            values = task["payload"]
            if not isinstance(values, list) or not all(type(v) is int and 0 <= v <= 255 for v in values):
                raise ValueError("Expected a JSON byte array")
            handle = controller.artifact({"operation": "hydrate", "request": task["request"], "payload": values})
            return {"operation": "hydrated_artifact_payload", "schema_version": 1, "handle": handle}
        if op == "release_hydrated_artifact_payload" and fields == {"handle"}:
            controller.artifact({"operation": "release", "handle": task["handle"]})
            return {"operation": "released_hydrated_artifact_payload", "schema_version": 1}
    raise ValueError("Unsupported artifact operation for this worker")


def serve(
    controller: Any, infile: TextIO, outfile: TextIO, *, lifecycle: Path | None = None, borrowed_source: str | None = None,
) -> None:
    """Close native handles on EOF, failure and normal shutdown."""
    def emit(message: dict[str, Any]) -> None:
        print(json.dumps(message, allow_nan=False, separators=(",", ":")), file=outfile, flush=True)

    ready = False
    phases = {"FIT_CV", "REFIT"} if controller.allow_fit else {"PREDICT"}
    try:
        for line in infile:
            frame = json.loads(line)
            _version(frame)
            kind = frame["type"]
            if not ready:
                if (kind != "init" or frame["controller_id"] != controller.controller_id
                        or type(frame["worker_index"]) is not int or frame["worker_index"] != 0
                        or type(frame["worker_count"]) is not int or frame["worker_count"] != 1):
                    raise ValueError("Expected one matching controller")
                ready = True
                emit({"type": "ack", "schema_version": 1, "status": "initialized"})
            elif kind == "task" and frame["task"]["phase"] in phases:
                options = {"borrowed_source": borrowed_source} if borrowed_source is not None else {}
                emit({"type": "result", "schema_version": 1, "result": controller.operator(frame["task"], **options)})
            elif kind == "portable_artifact":
                emit({"type": kind, "schema_version": 1, "result": _artifact(controller, frame["task"])})
            elif kind == "close":
                break
            else:
                raise ValueError("Unsupported frame or phase for this worker")
        else:
            return
    except Exception as exc:
        emit(_error("methods_process", str(exc)))
        return
    finally:
        controller.close()
        # DAG can terminate the child as soon as it receives the close acknowledgement.
        if lifecycle is not None:
            lifecycle.write_text(json.dumps(controller.audit, allow_nan=False), encoding="utf-8")
    emit({"type": "ack", "schema_version": 1, "status": "closed"})


def _check_data(cohort: Any, envelopes: dict[str, Any], training: bool) -> list[str]:
    """Match the actual IO rows, labels and groups to the supplied DAG populations."""
    from nirs4all.data.multimodal import MultimodalSpectroDataset

    from .envelope import build_envelope, build_prediction_envelope, build_test_envelope, source_ids
    from .folds import _group_ids_for_pool
    from .identity import mint_identity
    from .raw_training_lowerer import _array_content_fingerprint

    if type(training) is not bool:
        raise ValueError("Expected an explicit training or replay mode")
    spectro = MultimodalSpectroDataset(cohort)
    identity = mint_identity(spectro)
    envelope, = envelopes.values()

    def check(scope: dict[str, Any], key: str, rows: list[int] | None, groups: dict[int, str] | None = None) -> None:
        if rows is None:
            current = build_prediction_envelope(spectro, identity)
        elif key == "relations":
            current = build_test_envelope(spectro, identity, rows, envelope)
        else:
            current = build_envelope(spectro, identity, sample_ints=rows, group_by_sample=groups)
        target = _array_content_fingerprint("y", cohort.y[rows]) if training else None
        if (scope[key] != current["coordinator_relations"]
                or scope["data_content_fingerprint"] != spectro.content_hash(sample_rows=rows)
                or scope.get("target_content_fingerprint") != target):
            raise ValueError("Methods process dataset does not match the DAG population")

    prediction = envelope.get("predict_cohort")
    if training:
        _validate_regression_targets(cohort, refit=True)
        if cohort.groups is None:
            raise ValueError("Methods process training requires grouped, complete regression targets")
        pool = spectro.index_column("sample", {"partition": "train"})
        check(envelope, "coordinator_relations", pool, _group_ids_for_pool(pool, cohort.groups[pool]))
        test = spectro.index_column("sample", {"partition": "test"})
        if bool(test) != bool(prediction):
            raise ValueError("Methods process test population mismatch")
        if test:
            if prediction["role"] != "external_test" or prediction["target_names"] != ["y"]:
                raise ValueError("Expected the external test population for y")
            all_groups = _group_ids_for_pool(pool + test, cohort.groups[pool + test])
            if {all_groups[i] for i in pool}.intersection(all_groups[i] for i in test):
                raise ValueError("Training groups overlap the external test population")
            check(prediction, "relations", test)
    else:
        if cohort.y is not None or cohort.target_names or not prediction or prediction["role"] != "inference":
            raise ValueError("Methods process replay requires target-free inference")
        check(envelope, "coordinator_relations", None)
        check(prediction, "relations", None)
    return source_ids(spectro)


def run_methods_process(
    *, dagml_cli: str, interpreter: str, worker_site: Path, workdir: Path, dataset: dict[str, Any],
    request: dict[str, Any], inputs: dict[str, Any], package: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run a signed training or replay request in a fresh trusted installation."""
    from nirs4all_core.methods.multimodal import manifest_for_host

    from .cli_runner import _prepare_cli_workdir, _run_cli

    params = {}
    files: dict[str, Any] = {"request": request}
    manifest = manifest_for_host()
    if package is None:
        graph = request["graph"]
        bindings = request["campaign"]["data_bindings"]
        binding, = bindings[graph["nodes"][0]["id"]]
        options = request["options"]
        resources = options["resources"]
        if (not options["refit"] or request["controller_manifests"] != [manifest] or options["artifacts"]["fitted_artifacts"] != "portable_required"
                or resources["gpu_devices"] or options["scheduler"]["kind"] != "sequential"):
            raise ValueError("Expected the installed portable Methods CPU training profile")
        threads = resources["cpu_threads"]
        envelopes = inputs["data_envelopes"]
        envelope, = envelopes.values()
        if inputs["relations"] != envelope["coordinator_relations"]:
            raise ValueError("Training relations differ from the bound data envelope")
        files.update({"data-envelopes": envelopes, "relations": inputs["relations"], "influence": inputs["training_influence"]})
        command = [dagml_cli, "execute-training", "--outcome-id", "outcome:methods.multimodal", "--run-id", "run:methods.multimodal",
                   "--bundle-id", "bundle:methods.multimodal", "--package-id", "predictor:methods.multimodal"]
    else:
        plan = package["effective_plan"]
        graph = plan["graph_plan"]["graph"]
        node, = plan["node_plans"].values()
        binding, = node["data_bindings"]
        if node["controller_id"] != PYTHON_CONTROLLER or package["fitted_artifact_mode"] != "portable_required" or request["phase"] != "PREDICT":
            raise ValueError("Expected a portable Python Methods predictor")
        params = {node["node_id"]: node.get("params", {})}
        threads = 1
        envelopes = inputs["envelopes"]
        files.update({"package": package, "envelopes": envelopes, "trusted-controllers": [manifest]})
        command = [dagml_cli, "run-process-loaded-predictor-replay"]

    if [node["operator"]["type"] for node in graph["nodes"]] != ["N4mMultimodalPipeline"]:
        raise ValueError("Only one Methods multimodal regression model is supported")
    config = workdir / "worker.json"
    _prepare_cli_workdir(worker_site, interpreter, dagml_cli, workdir, str(config), None, graph)
    config.write_text(json.dumps({"dataset": dataset, "training": package is None, "manifest": manifest, "graph": graph, "params": params,
                                  "source_ids": binding["source_ids"], "envelopes": envelopes}, allow_nan=False), encoding="utf-8")
    shim = workdir / "n4a_adapter"
    launch = [*controlled_python(interpreter, worker_site), "nirs4all.pipeline.dagml.methods_process", str(config)]
    shim.write_text(f'#!/bin/sh\nexec {shlex.join(launch)} "$@"\n', encoding="utf-8")
    shim.chmod(0o700)
    for name, value in files.items():
        path = workdir / f"{name}.json"
        path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")
        command.extend([f"--{name}", str(path)])
    output = workdir / "output.json"
    command.extend(["--adapter", str(shim), "--output", str(output)])
    result = _run_cli(command, {"DAGML_ADAPTER_ALLOWLIST": str(shim)}, worker_site, threads)
    if result.returncode:
        raise RuntimeError(f"Methods process failed: {result.stderr}")
    return dict(json.loads(output.read_text(encoding="utf-8")))


def _run_worker(path: Path, mode: str, adapter_id: str, factory: Callable[[dict[str, Any]], Any]) -> None:
    """Run a local factory chosen by trusted launcher code, never by a model."""
    if mode == "--describe":
        description = describe()
        description.update(adapter_id=adapter_id, supported_modes=["jsonl"])
        description["capabilities"].append("portable_artifact_bridge_v1")
        print(json.dumps(description))
        return
    if mode != "--jsonl":
        raise ValueError("RAW requires a persistent JSONL worker")
    # Native libraries can write directly to fd 1. Reserve its original pipe for JSONL.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8") as protocol:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        config = json.loads(path.read_text(encoding="utf-8"))
        controller = factory(config)
        if "nir_lease" in config:
            # Only the worker process owns this inherited fd. The controller
            # retains an independent mapping for the lifetime of its arrays.
            os.close(json.loads(config["nir_lease"])["fd"])
        serve(controller, sys.stdin, protocol, lifecycle=path.with_name("lifecycle.json"),
              borrowed_source="nir" if "nir_lease" in config else None)


def _methods_controller(config: dict[str, Any]) -> Any:
    from nirs4all_core.methods.multimodal import manifest_for_host
    from nirs4all_io import MultimodalDataset

    if config["manifest"] != manifest_for_host():
        raise ValueError("Worker Methods manifest differs from the trusted installation")
    data = config["dataset"]
    if "nir_lease" in config:
        from nirs4all_core.shared_signal import map_signal

        if config["training"] or data["y"] is not None or data["target_names"]:
            raise ValueError("Sealed signals require target-free replay")
        # Binding IDs follow cohort order, even when encoders use a subset.
        (index, nir), = [(i, s) for i, s in enumerate(data["sources"]) if s["name"] == "nir"]
        if nir["axes"] != ["sample", "wavelength"] or nir["axis_units"] != {"wavelength": "nm"}:
            raise ValueError("Sealed signals require wavelengths in nm")
        mapped = map_signal(config["nir_lease"], source_id=config["source_ids"][index], sample_ids=data["sample_ids"],
                            wavelengths=nir["axis_coordinates"]["wavelength"])
        descriptor = json.loads(config["nir_lease"])
        cohort = MultimodalDataset.from_dict(data, borrowed_sources={"nir": mapped})
    else:
        cohort = MultimodalDataset.from_dict(data)
    _check_data(cohort, config["envelopes"], config["training"])
    controller = controller_for_graph(config["graph"], cohort, allow_fit=config["training"], node_params=config["params"],
                                      binding_source_ids=config["source_ids"], binding_controller_id=PYTHON_CONTROLLER)
    if "nir_lease" in config:
        if controller.sources["nir"]["values"].ctypes.data != mapped.ctypes.data:
            raise ValueError("Sealed NIR mapping was copied during controller setup")
        controller.audit.append({
            "operation": "map_readonly", "profile": descriptor["profile"], "payload_bytes": mapped.nbytes,
            "copied_bytes": 0, "tensor_fingerprint": descriptor["tensor"]["tensor_fingerprint"],
        })
    return controller


if __name__ == "__main__":
    _run_worker(Path(sys.argv[1]), sys.argv[2], "nirs4all-methods-raw", _methods_controller)
