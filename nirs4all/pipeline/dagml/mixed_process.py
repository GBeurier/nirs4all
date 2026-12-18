"""Explicit Linux CPU host for signed, portable DAG regression runs.

All installations, controller modules and executables come from the local
caller. Archive inspection never constructs this host or starts a process.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import dag_ml
import numpy as np
from nirs4all_core import bind_training_runtimes, native_workspace
from nirs4all_core.methods.multimodal import manifest_for_host
from nirs4all_io import MultimodalDataset, TensorSource

from ._model_process import InstalledModel
from .methods_multimodal import PYTHON_CONTROLLER
from .methods_process import _check_data
from .raw_replay_lowerer import _source_outcome_fingerprint
from .worker_environment import controlled_environment, controlled_python

Document = dict[str, Any]
R_CONTROLLER = "controller:methods.r.regression"


def r_regression_manifest() -> Document:
    """Derive the trusted declaration for a single-source Methods R role."""
    block = manifest_for_host()
    requirements = block["data_requirements"]
    requirements["ports"][0]["multi_source"] = False
    manifest: Document = dag_ml.derive_controller_manifest({
        "controller_id": R_CONTROLLER, "controller_version": "1.0.0", "operator_kind": "model",
        "rng_policy": "externally_deterministic", "added_capabilities": ["consumes_oof_predictions"],
        "input_ports": block["input_ports"], "data_requirements": requirements,
    }).to_dict()
    return manifest


def _write(path: Path, value: Any) -> str:
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")
    return str(path)


def _component(spec: Document, runtime: str, name: str) -> Path:
    component, = spec["components"]
    if spec["runtime"] != runtime or component["id"] != name:
        raise ValueError(f"Expected a managed {runtime} installation with {name}")
    return Path(component["path"])


def _r_payload(cohort: MultimodalDataset, nodes: list[Document], graph: Document, source_ids: list[str], manifest: Document) -> Document:
    """Project one bound complete NIR block, also allowing downstream OOF roles."""
    ids = {node["node_id"] for node in nodes}
    binding, = [binding for node in nodes for binding in node["data_bindings"]]
    source_id, = binding["source_ids"]
    index = source_ids.index(source_id)
    name = list(cohort.sources)[index]
    source = cohort.sources[name]
    if (binding["metadata"]["source_index"] != {source_id: index} or name != "nir" or not isinstance(source, TensorSource)
            or source.axes != ("sample", "wavelength") or source.axis_units != {"wavelength": "nm"}
            or source.axis_coordinates is None or not np.all(source.presence_mask)
            or source.values.dtype.kind not in "fiu" or not np.isfinite(source.values).all()):
        raise ValueError("Expected one complete bound nir source with wavelengths in nm")
    payload = {
        "signed": manifest, "trusted": r_regression_manifest(), "source_id": source_id,
        "operators": {n["id"]: n["operator"] for n in graph["nodes"] if n["id"] in ids},
        "sample_ids": source.sample_ids, "x": source.values.tolist(),
        "wavelengths": np.asarray(source.axis_coordinates["wavelength"]).tolist(), "target_names": ["y"],
    }
    if cohort.y is not None:
        payload["targets"] = {"sample_ids": cohort.sample_ids, "values": cohort.y.tolist()}
    return payload


def _r_command(spec: Document, folder: Path, core: Path, payload: Document) -> list[str]:
    root = _component(spec, "r", "distribution")
    home, lib = root / "R", root / "lib"
    if Path(spec["executable"]) != home / "bin/Rscript":
        raise ValueError("Expected the Rscript from the verified distribution")
    methods = lib / "libn4m.so.2"
    runtime = {
        "RHOME": str(home), "LD_LIBRARY_PATH": f"{home}/lib:{lib}", "LANG": "C.UTF-8",
        "N4M_LIBRARY_PATH": str(methods), "N4M_LIB_PATH": str(methods), "NIRS4ALL_CORE_CLI": str(core),
    }
    command = 'a <- commandArgs(TRUE); cat(nirs4all::nirs4all_prepare_mixed_role(file("stdin"), a[[1L]], a[[2L]])$adapter)'
    prepared = subprocess.run(
        [spec["executable"], "--vanilla", "-e", command, folder, "training" if "targets" in payload else "replay"],
        input=json.dumps(payload, allow_nan=False), text=True, stdout=subprocess.PIPE, check=True, cwd=folder,
        env={**controlled_environment(folder, 1), **runtime, "R_LIBS_USER": str(root / "packages"), "R_LIBS_SITE": "NULL"},
    )
    adapter = folder / "role/run-r-role-adapter"
    if prepared.stdout.strip() != str(adapter) or not adapter.is_file():
        raise ValueError("Unexpected R role launcher")
    return ["/usr/bin/env", *(f"{name}={value}" for name, value in runtime.items()), str(adapter)]


def _launcher(folder: Path, command: list[str]) -> Path:
    path = folder / "launch"
    path.write_text('#!/bin/sh\nset -eu\nexport OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""\n'
                    f'exec {shlex.join(command)} "$@"\n', encoding="utf-8")
    path.chmod(0o700)
    return path


@dataclass(frozen=True)
class MixedProcessHost:
    """Trusted local execution settings for one immutable installation set.

    Supply Core provider installation records and independently approved
    node requirements. Map additional controller IDs to installed Python
    module names. Use a fresh private workdir per call. It contains sensitive
    data and lifecycle logs and belongs to the caller.
    """

    core_cli: Path
    dagml_cli: Path
    installations: list[Document]
    requirements: list[Document]
    modules: dict[str, str] = field(default_factory=dict)

    def _start(self, workdir: Path) -> None:
        if os.name != "posix" or not all(p.is_absolute() for p in (workdir, self.core_cli, self.dagml_cli)):
            raise ValueError("Expected absolute local paths on POSIX")
        if os.pathsep in str(workdir) or workdir.resolve() != workdir:
            raise ValueError("Use a canonical work directory outside the adapter path separator")
        if self.modules.keys() & {PYTHON_CONTROLLER, R_CONTROLLER}:
            raise ValueError("Cannot replace built-in controllers")
        workdir.mkdir(mode=0o700)

    def train(
        self, workspace: Path, *, expected_revision: int, workdir: Path, name: str, request: Document,
        cohort: MultimodalDataset, envelopes: Document, relations: Document, influence: Document,
        resolutions: dict[str, Document] | None = None,
    ) -> Document:
        """Train explicitly and publish the verified pair to an existing project.

        Return the Core import response. Optional resolution records keyed by
        inventory digest contain sha256 and spec for later offline restoration.
        """
        options = request["options"]
        if (not options["refit"] or options["artifacts"]["fitted_artifacts"] != "portable_required"
                or any(o["target_names"] != ["y"] or o["prediction_kind"] != "regression_point" for o in options["outputs"])
                or options["resources"] != {"cpu_threads": 1, "gpu_devices": []} or options["scheduler"]["kind"] != "sequential"):
            raise ValueError("Expected sequential portable training with one CPU thread and refit")
        self._start(workdir)
        path = _write(workdir / "request.json", request)
        bound = bind_training_runtimes(path, {
            "schema": "nirs4all.runtime-bind-training.v1", "requirements": self.requirements, "installations": self.installations,
        }, cli=self.core_cli)
        if bound["training_request_fingerprint"] != request["request_fingerprint"] or set(bound["predictor_node_ids"]) != set(bound["controllers"]):
            raise ValueError("Expected a signed request retaining all controllers for replay")
        plan = dag_ml.project_training_request(request).to_dict()["plan"]
        inventories = []
        for measured in bound["inventories"]:
            inventory = dict(measured)
            if resolutions is not None:
                inventory["resolution"] = resolutions[inventory["lock_sha256"]]
            inventories.append(inventory)
        files = {"data-envelopes": envelopes, "relations": relations, "influence": influence}
        args = ["execute-training", "--run-id", f"run:{name}", "--outcome-id", f"outcome:{name}",
                "--bundle-id", f"bundle:{name}", "--package-id", f"predictor:{name}"]
        result = self._execute(workdir, cohort, bound, plan, envelopes, files, args, request=request)
        return native_workspace(
            workspace, "import_training", cli=self.core_cli, expected_revision=expected_revision, training_request=path,
            outcome=_write(workdir / "outcome.json", result["outcome"]), package=_write(workdir / "package.json", result["portable_package"]),
            requirements=bound["requirements"], inventories=inventories, binding=bound,
        )

    def predict(
        self, workspace: Path, *, expected_revision: int, workdir: Path, run_id: str, package_sha256: str,
        cohort: MultimodalDataset, envelopes: Document,
    ) -> Document:
        """Load a pinned package into fresh, target-free workers without training."""
        self._start(workdir)
        fields: Document = {"cli": self.core_cli, "read_only": True, "run_id": run_id, "expected_revision": expected_revision}
        bound = native_workspace(workspace, "verify_installations", installations=self.installations, **fields)["result"]
        if bound["package_sha256"] != package_sha256 or bound["requirements"] != sorted(self.requirements, key=lambda row: row["node"]):
            raise ValueError("Stored package or runtime requirements differ from local approval")
        folder = workdir / "transfer"
        entry = native_workspace(workspace, "export_training", destination=str(folder), **fields)["result"]
        if entry["sha256"] != package_sha256:
            raise ValueError("Workspace package changed during export")
        package = json.loads((folder / "package.json").read_bytes())
        if any(o["target_names"] != ["y"] or o["prediction_kind"] != "regression_point" for o in package["output_bindings"]):
            raise ValueError("Expected point regression outputs for y")
        replay = dag_ml.sign_training_replay_request({
            "schema_version": 1, "request_id": "replay:mixed", "phase": "PREDICT", "request_fingerprint": "0" * 64,
            "source_outcome_fingerprint": _source_outcome_fingerprint(package), "data_envelope_keys": sorted(envelopes),
            "output_binding_ids": [b["binding_id"] for b in package["output_bindings"]],
        }).to_dict()
        _write(workdir / "request.json", replay)
        return self._execute(workdir, cohort, bound, package["effective_plan"], envelopes,
                             {"envelopes": envelopes, "package": package}, ["run-process-loaded-predictor-replay"], package=package)

    def _execute(
        self, workdir: Path, cohort: MultimodalDataset, bound: Document, plan: Document, envelopes: Document, files: Document,
        args: list[str], *, request: Document | None = None, package: Document | None = None,
    ) -> Document:
        groups: dict[str, list[Document]] = {}
        for node_id, controller in bound["controllers"].items():
            node = plan["node_plans"][node_id]
            if any(node[key] != value for key, value in controller.items()):
                raise ValueError("Bound controller differs from the DAG plan")
            groups.setdefault(controller["controller_id"], []).append(node)
        if set(groups) != {PYTHON_CONTROLLER, R_CONTROLLER, *self.modules} or len(plan["variants"]) != 1:
            raise ValueError("Expected one fixed variant and exactly the approved mixed controllers")
        keys = {f'{n["node_id"]}.{b["input_name"]}' for nodes in groups.values() for n in nodes for b in n["data_bindings"]}
        first = next(iter(envelopes.values()))
        if (set(envelopes) != keys or any(value != first for value in envelopes.values())
                or (request is not None and files["relations"] != first["coordinator_relations"])):
            raise ValueError("Expected one common bound population for all mixed inputs")
        source_ids = _check_data(cohort, {"x": first}, request is not None)
        graph = plan["graph_plan"]["graph"]
        if self.modules and graph["edges"]:
            raise ValueError("Installed regressors require independent fixed models")
        data = cohort.to_dict()
        trusted = {PYTHON_CONTROLLER: manifest_for_host(), R_CONTROLLER: r_regression_manifest()}
        adapters = {}

        def installation(node: Document) -> Document:
            index: int = bound["installation_indices"][node["node_id"]]
            return self.installations[index]

        for index, (controller, module) in enumerate(self.modules.items()):
            node, = groups[controller]
            spec = installation(node)
            model = InstalledModel(spec["executable"], _component(spec, "python", "site-packages"), module)
            trusted[controller] = dag_ml.derive_controller_manifest(model.declaration()["controller"]).to_dict()
            folder = workdir / f"model-{index}"
            folder.mkdir(mode=0o700)
            launch = model.prepare(folder / "worker.json", node_id=node["node_id"], dataset=data, envelopes=envelopes,
                                   training_request=request, package=package)
            adapters[controller] = _launcher(folder, launch)
        if trusted != plan["controller_manifests"]:
            raise ValueError("Installed manifests differ from the DAG plan")
        py, = groups[PYTHON_CONTROLLER]
        py_id = py["node_id"]
        operator, = (node for node in graph["nodes"] if node["id"] == py_id)
        binding, = py["data_bindings"]
        spec = installation(py)
        python = workdir / "python"
        python.mkdir(mode=0o700)
        config = _write(python / "worker.json", {
            "training": request is not None, "dataset": data, "manifest": trusted[PYTHON_CONTROLLER],
            "graph": {"nodes": [operator], "edges": []}, "source_ids": binding["source_ids"],
            "params": {} if request is not None else {py_id: py["params"]}, "envelopes": {py_id + ".x": envelopes[py_id + ".x"]},
        })
        prefix = controlled_python(spec["executable"], _component(spec, "python", "site-packages"))
        adapters[PYTHON_CONTROLLER] = _launcher(python, [*prefix, "nirs4all.pipeline.dagml.methods_process", config])
        r = workdir / "r"
        r.mkdir(mode=0o700)
        payload = _r_payload(cohort, groups[R_CONTROLLER], graph, source_ids, plan["controller_manifests"][R_CONTROLLER])
        adapters[R_CONTROLLER] = _launcher(r, _r_command(installation(groups[R_CONTROLLER][0]), r, self.core_cli, payload))
        if package is not None:
            files["trusted-controllers"] = [trusted[key] for key in sorted(trusted)]
        env = controlled_environment(workdir, 1)
        env["DAGML_ADAPTER_ALLOWLIST"] = os.pathsep.join(map(str, adapters.values()))
        for controller, path in adapters.items():
            args.extend(["--controller-adapter", f"{controller}={path}"])
        for key, value in files.items():
            args.extend([f"--{key}", _write(workdir / f"{key}.json", value)])
        output = workdir / "result.json"
        subprocess.run([self.dagml_cli, *args, "--request", workdir / "request.json", "--output", output], cwd=workdir, env=env, check=True)
        return dict(json.loads(output.read_bytes()))
