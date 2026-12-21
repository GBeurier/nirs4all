"""Explicit Linux CPU host for signed, portable DAG regression runs.

All installations, controller modules and executables come from the local
caller. Archive inspection never constructs this host or starts a process.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import signal
import subprocess
import time
from contextlib import AbstractContextManager, nullcontext, suppress
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import dag_ml
import numpy as np
from nirs4all_core import bind_training_runtimes, native_workspace
from nirs4all_core.methods.multimodal import manifest_for_host
from nirs4all_io import MultimodalDataset, TensorSource

from nirs4all.data.multimodal import MultimodalSpectroDataset
from nirs4all.operators.models.multimodal import MultimodalRegressor

from ._model_process import InstalledModel
from .cancellation import check_cancellation
from .methods_multimodal import (
    PYTHON_CONTROLLER,
    _finite_nonnegative,
    _methods_prediction_envelopes,
    _prepare_methods_regression,
    _regression_envelope,
    _validate_regression_targets,
)
from .methods_process import _check_data
from .raw_replay_lowerer import _source_outcome_fingerprint
from .worker_environment import controlled_environment, controlled_python

if TYPE_CHECKING:
    from nirs4all_core.shared_signal import PublishedSignal

Document = dict[str, Any]
R_CONTROLLER = "controller:methods.r.regression"


def _r_controller_id(name: str) -> str:
    if not isinstance(name, str) or re.fullmatch(r"[a-z][a-z0-9_]*", name) is None:
        raise ValueError("An R model name must start with a lowercase ASCII letter and contain only lowercase letters, digits and underscores")
    return f"{R_CONTROLLER}:{name}"


def r_regression_manifest(*, name: str | None = None) -> Document:
    """Derive the trusted declaration for a single-source Methods R role."""
    block = manifest_for_host()
    requirements = block["data_requirements"]
    requirements["ports"][0]["multi_source"] = False
    manifest: Document = dag_ml.derive_controller_manifest({
        "controller_id": R_CONTROLLER if name is None else _r_controller_id(name), "controller_version": "1.0.0", "operator_kind": "model",
        "rng_policy": "externally_deterministic", "added_capabilities": ["consumes_oof_predictions"],
        "input_ports": block["input_ports"], "data_requirements": requirements,
    }).to_dict()
    return manifest


def _nested_oof(graph: Document, campaign: Document, relations: Document, alpha: float) -> None:
    """Connect only aligned OOF ports and delegate both split levels to DAG-ML."""
    python, r = graph["nodes"]
    meta = deepcopy(r)
    meta.update(id="model:meta", params={"alpha": _finite_nonnegative(alpha, "meta_alpha")})
    meta["metadata"].update(stacking_oof_execution="nested_oof_v1", stacking_fold_test_capture=True)
    meta["ports"]["inputs"] = []
    for parent, port in ((python, "a"), (r, "b")):
        prediction, = (item for item in parent["ports"]["outputs"] if item["name"] == "oof")
        meta["ports"]["inputs"].append({**prediction, "name": port})
        graph["edges"].append({
            "source": {"node_id": parent["id"], "port_name": "oof"}, "target": {"node_id": meta["id"], "port_name": port},
            "contract": {"kind": "prediction", "representation": None, "requires_oof": True, "requires_fold_alignment": True},
        })
    graph["nodes"].append(meta)
    graph["interface"]["outputs"].append({**graph["interface"]["outputs"][0], "name": "meta"})
    campaign["inner_cv"] = {"kind": "group_kfold", "n_splits": 2}
    campaign["split_invocation"]["fold_set"]["sample_groups"] = {r["sample_id"]: r["group_id"] for r in relations["records"]}


def prepare_mixed_regression(
    model: MultimodalRegressor, cohort: MultimodalDataset, *, r_alpha: float, meta_alpha: float | None = None,
    packaged: Document | None = None, packaged_params: Document | None = None, random_state: int = 17,
    additional_r_alphas: dict[str, float] | None = None,
) -> Document:
    """Sign a fixed three-fold grouped Methods regression without fitting or starting workers.

    The R Ridge uses the NIR source. Set meta_alpha for nested grouped
    stacking, or supply an independent installed NIR model's controller.json
    and explicit parameters. For independent R Ridge models, map logical
    names to penalties in additional_r_alphas. Each model gets its own
    controller. Module paths and runtime approvals stay local.
    """
    from sklearn.model_selection import GroupKFold

    from .raw_training_lowerer import _data_contracts_from_campaign, _output_request_for_node
    from .training_contracts import DagMLTrainingRequestSpec, assemble_training_request

    if (packaged is None) != (packaged_params is None):
        raise ValueError("Provide both a packaged declaration and its parameters")
    if packaged is not None and (meta_alpha is not None or packaged.get("source") != "nir"):
        raise ValueError("A packaged regressor requires an independent NIR node")
    if additional_r_alphas is not None and (
        not isinstance(additional_r_alphas, dict) or not all(isinstance(name, str) for name in additional_r_alphas)
    ):
        raise ValueError("Expected a mapping from R model names to penalties")
    if additional_r_alphas and meta_alpha is not None:
        raise ValueError("Named R models require independent outputs")
    prepared = _prepare_methods_regression(
        [GroupKFold(3), {"model": model}], MultimodalSpectroDataset(cohort), random_state=random_state, refit=True,
    )
    graph, campaign, envelope = prepared["graph"], prepared["campaign"], prepared["envelope"]
    graph["id"], campaign["id"] = "methods-mixed", "campaign:mixed"
    campaign["metadata"]["external_test_cohort_fingerprint"] = envelope.get("predict_cohort", {}).get("cohort_fingerprint")
    python, = graph["nodes"]
    binding, = campaign["data_bindings"][python["id"]]
    # The binding names the complete cohort, independently of encoder order.
    nir = binding["source_ids"][list(cohort.sources).index("nir")]
    outputs = [_output_request_for_node(graph)]
    manifests = [prepared["manifest"]]

    def add_nir_node(name: str, manifest: Document, operator: Document, params: Document) -> None:
        node_id = f"model:{name}"
        manifests.append(manifest)
        graph["nodes"].append({
            **deepcopy(python), "id": node_id, "metadata": {"controller_id": manifest["controller_id"]},
            "operator": operator, "params": params,
        })
        graph["interface"]["outputs"].append({**graph["interface"]["outputs"][0], "name": f"prediction_{name}"})
        campaign["data_bindings"][node_id] = [{
            **deepcopy(binding), "node_id": node_id, "source_ids": [nir],
            "metadata": {"source_index": {nir: binding["metadata"]["source_index"][nir]}},
        }]
        outputs.append({**outputs[0], "node_id": node_id, "output_id": f"output:{name}"})

    def add_r_ridge(name: str | None, penalty: float) -> None:
        params = {"alpha": _finite_nonnegative(penalty, name or "r_alpha")}
        add_nir_node("r" if name is None else f"r:{name}", r_regression_manifest(name=name), {"type": "n4m:models.regularized.ridge"}, params)

    add_r_ridge(None, r_alpha)
    for name, penalty in sorted((additional_r_alphas or {}).items()):
        add_r_ridge(name, penalty)
    if packaged is not None and packaged_params is not None:
        manifest = dag_ml.derive_controller_manifest(packaged["controller"]).to_dict()
        add_nir_node("packaged", manifest, packaged["operator"], packaged_params)
    if meta_alpha is not None:
        _nested_oof(graph, campaign, envelope["coordinator_relations"], meta_alpha)
        outputs.append({**outputs[0], "node_id": "model:meta", "output_id": "output:meta"})
    campaign["data_bindings"] = dict(sorted(campaign["data_bindings"].items()))
    _, identities = _data_contracts_from_campaign(campaign, envelope)
    request = assemble_training_request(DagMLTrainingRequestSpec(
        request_id="training:mixed", plan_id="plan:mixed", graph=graph, campaign=campaign,
        controller_manifests=manifests, data_identities=identities,
        output_requests=sorted(outputs, key=lambda output: output["output_id"]),
        selection_output_id="output:meta" if meta_alpha is not None else "output:prediction",
        seed=campaign["root_seed"], cv_artifacts="discard", fitted_artifacts="portable_required",
        selection_required_metric_level="sample", selection_evaluation_scope="oof",
    ))
    signed: Document = dag_ml.sign_training_request(request).to_dict()
    dag_ml.project_training_request(signed)
    return signed


def _training_inputs(request: Document, cohort: MultimodalDataset, plan: Document) -> tuple[Document, Document, Document]:
    """Recover SDK inputs for an approved signed request without resplitting the cohort."""
    from .folds import _group_ids_for_pool
    from .identity import mint_identity
    from .raw_training_lowerer import _data_contracts_from_campaign, _training_influence_manifest

    campaign, options = request["campaign"], request["options"]
    _validate_regression_targets(cohort, refit=options["refit"])
    if cohort.groups is None or any(o["target_names"] != ["y"] for o in options["outputs"]):
        raise ValueError("Expected grouped mixed regression with target y")
    spectro = MultimodalSpectroDataset(cohort)
    identity = mint_identity(spectro)
    pool = spectro.index_column("sample", {"partition": "train"})
    groups = _group_ids_for_pool(pool, cohort.groups[pool])
    envelope = _regression_envelope(spectro, identity, pool, groups)
    envelopes, identities = _data_contracts_from_campaign(campaign, envelope)
    fields = ("schema_fingerprint", "plan_fingerprint", "relation_fingerprint")
    if identities != request["data_identities"] or any(
        item[field] != envelope[field] for item in identities for field in fields
    ):
        raise ValueError("Training cohort differs from the signed inputs")
    external = envelope.get("predict_cohort")
    digest = external["cohort_fingerprint"] if external is not None else None
    if campaign.get("metadata", {}).get("external_test_cohort_fingerprint", ...) != digest:
        raise ValueError("Missing or different signed external test scope")
    folds = [
        ([identity.to_int(s) for s in f["train_sample_ids"]], [identity.to_int(s) for s in f["validation_sample_ids"]])
        for f in plan["fold_set"]["folds"]
    ]
    influence = _training_influence_manifest(
        request["graph"], campaign, folds, identity,
        group_by_sample=groups, selection_metric=options["selection"]["metric"]["name"],
    )
    return envelopes, envelope["coordinator_relations"], influence


def _write(path: Path, value: Any) -> str:
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")
    return str(path)


def _component(spec: Document, runtime: str, name: str) -> Path:
    component, = spec["components"]
    if spec["runtime"] != runtime or component["id"] != name:
        raise ValueError(f"Expected a managed {runtime} installation with {name}")
    return Path(component["path"])


def _publish_nir(cohort: MultimodalDataset) -> AbstractContextManager[PublishedSignal]:
    """Bind the physical NIR rows before creating a replay work directory."""
    from nirs4all_core.shared_signal import publish_signal

    from .envelope import source_ids

    nir = cohort.sources.get("nir")
    if (not isinstance(nir, TensorSource) or nir.axes != ("sample", "wavelength")
            or nir.axis_units != {"wavelength": "nm"} or not nir.axis_coordinates or "wavelength" not in nir.axis_coordinates):
        raise ValueError("Sealed NIR replay requires a dense signal with wavelengths in nm")
    if tuple(nir.sample_ids) != tuple(cohort.sample_ids) or not np.all(nir.presence_mask):
        raise ValueError("Sealed NIR replay requires every source row in cohort order")
    source_id = source_ids(MultimodalSpectroDataset(cohort))[list(cohort.sources).index("nir")]
    return publish_signal(nir.values, source_id=source_id, sample_ids=nir.sample_ids,
                          wavelengths=tuple(nir.axis_coordinates["wavelength"]))


def _r_payload(
    cohort: MultimodalDataset, nodes: list[Document], graph: Document, source_ids: list[str], manifest: Document, trusted: Document,
    lease: PublishedSignal | None = None,
) -> Document:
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
            or source.values.dtype.kind not in "fiu" or (lease is None and not np.isfinite(source.values).all())):
        raise ValueError("Expected one complete bound nir source with wavelengths in nm")
    payload = {
        "signed": manifest, "trusted": trusted, "source_id": source_id,
        "operators": {n["id"]: n["operator"] for n in graph["nodes"] if n["id"] in ids},
        "sample_ids": source.sample_ids,
        **({"x": source.values.tolist()} if lease is None else {"x_lease": lease.descriptor}),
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


def _run_dag(command: list[str | Path], workdir: Path, env: dict[str, str], *, pass_fds: tuple[int, ...] = ()) -> None:
    """Run the CLI and its controller workers in a private POSIX session."""
    check_cancellation()
    process = subprocess.Popen(command, cwd=workdir, env=env, start_new_session=True, pass_fds=pass_fds)
    try:
        while True:
            try:
                status = process.wait(timeout=0.1)
                break
            except subprocess.TimeoutExpired:
                check_cancellation()
    except BaseException:
        try:
            # Keep the leader unreaped until escalation so its group ID cannot be reused.
            with suppress(ProcessLookupError):
                if process.returncode is None and os.getpgid(process.pid) == process.pid:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        time.sleep(0.1)
                    finally:
                        os.killpg(process.pid, signal.SIGKILL)
        finally:
            process.wait()
        raise
    if status:
        raise subprocess.CalledProcessError(status, command)
    check_cancellation()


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
        if self.modules.keys() & {PYTHON_CONTROLLER, R_CONTROLLER} or any(key.startswith(R_CONTROLLER + ":") for key in self.modules):
            raise ValueError("Cannot replace built-in controllers")
        check_cancellation()
        workdir.mkdir(mode=0o700)

    def train(
        self, workspace: Path, *, expected_revision: int, workdir: Path, name: str, request: Document,
        cohort: MultimodalDataset, envelopes: Document | None = None, relations: Document | None = None, influence: Document | None = None,
        resolutions: dict[str, Document] | None = None,
    ) -> Document:
        """Train explicitly and publish the verified pair to an existing project.

        With prepare_mixed_regression, supply the signed request and matching
        cohort only. Older requests require all three original input records.
        Return the Core import response. Optional resolution records keyed by
        inventory digest contain sha256 and spec for later offline restoration.
        """
        options = request["options"]
        if (not options["refit"] or options["artifacts"]["fitted_artifacts"] != "portable_required"
                or any(o["target_names"] != ["y"] or o["prediction_kind"] != "regression_point" for o in options["outputs"])
                or options["resources"] != {"cpu_threads": 1, "gpu_devices": []} or options["scheduler"]["kind"] != "sequential"):
            raise ValueError("Expected sequential portable training with one CPU thread and refit")
        plan = dag_ml.project_training_request(request).to_dict()["plan"]
        if envelopes is None and relations is None and influence is None:
            envelopes, relations, influence = _training_inputs(request, cohort, plan)
        elif envelopes is None or relations is None or influence is None:
            raise ValueError("Provide all three original training inputs or omit them together")
        elif "external_test_cohort_fingerprint" in request["campaign"].get("metadata", {}):
            raise ValueError("Use the cohort alone with a signed mixed regression request")
        self._start(workdir)
        path = _write(workdir / "request.json", request)
        bound = bind_training_runtimes(path, {
            "schema": "nirs4all.runtime-bind-training.v1", "requirements": self.requirements, "installations": self.installations,
        }, cli=self.core_cli)
        if bound["training_request_fingerprint"] != request["request_fingerprint"] or set(bound["predictor_node_ids"]) != set(bound["controllers"]):
            raise ValueError("Expected a signed request retaining all controllers for replay")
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
        outcome = _write(workdir / "outcome.json", result["outcome"])
        package = _write(workdir / "package.json", result["portable_package"])
        check_cancellation()
        return native_workspace(
            workspace, "import_training", cli=self.core_cli, expected_revision=expected_revision, training_request=path,
            outcome=outcome, package=package,
            requirements=bound["requirements"], inventories=inventories, binding=bound,
        )

    def predict(
        self, workspace: Path, *, expected_revision: int, workdir: Path, run_id: str, package_sha256: str,
        cohort: MultimodalDataset, envelopes: Document | None = None,
        transport: Literal["inline", "sealed_memfd_v1"] = "inline",
    ) -> Document:
        """Load a pinned package into fresh, target-free workers without training.

        On little-endian Linux, ``sealed_memfd_v1`` publishes one immutable
        copy of the complete f64 NIR matrix for all approved Python and R
        controllers and their discovery probes. Other modalities, predictions
        and fitted state retain their usual transport. The work directory
        records the copy cost separately from the durable model.
        """
        if transport not in ("inline", "sealed_memfd_v1"):
            raise ValueError(f"Unknown mixed prediction transport: {transport}")
        if transport == "sealed_memfd_v1" and (self.modules or cohort.y is not None or cohort.target_names):
            raise ValueError("Sealed NIR replay requires a target-free cohort and only the built-in Python and R controllers")
        check_cancellation()
        with _publish_nir(cohort) if transport == "sealed_memfd_v1" else nullcontext() as lease:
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
            if envelopes is None:
                envelopes = _methods_prediction_envelopes(MultimodalSpectroDataset(cohort), package)
            replay = dag_ml.sign_training_replay_request({
                "schema_version": 1, "request_id": "replay:mixed", "phase": "PREDICT", "request_fingerprint": "0" * 64,
                "source_outcome_fingerprint": _source_outcome_fingerprint(package), "data_envelope_keys": sorted(envelopes),
                "output_binding_ids": [b["binding_id"] for b in package["output_bindings"]],
            }).to_dict()
            _write(workdir / "request.json", replay)
            result = self._execute(workdir, cohort, bound, package["effective_plan"], envelopes,
                                   {"envelopes": envelopes, "package": package}, ["run-process-loaded-predictor-replay"],
                                   package=package, lease=lease)
        if lease is not None:
            manifest = json.loads(lease.descriptor)["tensor"]
            _write(workdir / "transport.json", {
                "profile": transport, "source": "nir", "tensor_fingerprint": manifest["tensor_fingerprint"],
                "payload_bytes": manifest["data_bytes"], "publication_copy_bytes": manifest["data_bytes"], "released": True,
            })
        return result

    def _execute(
        self, workdir: Path, cohort: MultimodalDataset, bound: Document, plan: Document, envelopes: Document, files: Document,
        args: list[str], *, request: Document | None = None, package: Document | None = None,
        lease: PublishedSignal | None = None,
    ) -> Document:
        groups: dict[str, list[Document]] = {}
        for node_id, controller in bound["controllers"].items():
            node = plan["node_plans"][node_id]
            if any(node[key] != value for key, value in controller.items()):
                raise ValueError("Bound controller differs from the DAG plan")
            groups.setdefault(controller["controller_id"], []).append(node)
        # Each controller has one approved installation. Derive named roles
        # only from local requirements, never from an archived module path.
        r_roles: dict[str, str | None] = {R_CONTROLLER: None}
        for requirement in self.requirements:
            node_id = requirement["node"]
            if requirement["runtime"] == "r" and node_id.startswith("model:r:"):
                name = node_id.removeprefix("model:r:")
                controller_id = _r_controller_id(name)
                if [node["node_id"] for node in groups.get(controller_id, [])] != [node_id]:
                    raise ValueError("Named R controller does not match the approved node")
                r_roles[controller_id] = name
        if set(groups) != {PYTHON_CONTROLLER, *r_roles, *self.modules} or len(plan["variants"]) != 1:
            raise ValueError("Expected one fixed variant and exactly the approved mixed controllers")
        keys = {f'{n["node_id"]}.{b["input_name"]}' for nodes in groups.values() for n in nodes for b in n["data_bindings"]}
        first = next(iter(envelopes.values()))
        if (set(envelopes) != keys or any(value != first for value in envelopes.values())
                or (request is not None and files["relations"] != first["coordinator_relations"])):
            raise ValueError("Expected one common bound population for all mixed inputs")
        source_ids = _check_data(cohort, {"x": first}, request is not None)
        graph = plan["graph_plan"]["graph"]
        if (self.modules or len(r_roles) > 1) and graph["edges"]:
            raise ValueError("Installed regressors require independent fixed models")
        data = cohort.to_dict() if lease is None else cohort.to_dict(borrowed_sources=("nir",))
        trusted = {PYTHON_CONTROLLER: manifest_for_host()}
        trusted.update({key: r_regression_manifest(name=name) for key, name in r_roles.items()})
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
        if lease is not None and "nir" not in operator["operator"]["recipe"]["source_order"]:
            raise ValueError("Sealed NIR replay requires a common bound source on every controller")
        binding, = py["data_bindings"]
        spec = installation(py)
        python = workdir / "python"
        python.mkdir(mode=0o700)
        config = _write(python / "worker.json", {
            "training": request is not None, "dataset": data, "manifest": trusted[PYTHON_CONTROLLER],
            "graph": {"nodes": [operator], "edges": []}, "source_ids": binding["source_ids"],
            "params": {} if request is not None else {py_id: py.get("params", {})}, "envelopes": {py_id + ".x": envelopes[py_id + ".x"]},
            **({"nir_lease": lease.descriptor} if lease is not None else {}),
        })
        prefix = controlled_python(spec["executable"], _component(spec, "python", "site-packages"))
        adapters[PYTHON_CONTROLLER] = _launcher(python, [*prefix, "nirs4all.pipeline.dagml.methods_process", config])
        for controller, name in r_roles.items():
            r = workdir / ("r" if name is None else f"r-{name}")
            r.mkdir(mode=0o700)
            nodes = groups[controller]
            payload = _r_payload(cohort, nodes, graph, source_ids, plan["controller_manifests"][controller], trusted[controller], lease)
            adapters[controller] = _launcher(r, _r_command(installation(nodes[0]), r, self.core_cli, payload))
        if package is not None:
            files["trusted-controllers"] = [trusted[key] for key in sorted(trusted)]
        env = controlled_environment(workdir, 1)
        env["DAGML_ADAPTER_ALLOWLIST"] = os.pathsep.join(map(str, adapters.values()))
        for controller, path in adapters.items():
            args.extend(["--controller-adapter", f"{controller}={path}"])
        for key, value in files.items():
            args.extend([f"--{key}", _write(workdir / f"{key}.json", value)])
        output = workdir / "result.json"
        _run_dag([self.dagml_cli, *args, "--request", workdir / "request.json", "--output", output], workdir, env,
                 pass_fds=(lease.fd,) if lease is not None else ())
        return dict(json.loads(output.read_bytes()))
