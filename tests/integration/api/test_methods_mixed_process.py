"""One real U07 DAG with separate Python multimodal and R NIR ridge workers.

Enable with NIRS4ALL_REQUIRE_MIXED_PROCESS=1 on POSIX. Provide N4A_DAGML_CLI,
RSCRIPT, R_LIBS_USER (installed nirs4all with external test support),
NIRS4ALL_CORE_CLI, N4M_LIBRARY_PATH and N4M_LIB_PATH. Use matching CPU bindings.
The managed tests accept NIRS4ALL_MIXED_RUNTIMES, a local JSON file with
Core preparation responses under python, r and optionally r_reference.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import sysconfig
import time
from copy import deepcopy
from functools import partial
from pathlib import Path
from textwrap import dedent
from typing import Any

import dag_ml
import numpy as np
import pytest
from nirs4all_core.methods.multimodal import manifest_for_host
from nirs4all_io import MultimodalDataset, TensorSource

import nirs4all
from nirs4all.data.multimodal import MultimodalSpectroDataset
from nirs4all.pipeline.dagml._model_process import InstalledModel
from nirs4all.pipeline.dagml.cancellation import SHOULD_STOP, DagRunCancelled
from nirs4all.pipeline.dagml.identity import mint_identity
from nirs4all.pipeline.dagml.raw_replay_lowerer import _source_outcome_fingerprint
from nirs4all.pipeline.dagml.raw_training_lowerer import _data_contracts_from_campaign, _training_influence_manifest
from nirs4all.pipeline.dagml.worker_environment import controlled_environment, controlled_python
from tests.integration.parity._dagml_cli import dagml_cli_path

requires_workers = pytest.mark.skipif(os.environ.get("NIRS4ALL_REQUIRE_MIXED_PROCESS") != "1", reason="requires installed Python and R Methods workers")
META = "model:meta"
R_NODE = "model:r"
PACKAGED = "model:packaged"
R_CONTROLLER = "controller:methods.r.regression"
Document = dict[str, Any]


def _r_manifest() -> Document:
    """The R controller accepts one named numeric source per DAG view."""
    block = manifest_for_host()
    requirements = block["data_requirements"]
    requirements["ports"][0]["multi_source"] = False
    manifest: Document = dag_ml.derive_controller_manifest({
        "controller_id": R_CONTROLLER, "controller_version": "1.0.0", "operator_kind": "model",
        "rng_policy": "externally_deterministic", "added_capabilities": ["consumes_oof_predictions"],
        "input_ports": block["input_ports"], "data_requirements": requirements,
    }).to_dict()
    return manifest


def _add_stack(request: Document, relations: Document) -> None:
    """Fix all hyperparameters independently of the U07 search and select the meta output."""
    graph, campaign = request["graph"], request["campaign"]
    py_node, r_node = graph["nodes"]
    py_node["params"] = {"model__alpha": 0.73, "source_weights__image": 0.8, "transformers__image__n_components": 2}
    meta = deepcopy(r_node)
    meta.update(id=META, params={"alpha": 0.7})
    meta["metadata"].update(stacking_oof_execution="nested_oof_v1", stacking_fold_test_capture=True)
    meta["ports"]["inputs"] = []
    for parent, port in ((py_node, "a"), (r_node, "b")):
        meta["ports"]["inputs"].append({**parent["ports"]["outputs"][0], "name": port})
        graph["edges"].append({
            "source": {"node_id": parent["id"], "port_name": "oof"}, "target": {"node_id": META, "port_name": port},
            "contract": {"kind": "prediction", "representation": None, "requires_oof": True, "requires_fold_alignment": True},
        })
    graph["nodes"].append(meta)
    graph["interface"]["outputs"].append({**graph["interface"]["outputs"][0], "name": "meta"})
    campaign["inner_cv"] = {"kind": "group_kfold", "n_splits": 2}
    campaign["split_invocation"]["fold_set"]["sample_groups"] = {r["sample_id"]: r["group_id"] for r in relations["records"]}
    outputs = request["options"]["outputs"]
    outputs.insert(0, {**outputs[0], "node_id": META, "output_id": "output:meta"})
    request["options"]["selection_output_id"] = "output:meta"


def _compose(capture: Document, cohort: MultimodalDataset, *, stack: bool = False, extra: InstalledModel | None = None) -> tuple[Document, Document]:
    """Bind the U07 sources and R model to the same outer FoldSet."""
    request = deepcopy(capture["training_request"])
    inputs = capture["training_inputs"]
    assert request["controller_manifests"] == [manifest_for_host()]
    request.update(request_id="training:mixed", plan_id="plan:mixed")
    graph = request["graph"]
    graph["id"] = "methods-mixed"
    graph.pop("search_space_fingerprint")
    py_node, = graph["nodes"]
    py_node["params"] = capture["node_params"][py_node["id"]]
    graph["nodes"].append({
        **deepcopy(py_node), "id": R_NODE, "metadata": {"controller_id": R_CONTROLLER},
        "operator": {"type": "n4m:models.regularized.ridge"}, "params": {"alpha": 0.2},
    })
    graph["interface"]["outputs"].append({**graph["interface"]["outputs"][0], "name": "prediction_r"})
    request["controller_manifests"].append(_r_manifest())
    campaign = request["campaign"]
    campaign["id"] = "campaign:mixed"
    campaign["generation"].update(strategy="none", dimensions=[])
    binding, = campaign["data_bindings"][py_node["id"]]
    assert binding["view_policy"]["include_refit_test_view"]
    nir = binding["source_ids"][py_node["operator"]["recipe"]["source_order"].index("nir")]
    campaign["data_bindings"][R_NODE] = [{
        **deepcopy(binding), "node_id": R_NODE, "source_ids": [nir],
        "metadata": {"source_index": {nir: binding["metadata"]["source_index"][nir]}},
    }]
    outputs = request["options"]["outputs"]
    outputs.append({**outputs[0], "node_id": R_NODE, "output_id": "output:r"})
    if extra:
        assert not stack
        declaration = extra.declaration()
        manifest = dag_ml.derive_controller_manifest(declaration["controller"]).to_dict()
        request["controller_manifests"].append(manifest)
        request["controller_manifests"].sort(key=lambda m: m["controller_id"])
        graph["nodes"].append({
            **deepcopy(py_node), "id": PACKAGED, "metadata": {"controller_id": manifest["controller_id"]},
            "operator": declaration["operator"], "params": {"alpha": 2.0},
        })
        graph["interface"]["outputs"].append({**graph["interface"]["outputs"][0], "name": "prediction_packaged"})
        campaign["data_bindings"][PACKAGED] = [{**deepcopy(campaign["data_bindings"][R_NODE][0]), "node_id": PACKAGED}]
        campaign["data_bindings"] = dict(sorted(campaign["data_bindings"].items()))
        outputs.append({**outputs[0], "node_id": PACKAGED, "output_id": "output:packaged"})
        outputs.sort(key=lambda output: output["output_id"])
    if stack:
        _add_stack(request, inputs["relations"])
    envelope, = inputs["data_envelopes"].values()
    envelopes, request["data_identities"] = _data_contracts_from_campaign(campaign, envelope)
    signed = dag_ml.sign_training_request(request).to_dict()
    plan = dag_ml.project_training_request(signed).to_dict()["plan"]
    assert len(plan["variants"]) == 1 and plan["fold_set"]["folds"] == capture["training_outcome"]["effective_plan"]["fold_set"]["folds"]
    identity = mint_identity(MultimodalSpectroDataset(cohort))
    groups = {identity.to_int(row["sample_id"]): row["group_id"] for row in inputs["relations"]["records"]}
    folds = [
        ([identity.to_int(s) for s in fold["train_sample_ids"]], [identity.to_int(s) for s in fold["validation_sample_ids"]])
        for fold in plan["fold_set"]["folds"]
    ]
    influence = _training_influence_manifest(graph, campaign, folds, identity, group_by_sample=groups, selection_metric="rmse")
    return signed, {"request": signed, "data-envelopes": envelopes, "relations": inputs["relations"], "influence": influence}


def _write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")


def _adapter(directory: Path, command: list[str]) -> Path:
    # Each controller gets its own HOME and TMPDIR under the native CLI.
    path = directory / "launch"
    path.write_text('#!/bin/sh\nset -eu\nexport OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""\n'
                    f'exec {shlex.join(command)} "$@"\n', encoding="utf-8")
    path.chmod(0o700)
    return path


def _run(work: Path, site: Path, request: Document, cohort: MultimodalDataset, files: Document, *, extra: InstalledModel | None = None) -> Document:
    training = "package" not in files
    work.mkdir(mode=0o700)
    python, r = work / "python", work / "r"
    for directory in (python, r):
        directory.mkdir(mode=0o700)
    py_node, *others = request["graph"]["nodes"]
    r_nodes = [n for n in others if n["metadata"]["controller_id"] == R_CONTROLLER]
    py_id = py_node["id"]
    manifests = {m["controller_id"]: m for m in request["controller_manifests"]}
    py_manifest = manifests.pop(py_node["metadata"]["controller_id"])
    r_manifest = manifests.pop(R_CONTROLLER)
    bindings = request["campaign"]["data_bindings"]
    envelopes = files["data-envelopes" if training else "envelopes"]
    assert set(envelopes) == {py_id + ".x", R_NODE + ".x"} | ({PACKAGED + ".x"} if extra else set())
    assert len(manifests) == int(extra is not None)
    config = python / "worker.json"
    _write(config, {
        "dataset": cohort.to_dict(), "training": training, "manifest": py_manifest,
        "graph": {"nodes": [py_node], "edges": []}, "source_ids": bindings[py_id][0]["source_ids"],
        "params": {} if training else {py_id: files["package"]["effective_plan"]["node_plans"][py_id]["params"]},
        "envelopes": {py_id + ".x": envelopes[py_id + ".x"]},
    })
    py_adapter = _adapter(python, [*controlled_python(sys.executable, site), "nirs4all.pipeline.dagml.methods_process", str(config)])

    nir = cohort.sources["nir"]
    assert isinstance(nir, TensorSource) and nir.axis_coordinates is not None
    source_id, = bindings[R_NODE][0]["source_ids"]
    payload = {
        "signed": r_manifest, "trusted": _r_manifest(), "operators": {node["id"]: node["operator"] for node in r_nodes},
        "source_id": source_id, "sample_ids": nir.sample_ids, "x": nir.values.tolist(),
        "wavelengths": list(nir.axis_coordinates["wavelength"]), "target_names": next(o["target_names"] for o in request["options"]["outputs"] if o["node_id"] == R_NODE),
    }
    if training:
        assert cohort.y is not None
        payload["targets"] = {"sample_ids": cohort.sample_ids, "values": cohort.y.tolist()}
    else:
        assert cohort.y is None
    prepared = subprocess.run(
        [os.environ["RSCRIPT"], "--vanilla", str(Path(__file__).with_name("_prepare_mixed_role.R")), str(r), "training" if training else "replay"],
        input=json.dumps(payload, allow_nan=False), text=True, stdout=subprocess.PIPE, check=True,
    )
    runtime = [f"{name}={os.environ[name]}" for name in ("NIRS4ALL_CORE_CLI", "N4M_LIBRARY_PATH", "N4M_LIB_PATH")]
    r_adapter = _adapter(r, ["env", *runtime, prepared.stdout.strip()])
    env = controlled_environment(work, 1)
    adapters = {py_manifest["controller_id"]: py_adapter}
    if extra:
        directory = work / "packaged"
        directory.mkdir(mode=0o700)
        launch = extra.prepare(directory / "worker.json", node_id=PACKAGED, dataset=cohort.to_dict(), envelopes=envelopes,
                               training_request=request if training else None, package=files.get("package"))
        controller_id, = manifests
        adapters[controller_id] = _adapter(directory, launch)
    adapters[R_CONTROLLER] = r_adapter
    env["DAGML_ADAPTER_ALLOWLIST"] = os.pathsep.join(map(str, adapters.values()))
    routes = [arg for key, path in adapters.items() for arg in ("--controller-adapter", f"{key}={path}")]
    output = work / "result.json"
    args = [str(dagml_cli_path()), "execute-training" if training else "run-process-loaded-predictor-replay", "--output", str(output)]
    for name, value in files.items():
        path = work / f"{name}.json"
        _write(path, value)
        args.extend([f"--{name}", str(path)])
    py_trace = python / "lifecycle.json"
    r_trace = r / "role/lifecycle.jsonl"
    if training:
        args.extend(["--outcome-id", "outcome:mixed", "--run-id", "run:mixed", "--bundle-id", "bundle:mixed", "--package-id", "predictor:mixed"])
    else:
        for bad, reason in ((routes[:-2], "exactly cover"), (routes + routes[:2], "duplicate controller"), (routes[:-1] + [f"{R_CONTROLLER}={work}/absent"], "ALLOWLIST")):
            refused = subprocess.run([*args, *bad], env=env, cwd=work, capture_output=True, text=True, check=False)
            assert refused.returncode and reason in refused.stderr, refused.stderr
            assert not any(path.exists() for path in (output, py_trace, r_trace))
    subprocess.run([*args, *routes], env=env, cwd=work, check=True)
    py_events = json.loads(py_trace.read_text())
    r_events = [json.loads(line) for line in r_trace.read_text().splitlines()]
    if training:
        fold_set = request["campaign"]["split_invocation"]["fold_set"]
        scopes = [set(fold["train_sample_ids"]) for fold in fold_set["folds"]] + [set(fold_set["sample_ids"])]
        base = [set(e["sample_ids"]) for e in py_events if e["operation"] == "fit"]
        assert [set(e["sample_ids"]) for e in r_events if e["operation"] == "fit" and e["node_id"] == R_NODE] == base
        if len(r_nodes) == 1:
            assert base == scopes
        else:
            assert [set(e["sample_ids"]) for e in r_events if e["operation"] == "fit" and e["node_id"] == META] == scopes
    else:
        for stream in (py_events, *([e for e in r_events if e["node_id"] == n["id"]] for n in r_nodes)):
            assert [e["operation"] for e in stream] == ["hydrate", "PREDICT", "dispose", "release"]
    result: Document = json.loads(output.read_text())
    return result


def _worker_site(tmp_path: Path) -> Path:
    # Use the same SDK as pytest even when the checkout shadows a different installed version.
    site = tmp_path / "worker site"
    site.mkdir()
    for dependency in Path(sysconfig.get_path("purelib")).iterdir():
        if dependency.name != "nirs4all" and not dependency.name.endswith(".pth"):
            (site / dependency.name).symlink_to(dependency)
    (site / "nirs4all").symlink_to(Path(nirs4all.__file__).parent)
    return site


@requires_workers
def test_mixed_python_r_u07_training_and_cold_replay(tmp_path: Path) -> None:
    """Exercise native routing, both RAW payloads and keyed predictions in fresh workers."""
    from n4m.roles import Ridge

    from tests.integration.api.test_methods_multimodal_u07 import example, prepare_qualification

    tmp_path = tmp_path.resolve()
    site = _worker_site(tmp_path)
    capture = prepare_qualification(tmp_path / "reference")
    cohort = example.make_cohort(capture["seed"])
    request, files = _compose(capture, cohort)
    py_id, = capture["node_params"]
    train = request["campaign"]["split_invocation"]["fold_set"]["sample_ids"]
    test = files["data-envelopes"][py_id + ".x"]["predict_cohort"]["physical_sample_ids"]
    assert len(train) == 36 and len(test) == 12 and set(train).isdisjoint(test)
    result = _run(tmp_path / "training", site, request, cohort, files)
    outcome, package = result["outcome"], result["portable_package"]
    assert [b["load_mode"] for b in package["artifact_bindings"]] == ["native_portable"] * 2
    assert {b["binding_id"]: b["node_id"] for b in package["output_bindings"]} == {"output:prediction": py_id, "output:r": R_NODE}
    payloads = package["execution_bundle"]["raw_artifact_payloads"]
    original_payload, = capture["package"]["execution_bundle"]["raw_artifact_payloads"].values()
    assert len(payloads) == 2 and original_payload in payloads.values()
    assert [e for e in outcome["oof_averages"] if e["predictions"]["producer_node"] == py_id] == capture["training_outcome"]["oof_averages"]
    reports = outcome["score_set"]["reports"]
    assert len(reports) == 24
    folds = [f["fold_id"] for f in outcome["effective_plan"]["fold_set"]["folds"]]
    expected: dict[tuple[str, str | None], int] = {("validation", fold): 12 for fold in folds}
    expected.update({("validation", name): 36 for name in ("avg", "w_avg")})
    expected.update({("test", name): 12 for name in [*folds, "avg", "w_avg", None]})
    expected["final", None] = 36
    for node in (py_id, R_NODE):
        rows = {(r["partition"], r["fold_id"]): r["row_count"] for r in reports if r["producer_node"] == node}
        assert rows == expected

    # Match the R refit and both scored populations using direct Methods calls.
    assert cohort.y is not None
    targets = dict(zip(cohort.sample_ids, cohort.y, strict=True))
    ridge = Ridge(alpha=0.2).fit(cohort.take(train).sources["nir"].values, np.asarray([targets[key] for key in train]))
    for partition, ids in (("final", train), ("test", test)):
        predicted = ridge.predict(cohort.take(ids).sources["nir"].values).ravel()
        rmse = np.sqrt(np.mean((predicted - np.asarray([targets[key] for key in ids])) ** 2))
        report, = [r for r in reports if r["producer_node"] == R_NODE and r["partition"] == partition and r["fold_id"] is None]
        assert report["metrics"]["rmse"] == pytest.approx(rmse, abs=1e-10)

    fresh, values = _cold_replay(tmp_path, site, request, capture, files, package)
    np.testing.assert_array_equal(values[py_id], capture["expected_prediction"])
    assert fresh.sources["nir"].sample_ids == fresh.sample_ids
    expected_r = ridge.predict(fresh.sources["nir"].values)
    np.testing.assert_allclose(values[R_NODE], expected_r.ravel(), rtol=0, atol=1e-10)
    assert not np.allclose(values[py_id], values[R_NODE])


def _cold_replay(tmp_path: Path, site: Path, request: Document, capture: Document, files: Document, package: Document,
                 *, extra: InstalledModel | None = None) -> tuple[MultimodalDataset, Document]:
    train = request["campaign"]["split_invocation"]["fold_set"]["sample_ids"]
    test = files["data-envelopes"][R_NODE + ".x"]["predict_cohort"]["physical_sample_ids"]
    _write(tmp_path / "package.json", package)
    shutil.rmtree(tmp_path / "training")
    shutil.rmtree(tmp_path / "reference")
    package = json.loads((tmp_path / "package.json").read_text())
    envelope, = capture["prediction_envelopes"].values()
    envelopes = dict.fromkeys(files["data-envelopes"], envelope)
    sign_replay = getattr(dag_ml, "sign_training_replay_request", None)
    assert callable(sign_replay)
    replay = sign_replay({
        **capture["prediction_request"], "source_outcome_fingerprint": _source_outcome_fingerprint(package),
        "data_envelope_keys": sorted(envelopes), "output_binding_ids": [b["binding_id"] for b in package["output_bindings"]],
    }).to_dict()
    fresh = MultimodalDataset.from_dict(capture["prediction_dataset"])
    trusted = [manifest_for_host(), _r_manifest()]
    if extra:
        trusted.append(dag_ml.derive_controller_manifest(extra.declaration()["controller"]).to_dict())
        trusted.sort(key=lambda m: m["controller_id"])
    loaded = _run(tmp_path / "replay", site, request, fresh, {
        "request": replay, "package": package, "envelopes": envelopes, "trusted-controllers": trusted,
    }, extra=extra)
    assert len(fresh.sample_ids) == 12 and set(fresh.sample_ids).isdisjoint(train + test)
    return fresh, _prediction_values(loaded, fresh)


def _prediction_values(loaded: Document, fresh: MultimodalDataset) -> Document:
    values = {}
    for output in loaded["outputs"]:
        block, = output["predictions"]
        by_id = dict(zip(block["sample_ids"], block["values"], strict=True))
        assert len(by_id) == len(block["sample_ids"]) == 12
        values[block["producer_node"]] = np.asarray([by_id[key] for key in fresh.sample_ids]).ravel()
    return values


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups")
@pytest.mark.parametrize("interrupt", [False, True])
def test_host_cancellation_stops_worker_tree(tmp_path: Path, interrupt: bool) -> None:
    """Keep the worker lock held until even its uncooperative child exits."""
    import fcntl

    from nirs4all.pipeline.dagml.mixed_process import _run_dag

    script = dedent("""
        import fcntl, os, signal, time
        from pathlib import Path
        if os.fork():
            os.wait()
        else:
            with open("worker.lock", "w") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if os.fork():
                    os.wait()
                else:
                    signal.signal(signal.SIGTERM, signal.SIG_IGN)
                    Path("ready").touch()
                    time.sleep(3)
    """)

    def stop() -> bool:
        if not (tmp_path / "ready").exists():
            return False
        if interrupt:
            raise KeyboardInterrupt
        return True

    token = SHOULD_STOP.set(stop)
    try:
        with pytest.raises(KeyboardInterrupt if interrupt else DagRunCancelled):
            _run_dag([sys.executable, "-I", "-S", "-B", "-c", script], tmp_path, controlled_environment(tmp_path, 1))
    finally:
        SHOULD_STOP.reset(token)
    with (tmp_path / "worker.lock").open() as lock:
        deadline = time.monotonic() + 1
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                assert time.monotonic() < deadline, "A descendant of the cancelled DAG is still running"
                time.sleep(0.01)


def _interrupt_refit(interpreter: str, worker_site: Path, *, wait_for_host: bool = False) -> list[str]:
    """Interrupt after native fit, before REFIT can return a predictor."""
    command = controlled_python(interpreter, worker_site)
    bootstrap = command.index("-c") + 1
    command[bootstrap] = dedent(f"""
        import json, os, sys
        from pathlib import Path
        if sys.argv[-1] == "--jsonl":
            sys.path.append(sys.argv[1])
            from nirs4all_core.methods.multimodal import MethodsMultimodalController
            sys.path.pop()
            event = MethodsMultimodalController._event
            def interrupt(self, operation, **fields):
                event(self, operation, **fields)
                if operation == "fit" and fields["fold"] is None:
                    Path(sys.argv[1]).with_name("interrupted.json").write_text(json.dumps(self.audit))
                    if {wait_for_host!r}:
                        import time
                        time.sleep(30)
                    os._exit(79)
            MethodsMultimodalController._event = interrupt
    """) + command[bootstrap]
    return command


@pytest.mark.skipif("NIRS4ALL_MIXED_RUNTIMES" not in os.environ, reason="requires approved Core provider installations")
def test_mixed_interrupted_refit_preserves_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A broken worker reply after both controllers fit must leave the prior run intact."""
    from nirs4all_core import native_workspace

    from nirs4all.pipeline.dagml import mixed_process
    from tests.integration.api.test_methods_multimodal_u07 import example, prepare_qualification

    tmp_path = tmp_path.resolve()
    providers = json.loads(Path(os.environ["NIRS4ALL_MIXED_RUNTIMES"]).read_bytes())
    capture = prepare_qualification(tmp_path / "reference")
    cohort = example.make_cohort(capture["seed"])
    request, files = _compose(capture, cohort)
    py_id, = capture["node_params"]
    requirements = [
        {"node": node, "runtime": tag, "lock_sha256": providers[tag]["inventory"]["lock_sha256"]}
        for node, tag in ((py_id, "python"), (R_NODE, "r"))
    ]
    core = Path(os.environ["NIRS4ALL_CORE_CLI"])
    host = mixed_process.MixedProcessHost(core, dagml_cli_path(), [providers[tag]["installation"] for tag in ("python", "r")], requirements)
    project = tmp_path / "project"
    initial = native_workspace(project, "create", cli=core, project_id="mixed")

    def train(name: str, revision: int) -> Document:
        return host.train(project, expected_revision=revision, workdir=tmp_path / name, name=name, request=request,
                          cohort=cohort, envelopes=files["data-envelopes"], relations=files["relations"], influence=files["influence"])

    previous = train("complete", initial["revision"])
    before = native_workspace(project, "list", cli=core, read_only=True)
    monkeypatch.setattr(mixed_process, "controlled_python", _interrupt_refit)
    with pytest.raises(subprocess.CalledProcessError) as failure:
        train("interrupted", previous["revision"])
    assert failure.value.cmd[1] == "execute-training"
    work = tmp_path / "interrupted"
    python = json.loads((work / "python/interrupted.json").read_bytes())
    r = [json.loads(line) for line in (work / "r/role/lifecycle.jsonl").read_text().splitlines()]
    folds = request["campaign"]["split_invocation"]["fold_set"]
    scopes = [set(fold["train_sample_ids"]) for fold in folds["folds"]]
    assert [set(e["sample_ids"]) for e in python if e["operation"] == "fit"] == [*scopes, set(folds["sample_ids"])]
    assert [set(e["sample_ids"]) for e in r if e["operation"] == "fit"][:len(scopes)] == scopes
    monkeypatch.setattr(mixed_process, "controlled_python", partial(_interrupt_refit, wait_for_host=True))
    cancelled = tmp_path / "cancelled"
    token = SHOULD_STOP.set((cancelled / "python/interrupted.json").exists)
    try:
        with pytest.raises(DagRunCancelled):
            train("cancelled", previous["revision"])
    finally:
        SHOULD_STOP.reset(token)
    for folder in (work, cancelled):
        assert not any((folder / name).exists() for name in ("result.json", "outcome.json", "package.json"))
    assert native_workspace(project, "list", cli=core, read_only=True) == before
    restored = tmp_path / "restored"
    native_workspace(project, "export_training", cli=core, read_only=True, run_id=previous["result"]["run_id"],
                     expected_revision=previous["revision"], destination=str(restored))
    for name in ("request.json", "outcome.json", "package.json"):
        member = "training_request.json" if name == "request.json" else name
        assert (restored / member).read_bytes() == (tmp_path / "complete" / name).read_bytes()


@requires_workers
def test_mixed_nested_oof_and_cold_replay(tmp_path: Path) -> None:
    """Compare the grouped two-level DAG with fold-local sklearn fits on the same IDs."""
    from sklearn.base import clone
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from tests.integration.api.test_methods_multimodal_u07 import _model, example, prepare_qualification

    tmp_path = tmp_path.resolve()
    site = _worker_site(tmp_path)
    capture = prepare_qualification(tmp_path / "reference")
    cohort = example.make_cohort(capture["seed"])
    request, files = _compose(capture, cohort, stack=True)
    py_node = request["graph"]["nodes"][0]
    result = _run(tmp_path / "training", site, request, cohort, files)
    outcome, package = result["outcome"], result["portable_package"]
    assert outcome["selection_output_id"] == "output:meta"
    assert [b["load_mode"] for b in package["artifact_bindings"]] == ["native_portable"] * 3
    trace = json.loads((tmp_path / "training/python/lifecycle.json").read_text())
    fits = {e["fold"]: e["sample_ids"] for e in trace if e["operation"] == "fit"}
    assert len(fits) == 10
    fresh, replay = _cold_replay(tmp_path, site, request, capture, files, package)

    fold_set = request["campaign"]["split_invocation"]["fold_set"]
    groups = fold_set["sample_groups"]
    train = fold_set["sample_ids"]
    test = files["data-envelopes"][R_NODE + ".x"]["predict_cohort"]["physical_sample_ids"]
    assert set(fits[None]) == set(train) == set(groups)
    assert set(test).isdisjoint(train)
    reports = [r for r in outcome["score_set"]["reports"] if r["producer_node"] == META]
    assert len(reports) == 11 and all(r["partition"] in ("validation", "test") for r in reports)
    model = _model(**py_node["params"])

    def base(ids: list[str], predict: MultimodalDataset) -> np.ndarray:
        data = cohort.take(ids)
        features, application = [], []
        for name, transform in model.transformers.items():
            transformer = clone(transform).fit(data.sources[name].values, data.y)
            weight = model.source_weights.get(name, 1.0)
            features.append(transformer.transform(data.sources[name].values) * weight)
            application.append(transformer.transform(predict.sources[name].values) * weight)
        first = clone(model.model).fit(np.column_stack(features), data.y)
        # The R Methods Ridge role standardizes X by default. The Python recipe disables that step.
        second = make_pipeline(StandardScaler(), Ridge(alpha=0.2)).fit(data.sources["nir"].values, data.y)
        return np.column_stack((first.predict(np.column_stack(application)), second.predict(predict.sources["nir"].values)))

    def check_score(fold_id: str | None, partition: str, ids: list[str], values: np.ndarray) -> float:
        report, = [r for r in reports if r["fold_id"] == fold_id and r["partition"] == partition]
        assert report["row_count"] == len(ids)
        rmse = np.sqrt(np.mean((values.ravel() - np.asarray(cohort.take(ids).y).ravel()) ** 2))
        assert report["metrics"]["rmse"] == pytest.approx(rmse, abs=2e-7, rel=0)
        return float(rmse)

    def complement(parent: list[str], subset: list[str]) -> list[str]:
        assert set(subset) < set(parent)
        held_out = [i for i in parent if i not in subset]
        assert {groups[i] for i in held_out}.isdisjoint(groups[i] for i in subset)
        return held_out

    validation_scores, test_predictions = [], []
    full_oof: dict[str, np.ndarray] = {}
    meta_oof: dict[str, float] = {}
    for fold in fold_set["folds"]:
        key, outer = fold["fold_id"], fold["train_sample_ids"]
        assert set(fits[key]) == set(outer)
        val = complement(train, outer)
        assert set(val) == set(fold["validation_sample_ids"])
        inner_oof: dict[str, np.ndarray] = {}
        for index in range(2):
            inner = fits[f"{key}.inner.fold{index}"]
            unseen = complement(outer, inner)
            assert set(unseen).isdisjoint(inner_oof)
            inner_oof.update(zip(unseen, base(inner, cohort.take(unseen)), strict=True))
        assert set(inner_oof) == set(outer)
        meta = make_pipeline(StandardScaler(), Ridge(alpha=0.7)).fit(np.stack([inner_oof[i] for i in outer]), cohort.take(outer).y)
        x_val = base(outer, cohort.take(val))
        full_oof.update(zip(val, x_val, strict=True))
        predicted = meta.predict(x_val)
        meta_oof.update(zip(val, predicted.ravel(), strict=True))
        validation_scores.append(check_score(key, "validation", val, predicted))
        test_predictions.append(meta.predict(base(outer, cohort.take(test))))
        check_score(key, "test", test, test_predictions[-1])
    # Each outer training ID has one OOF value. Each test ID has three estimates.
    assert min(validation_scores) > 0
    for label, weights in (("avg", None), ("w_avg", 1.0 / np.asarray(validation_scores))):
        check_score(label, "validation", train, np.asarray([meta_oof[i] for i in train]))
        check_score(label, "test", test, np.average(test_predictions, axis=0, weights=weights))
    refit = make_pipeline(StandardScaler(), Ridge(alpha=0.7)).fit(np.stack([full_oof[i] for i in train]), cohort.take(train).y)
    check_score(None, "test", test, refit.predict(base(train, cohort.take(test))))
    x_fresh = base(train, fresh)
    for node, expected in ((py_node["id"], x_fresh[:, 0]), (R_NODE, x_fresh[:, 1]), (META, refit.predict(x_fresh))):
        np.testing.assert_allclose(replay[node], expected.ravel(), rtol=0, atol=2e-7)


@pytest.mark.parametrize("stack", [False, True])
def test_fixed_request_binds_training_and_external_groups_without_fit(monkeypatch: pytest.MonkeyPatch, stack: bool) -> None:
    """Compilation cannot observe a fitted winner or use a substituted external cohort."""
    from nirs4all.pipeline.dagml.mixed_process import _training_inputs, prepare_mixed_regression
    from tests.integration.api.test_methods_multimodal_u07 import _model, example

    def unexpected_fit(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Compiling a fixed mixed request must not execute a campaign")

    monkeypatch.setattr(dag_ml, "execute_training", unexpected_fit)
    model = _model(model__alpha=0.37, source_weights__image=0.9)
    cohort = example.make_cohort(23)
    request = prepare_mixed_regression(model, cohort, r_alpha=0.41, meta_alpha=0.32 if stack else None)
    assert not hasattr(model, "native_pipeline_")
    plan = dag_ml.project_training_request(request).to_dict()["plan"]
    assert len(plan["variants"]) == 1
    assert request["options"]["selection_output_id"] == ("output:meta" if stack else "output:prediction")
    assert request["graph"]["nodes"][0]["operator"]["recipe"]["model"]["params"]["alpha"] == 0.37
    envelopes, relations, _ = _training_inputs(request, cohort, plan)
    assert len(relations["records"]) == 36
    test = next(iter(envelopes.values()))["predict_cohort"]
    assert len(test["physical_sample_ids"]) == 12
    assert request["campaign"]["metadata"]["external_test_cohort_fingerprint"] == test["cohort_fingerprint"]
    for row, error in ((0, "Training cohort"), (36, "external test scope")):
        for field in ("y", "groups"):
            changed = cohort.to_dict()
            changed[field]["values"][row] = "changed" if field == "groups" else 123.0
            with pytest.raises(ValueError, match=error):
                _training_inputs(request, MultimodalDataset.from_dict(changed), plan)
    training = cohort.take(plan["fold_set"]["sample_ids"])
    with pytest.raises(ValueError, match="external test scope"):
        _training_inputs(request, training, plan)
    standalone = prepare_mixed_regression(model, training, r_alpha=0.41)
    assert standalone["campaign"]["metadata"]["external_test_cohort_fingerprint"] is None
    with pytest.raises(ValueError, match="external test scope"):
        _training_inputs(standalone, cohort, dag_ml.project_training_request(standalone).to_dict()["plan"])


def test_named_r_models_sign_independent_controllers(tmp_path: Path) -> None:
    """Controller names bind logical nodes. Only local approval selects installations."""
    from nirs4all.pipeline.dagml.mixed_process import MixedProcessHost, prepare_mixed_regression
    from tests.integration.api.test_methods_multimodal_u07 import _model, example

    model = _model(model__alpha=0.37, source_weights__image=0.9)
    cohort = example.make_cohort(23)
    alphas = {"reference": 1.1, "batch_2": 0.25}
    request = prepare_mixed_regression(model, cohort, r_alpha=0.41, additional_r_alphas=alphas)
    reversed_alphas = dict(reversed(list(alphas.items())))
    assert request == prepare_mixed_regression(model, cohort, r_alpha=0.41, additional_r_alphas=reversed_alphas)
    plan = dag_ml.project_training_request(request).to_dict()["plan"]
    assert request["options"]["selection_output_id"] == "output:prediction"
    assert len(request["options"]["outputs"]) == 4
    for name, alpha in alphas.items():
        node = plan["node_plans"][f"model:r:{name}"]
        assert node["controller_id"] == f"{R_CONTROLLER}:{name}"
        assert node["params"]["alpha"] == alpha
        assert node["data_bindings"][0]["source_ids"] == plan["node_plans"][R_NODE]["data_bindings"][0]["source_ids"]
    assert not hasattr(model, "native_pipeline_")
    for bad in ("", "a/b", "x:y", "../other", "x\n", "R"):
        with pytest.raises(ValueError, match="R model name"):
            prepare_mixed_regression(model, cohort, r_alpha=0.41, additional_r_alphas={bad: 0.1})
    with pytest.raises(ValueError, match="finite nonnegative"):
        prepare_mixed_regression(model, cohort, r_alpha=0.41, additional_r_alphas={"invalid": float("nan")})
    with pytest.raises(ValueError, match="independent"):
        prepare_mixed_regression(model, cohort, r_alpha=0.41, additional_r_alphas=alphas, meta_alpha=0.33)
    if os.name == "nt":
        return  # The host itself is refused there, before it looks at the controllers.
    host = MixedProcessHost(tmp_path / "core", tmp_path / "dag", [], [], {f"{R_CONTROLLER}:reference": "substitute"})
    with pytest.raises(ValueError, match="built-in controllers"):
        host._start(tmp_path / "unexpected")
    assert not (tmp_path / "unexpected").exists()


def test_sealed_prediction_refuses_before_creating_a_worker_directory(tmp_path: Path) -> None:
    """Unsupported transports, scopes and layouts must not start a replay."""
    from nirs4all.pipeline.dagml.mixed_process import MixedProcessHost
    from tests.integration.api.test_methods_multimodal_u07 import example

    host = MixedProcessHost(tmp_path / "core", tmp_path / "dag", [], [])
    work = tmp_path / "workers"
    fields = {"expected_revision": 0, "workdir": work, "run_id": "run", "package_sha256": "0" * 64}
    cohort = example.make_cohort(31, prediction=True)
    with pytest.raises(ValueError, match="Unknown mixed prediction transport"):
        host.predict(tmp_path, cohort=cohort, transport="automatic", **fields)
    with pytest.raises(ValueError, match="target-free"):
        host.predict(tmp_path, cohort=example.make_cohort(31), transport="sealed_memfd_v1", **fields)
    custom = MixedProcessHost(tmp_path / "core", tmp_path / "dag", [], [], {"custom": "extra"})
    with pytest.raises(ValueError, match="built-in"):
        custom.predict(tmp_path, cohort=cohort, transport="sealed_memfd_v1", **fields)
    data = cohort.to_dict()
    nir, = [source for source in data["sources"] if source["name"] == "nir"]
    nir["presence_mask"]["values"][0] = False
    masked = MultimodalDataset.from_dict(data)
    with pytest.raises(ValueError, match="every source row"):
        host.predict(tmp_path, cohort=masked, transport="sealed_memfd_v1", **fields)
    assert not work.exists()


@pytest.mark.skipif("NIRS4ALL_MIXED_RUNTIMES" not in os.environ, reason="requires approved Core provider installations")
def test_independent_r_installations_replay_by_node(tmp_path: Path) -> None:
    """Two locked R distributions can share a DAG but cannot share a controller."""
    from nirs4all_core import native_workspace
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from nirs4all.pipeline.dagml.mixed_process import MixedProcessHost, prepare_mixed_regression
    from tests.integration.api.test_methods_multimodal_u07 import _model, example

    providers = json.loads(Path(os.environ["NIRS4ALL_MIXED_RUNTIMES"]).read_bytes())
    if "r_reference" not in providers:
        pytest.skip("requires a second approved R distribution")
    keys = ("python", "r", "r_reference")
    installations = [providers[key]["installation"] for key in reversed(keys)]
    locks = [providers[key]["inventory"]["lock_sha256"] for key in keys]
    assert len(set(locks)) == 3
    model = _model(model__alpha=0.37, source_weights__image=0.9)
    cohort = example.make_cohort(23)
    request = prepare_mixed_regression(model, cohort, r_alpha=0.41, additional_r_alphas={"reference": 1.1})
    py_node = request["graph"]["nodes"][0]["id"]
    named = "model:r:reference"
    core = Path(os.environ["NIRS4ALL_CORE_CLI"])
    project = tmp_path.resolve() / "project"
    created = native_workspace(project, "create", cli=core, project_id="two-r")

    def host(last_node: str) -> MixedProcessHost:
        requirements = [
            {"node": node, "runtime": runtime, "lock_sha256": lock}
            for node, runtime, lock in zip((py_node, R_NODE, last_node), ("python", "r", "r"), locks, strict=True)
        ]
        return MixedProcessHost(core, dagml_cli_path(), installations, requirements)

    stack = prepare_mixed_regression(model, cohort, r_alpha=0.41, meta_alpha=1.1)
    with pytest.raises(RuntimeError, match="conflicting_controller_installations"):
        host(META).train(project, expected_revision=created["revision"], workdir=project.parent / "conflict",
                         name="invalid", request=stack, cohort=cohort)
    saved = host(named).train(project, expected_revision=created["revision"], workdir=project.parent / "fit",
                              name="independent", request=request, cohort=cohort)
    fresh = example.make_cohort(31, prediction=True)
    replay = project.parent / "replay"
    loaded = host(named).predict(project, expected_revision=saved["revision"], workdir=replay, run_id=saved["result"]["run_id"],
                                 package_sha256=saved["result"]["sha256"], cohort=fresh)
    actual = _prediction_values(loaded, fresh)
    train = cohort.take(request["campaign"]["split_invocation"]["fold_set"]["sample_ids"])
    for node, folder, alpha in ((R_NODE, "r", 0.41), (named, "r-reference", 1.1)):
        events = [json.loads(line) for line in (replay / folder / "role/lifecycle.jsonl").read_text().splitlines()]
        assert [e["operation"] for e in events] == ["hydrate", "PREDICT", "dispose", "release"]
        assert {e["node_id"] for e in events} == {node}
        fitted = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(train.sources["nir"].values, train.y)
        expected = fitted.predict(fresh.sources["nir"].values)
        np.testing.assert_allclose(actual[node], expected.ravel(), rtol=0, atol=1e-10)
    assert not np.allclose(actual[R_NODE], actual[named])

    if sys.platform == "linux" and sys.byteorder == "little":
        mapped = project.parent / "sealed"
        predicted = host(named).predict(
            project, expected_revision=saved["revision"], workdir=mapped, run_id=saved["result"]["run_id"],
            package_sha256=saved["result"]["sha256"], cohort=fresh, transport="sealed_memfd_v1",
        )
        shared = _prediction_values(predicted, fresh)
        assert shared.keys() == actual.keys() == {py_node, R_NODE, named}
        for node in actual:
            np.testing.assert_array_equal(shared[node], actual[node])
        receipt = json.loads((mapped / "transport.json").read_bytes())
        assert receipt["payload_bytes"] == receipt["publication_copy_bytes"] == fresh.sources["nir"].values.nbytes
        assert receipt["released"] is True
        worker = json.loads((mapped / "python/worker.json").read_bytes())
        signal, = [source for source in worker["dataset"]["sources"] if source["name"] == "nir"]
        assert set(signal["array"]) == {"shape", "dtype"}
        assert worker["dataset"]["y"] is None
        manifest = json.loads(worker["nir_lease"])["tensor"]
        assert manifest["observation_ids"] == list(fresh.sample_ids)
        assert manifest["tensor_fingerprint"] == receipt["tensor_fingerprint"]
        events = json.loads((mapped / "python/lifecycle.json").read_bytes())
        reports = [next(event for event in events if event["operation"] == "map_readonly")]
        for folder in ("r", "r-reference"):
            events = [json.loads(line) for line in (mapped / folder / "role/lifecycle.jsonl").read_text().splitlines()]
            assert [event["operation"] for event in events] == ["hydrate", "PREDICT", "dispose", "release"]
            reports.append(events[1]["transport"])
        for report in reports:
            assert report["profile"] == "sealed_memfd_v1"
            assert report["payload_bytes"] == receipt["payload_bytes"] and report["copied_bytes"] == 0
            assert report["tensor_fingerprint"] == receipt["tensor_fingerprint"]
        assert "nir_lease" not in (mapped / "transfer/package.json").read_text()
