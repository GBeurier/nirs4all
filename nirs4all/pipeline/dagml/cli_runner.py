"""Assemble dag-ml-cli inputs for a CV+refit run and drive the binary (Phase 2b-ii.3).

This is the integration seam that makes dag-ml execute a nirs4all pipeline end-to-end. Two
things the plain compat DSL does NOT provide had to be added as top-level DSL fields (the
compat lowerer preserves them verbatim):

* ``data_bindings`` — binds the **model** node's input ``x`` to the data source, carrying the
  envelope's fingerprint triple (the runtime keys its data provider by that triple, not by
  source id). The compat ``sources`` step is a no-op, and there is no auto-edge from the graph
  interface input to the first node, so without a binding the node gets empty ``data_views``.
  The binding targets the model node specifically because our node runner re-fetches features
  by the task's own sample_ids (it does not consume upstream edge data).
* ``split_invocation.fold_set`` — a materialized ``FoldSet``. KFold *params* are inert: dag-ml
  has no runtime/host splitter that materializes the outer fold set, so the host must compute
  the folds (``build_fold_set``) and embed them.

With both, the runtime emits per-fold ``data_views{sample_ids}`` and the adapter resolves real
X/y. Verified end-to-end against ``dag-ml-cli run-process-dsl-cv-refit-bundle``: the FIT_CV OOF
matches direct sklearn KFold. The envelope must be scoped to the CV universe (``build_envelope(
…, sample_ints=train_pool)``) so every relation lives inside the fold set.
"""

from __future__ import annotations

import json
import os
import shlex
import stat
import subprocess
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

from nirs4all.pipeline.dagml_bridge import build_dagml_plan, controller_manifests, named_model_input_spec, pipeline_to_dsl
from nirs4all.pipeline.random_state import run_seed

from .dataset import _require_prepared_dataset_transport
from .envelope import build_fold_set
from .worker_environment import controlled_environment, controlled_python

if TYPE_CHECKING:
    from .identity import IdentityMap

_SOURCE_ID = "src0"


def model_node_id(pipeline: list[Any], *, dsl_id: str = "nirs4all-pipeline") -> str:
    """The compiler's id for the model node (compile-first; do not re-derive the ordinal)."""
    if named_model_input_spec(pipeline) is not None:
        import dag_ml

        dsl = pipeline_to_dsl(pipeline, dsl_id)
        graph = dag_ml.compile_pipeline_dsl_artifact_with_controllers(dsl, controller_manifests(dsl)).graph.to_dict()
    else:
        graph = build_dagml_plan(pipeline, plan_id="plan:probe", dsl_id=dsl_id).to_dict()["graph_plan"]["graph"]
    model = next((node["id"] for node in graph["nodes"] if node["kind"] == "model"), None)
    if model is None:
        raise ValueError("The pipeline has no model step. Add an estimator, for example {\"model\": Ridge()}.")
    return str(model)


def _binding_sources(envelope: dict[str, Any], source_id: str) -> list[str]:
    """The per-source ids the binding declares, read from the envelope's plan.

    Single-source keeps ``[source_id]`` (BYTE-IDENTICAL); a multi-source (early-fusion) envelope
    declares one ``materialize`` step per source, so the binding lists every source the engine fuses.
    """
    materialized = [step["source_id"] for step in envelope["plan"]["steps"] if step["kind"] == "materialize" and step.get("source_id")]
    return materialized if len(materialized) > 1 else [source_id]


def _source_index_metadata(envelope: dict[str, Any], sources: list[str]) -> dict[str, Any]:
    """The dag-ml source-concat contract: native source id -> feature block index."""
    if len(sources) <= 1:
        return {}
    source_layout = envelope.get("plan", {}).get("source_layout")
    source_ids = source_layout.get("source_ids") if isinstance(source_layout, dict) else None
    ordered_sources = source_ids if isinstance(source_ids, list) and all(isinstance(item, str) for item in source_ids) else sources
    return {"source_index": {source: index for index, source in enumerate(ordered_sources)}}


def _data_binding(model_id: str, envelope: dict[str, Any], *, source_id: str = _SOURCE_ID) -> dict[str, Any]:
    """A DataBinding on one model node's ``x`` input, carrying the envelope's fingerprints.

    ``output_representation`` follows the envelope's plan output: ``tabular_numeric`` for a single
    source (BYTE-IDENTICAL) or ``feature_block_set`` for multi-source early fusion (the N per-source
    blocks are fused by sample_id — host-side in the resolver's ``x_rows(concat_source=True)``).
    """
    sources = _binding_sources(envelope, source_id)
    return {
        "node_id": model_id,
        "input_name": "x",
        "request_id": envelope["plan"]["id"],
        "schema_fingerprint": envelope["schema_fingerprint"],
        "plan_fingerprint": envelope["plan_fingerprint"],
        "relation_fingerprint": envelope["relation_fingerprint"],
        "output_representation": envelope["plan"]["output_representation"],
        "feature_set_id": "x",
        "source_ids": sources,
        "require_relations": True,
        "metadata": {
            **_source_index_metadata(envelope, sources),
            **({"feature_axes": envelope["_host_feature_axes"]} if "_host_feature_axes" in envelope else {}),
        },
    }


def data_bindings_for(
    model_id: str, envelope: dict[str, Any], *, source_id: str = _SOURCE_ID,
    model_input: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Bind an aggregate X input or each explicitly declared dense source port.

    Named bindings preserve the global envelope fingerprints but attest one
    projected table each. The cohort's native source identities must retain
    their captured user-name mapping, including during PREDICT replay.
    """
    if model_input is None:
        return [_data_binding(model_id, envelope, source_id=source_id)]
    layout = envelope.get("plan", {}).get("source_layout") or {}
    names, native_ids = layout.get("source_order"), layout.get("source_ids")
    if (not isinstance(names, list) or not isinstance(native_ids, list) or len(names) != len(native_ids)
            or any(not isinstance(value, str) or not value for value in [*names, *native_ids])
            or len(set(names)) != len(names) or len(set(native_ids)) != len(native_ids)):
        raise ValueError("named inputs require an explicit unique envelope source-name/source-id table")
    mapping = dict(zip(names, native_ids, strict=True))
    ports = model_input["ports"]
    if set(mapping) != {port["name"] for port in ports}:
        raise ValueError("named input ports must cover exactly the envelope sources")
    bindings = []
    for port in ports:
        name, metadata = port["name"], port["metadata"]
        if metadata["source_id"] != mapping[name]:
            raise ValueError(f"named source {name!r} changed captured native source identity; cohort source order must be preserved")
        binding = _data_binding(model_id, envelope, source_id=mapping[name])
        binding.update(input_name=name, source_ids=[mapping[name]], output_representation=port["accepted_representations"][0],
                       feature_set_id=f"x:{mapping[name]}", metadata={"source_name": name},
                       view_policy={"include_refit_test_view": True})
        bindings.append(binding)
    return bindings


def data_bindings_for_nodes(model_ids: list[str], envelope: dict[str, Any], *, source_id: str = _SOURCE_ID) -> list[dict[str, Any]]:
    """One DataBinding per model node — the N per-partition model nodes of a separation branch."""
    return [_data_binding(model_id, envelope, source_id=source_id) for model_id in model_ids]


def data_bindings_for_fitted_x_chain(
    graph: dict[str, Any], model_id: str, envelope: dict[str, Any], *, source_id: str = _SOURCE_ID,
    force: bool = False, full_train_only: bool = False,
) -> list[dict[str, Any]]:
    """Bind each X node when any step requests a native, node-local fit scope."""
    bindings = data_bindings_for(model_id, envelope, source_id=source_id)
    transforms = [node for node in graph["nodes"] if node["kind"] == "transform"]
    if not force and not any(node.get("metadata", {}).get("nirs4all_fit_on_all") is True for node in transforms):
        return bindings
    for node in transforms:
        binding = _data_binding(node["id"], envelope, source_id=source_id)
        if node.get("metadata", {}).get("nirs4all_fit_on_all") is True:
            # A CV task needs the exact fold train list, including any exclusions.
            # The opt-in all-observation scope applies only during full training.
            binding["view_policy"] = {
                "fit_partition": "all_observations",
                "include_augmented_train": True,
                "unsafe_flags": ["allow_fit_cv_all_observations_view"],
            } if full_train_only else {"include_refit_test_view": True, "include_augmented_train": True}
        bindings.append(binding)
    return bindings


def split_invocation_for(identity: IdentityMap, folds: list[tuple[list[int], list[int]]], *, n_splits: int, shuffle: bool = True, holdout_train: bool = False) -> dict[str, Any]:
    """A split_invocation with an embedded, materialized FoldSet (params alone are inert)."""
    if holdout_train:
        return {
            "id": "split:outer",
            "controller_id": None,
            "params": {"kind": "declared_holdout"},
            "fold_set": build_fold_set(identity, folds, set_id="folds.outer"),
            "refit_scope": "holdout_train",
        }
    return {
        "id": "split:outer",
        "controller_id": None,
        "params": {"kind": "kfold", "n_splits": n_splits, "shuffle": shuffle},
        "fold_set": build_fold_set(identity, folds, set_id="folds.outer"),
    }


def declare_task(dsl: dict[str, Any], task_type: str | None) -> None:
    """Tell DAG-ML that a regression predicts quantities: its scores then hold no accuracy or f1."""
    if task_type == "regression":
        dsl.setdefault("metadata", {})["prediction_task"] = task_type


def needs_dynamic_feature_axis(pipeline: list[Any]) -> bool:
    """A feature selector changes the source axis only after its fit completes."""

    from n4m import roles

    return any(
        isinstance(step, roles.NativeSelector)
        or (isinstance(step, dict) and isinstance(step.get("preprocessing"), roles.NativeSelector))
        for step in pipeline
    )


def assemble_cv_refit_dsl(pipeline: list[Any], identity: IdentityMap, envelope: dict[str, Any], folds: list[tuple[list[int], list[int]]], *, dsl_id: str = "nirs4all-pipeline", n_splits: int, source_id: str = _SOURCE_ID, force_fitted_x_chain: bool = False, holdout_train: bool = False) -> dict[str, Any]:
    """The executable compat DSL: lowered pipeline + embedded fold_set + model data binding."""
    dsl = pipeline_to_dsl(pipeline, dsl_id)
    dsl["split_invocation"] = split_invocation_for(identity, folds, n_splits=n_splits, holdout_train=holdout_train)
    from .target_capture import pipeline_task_type
    from .target_domains import bin_domain_policy, fold_local_domains_available, learned_bin_transform

    learned_targets = learned_bin_transform(pipeline)
    if learned_targets is not None and pipeline_task_type(pipeline, "") == "classification" and fold_local_domains_available():
        dsl.setdefault("metadata", {})["target_domain_policy"] = bin_domain_policy(learned_targets, model_node_id(pipeline, dsl_id=dsl_id))
    named_input = named_model_input_spec(dsl)
    if named_input is not None:
        dsl["data_bindings"] = data_bindings_for(model_node_id(pipeline, dsl_id=dsl_id), envelope, model_input=named_input)
        return dsl
    # A selector's chosen feature indices are known only after its fold-local
    # fit. Keep that transformation as a native node so its output axis can be
    # handed to a downstream wavelength-aware operator in the same fold.
    dynamic_axis = needs_dynamic_feature_axis(pipeline)
    if not force_fitted_x_chain and not dynamic_axis and not any(
        isinstance(step, dict) and (step.get("metadata") or {}).get("nirs4all_fit_on_all") is True
        for step in dsl["pipeline"]
    ):
        dsl["data_bindings"] = data_bindings_for(model_node_id(pipeline, dsl_id=dsl_id), envelope, source_id=source_id)
        return dsl

    # An opt-in global-fit transform is a real native task with its own scoped
    # view. Bind every X transform in the chain so its predecessor's fitted
    # handle reaches it through the graph edge instead of refitting at the model.
    graph = build_dagml_plan(pipeline, plan_id="plan:probe", dsl_id=dsl_id).to_dict()["graph_plan"]["graph"]
    model_id = next(node["id"] for node in graph["nodes"] if node["kind"] == "model")
    dsl["data_bindings"] = data_bindings_for_fitted_x_chain(graph, model_id, envelope, source_id=source_id, force=force_fitted_x_chain or dynamic_axis)
    return dsl


def assemble_constrained_cv_refit_dsl(pipeline: list[Any], identity: IdentityMap, envelope: dict[str, Any], folds: list[tuple[list[int], list[int]]], *, dsl_id: str = "nirs4all-pipeline", n_splits: int, holdout_train: bool = False) -> dict[str, Any]:
    """The executable DSL for a CONSTRAINED operator generator: survivor-branch Generator + fold_set (ADR-17 1a + 1b).

    Lowers the constrained ``_or_``-pick / ``_cartesian_`` pipeline into ONE canonical Generator step whose
    branches are the pruned survivor sequences (each ``[<transforms>, <model>]``;
    :func:`~nirs4all.pipeline.dagml_bridge.lower_constrained_operator_pipeline`), then embeds the fold_set.
    The ``data_bindings`` are deliberately EMPTY here: the survivor-branch graph compiles ONE model node per
    survivor (Mechanism B namespacing), and the caller (:func:`_run_native_operator_generation`) re-binds
    EVERY model node after compile — exactly as the flat operator-SELECT path re-binds its per-choice model
    nodes — so an a-priori single binding (which would also force a wrong-path ``pipeline_to_dsl`` compile in
    ``model_node_id``) is neither needed nor correct.
    """
    from nirs4all.pipeline.dagml_bridge import lower_constrained_operator_pipeline

    dsl = lower_constrained_operator_pipeline(pipeline, dsl_id)
    dsl["split_invocation"] = split_invocation_for(identity, folds, n_splits=n_splits, holdout_train=holdout_train)
    dsl["data_bindings"] = []
    return dsl


def write_launcher_shim(path: Path, venv_python: str, *, worker_site: Path | None = None, sidecars_only: bool = False) -> Path:
    """Write a non-``.py`` executable shim that re-execs the adapter under the project venv.

    dag-ml-cli runs a ``.py`` adapter under the *system* python3 (which lacks nirs4all), so the
    adapter must be a non-``.py`` executable. Result frames are captured by the adapter itself
    (``N4A_DAGML_RESULT_CAPTURE``), robust vs ``tee`` pipe-buffer line splitting.

    The ``--describe`` handshake is routed to the adapter run *as a standalone file* rather than
    ``-m nirs4all.…``: ``python -m`` imports the ``nirs4all`` parent package first (its ``__init__``
    eagerly pulls sklearn + pandas, ~1.4s) before the module's ``--describe`` short-circuit can fire,
    so it would re-import the whole library just to print a STATIC capability dict and discard the
    process. Run by path, the file is ``__main__`` with no package import, so ``--describe`` answers in
    a few ms. The persistent worker keeps the ``-m`` form because it needs the package's relative
    imports + the real nirs4all stack to materialize data and fit operators.
    """
    module = "nirs4all.pipeline.dagml.process_adapter"
    if worker_site is None:
        from . import process_adapter

        describe = [venv_python, str(Path(process_adapter.__file__).resolve())]
        worker = [venv_python, "-m", module]
    else:
        worker = [*controlled_python(venv_python, worker_site), module]
        describe = [venv_python, "-I", "-S", "-B", str(worker_site / "nirs4all/pipeline/dagml/process_adapter.py")]
    if sidecars_only:
        worker.append("--sidecars-only")
    path.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "--describe" ]; then\n'
        f'  exec {shlex.join(describe)} "$@"\n'
        "fi\n"
        f'exec {shlex.join(worker)} "$@"\n'
    )
    path.chmod(path.stat().st_mode | stat.S_IEXEC | stat.S_IRUSR)
    return path


def _prepare_cli_workdir(
    worker_site: Path | None, venv_python: str, dagml_cli: str, workdir: Path,
    dataset_path: str, dataset_pickle: str | None, graph: dict[str, Any],
) -> None:
    """Check the single-model CPU profile before touching any run files."""
    from .resources import current_execution_resources

    if worker_site is None:
        workdir.mkdir(parents=True, exist_ok=True)
        return
    controlled_python(venv_python, worker_site)
    if not all(Path(path).is_absolute() for path in (dagml_cli, workdir, dataset_path)):
        raise ValueError("controlled workers require absolute CLI, work and dataset paths")
    if current_execution_resources().gpu_devices or dataset_pickle is not None or [node["kind"] for node in graph["nodes"]] != ["model"]:
        raise NotImplementedError("controlled workers require a single CPU model and a path-based dataset")
    allowed = os.environ.get("DAGML_ADAPTER_ALLOWLIST")
    if allowed is not None and str(workdir / "n4a_adapter") not in allowed.split(os.pathsep):
        raise PermissionError("controlled launcher is outside DAGML_ADAPTER_ALLOWLIST")
    workdir.mkdir(mode=0o700, parents=True, exist_ok=False)


def _run_cli(command: list[str], env: dict[str, str], worker_site: Path | None, cpu_threads: int) -> subprocess.CompletedProcess[str]:
    if worker_site is None:
        return subprocess.run(command, capture_output=True, text=True, env=env, check=False)
    with tempfile.TemporaryDirectory(prefix="n4a-worker-") as directory:
        private = Path(directory).resolve()
        clean = controlled_environment(private, cpu_threads)
        clean.update(env)
        return subprocess.run(command, capture_output=True, text=True, env=clean, cwd=private, check=False)


def run_cv_refit_bundle(
    *,
    dsl: dict[str, Any],
    envelope: dict[str, Any],
    graph: dict[str, Any],
    dataset_path: str,
    workdir: Path,
    dagml_cli: str,
    venv_python: str,
    selection_metric: str = "rmse",
    sample_metadata: dict[str, dict[str, Any]] | None = None,
    dataset_pickle: str | None = None,
    random_state: int | None = None,
    refit: bool = True,
    refit_top_k: int = 1,
    worker_site: Path | None = None,
) -> dict[str, Any]:
    """Write inputs + shim, run ``dag-ml-cli run-process-dsl-cv-refit-bundle``, return outputs.

    Set ``worker_site`` only for an explicitly trusted installed CPU environment.
    Supply a new workdir. Each task runs in a fresh process with private run storage.

    Returns ``{returncode, stdout, results}`` with the scheduler's committed
    NodeResult frames, OOF predictions and any host-only evidence.

    ``selection_metric`` (``rmse`` | ``accuracy``) is forwarded to ``--selection-metric``: when the
    DSL compiles to multiple ``plan.variants`` (native param-level generation) and no variant is
    pinned, dag-ml runs single-variant FIT_CV per variant, scores each variant's cross-fold OOF
    average, and refits the best — so ``bundle.scores`` reflects the natively-selected winner.

    ``sample_metadata`` (``{wire_id: {col: value}}``) is written for the adapter to honor
    separation-branch ``branch_view`` selectors (each fanned model fits/predicts only its
    partition). Omit it for non-branch pipelines.

    ``dataset_pickle`` (a path to a pickled augmented ``SpectroDataset``) is passed to the adapter
    via ``N4A_DAGML_DATASET_PICKLE`` so it loads the exact same synthetic rows the DSL/envelope were
    built from (a ``sample_augmentation`` run; augmentation is not reproducible across processes).
    Omit it for non-augmentation pipelines.

    ``random_state`` (the run's seed) is forwarded to the adapter via ``N4A_RANDOM_STATE`` in the
    PER-CALL child ``env`` dict ONLY (never ``os.environ``), so the fresh-python worker seeds its global
    RNG (``init_global_random_state``) before fitting — making an unseeded stochastic operator
    reproducible. Set only for this launch and explicitly dropped otherwise, so no stale seed leaks
    into a later run or a concurrent dag-ml run.
    """
    if named_model_input_spec(dsl) is not None:
        raise NotImplementedError("named Torch requires attested fixed-cohort views from the in-process binding; ordinary CLI execution is unsupported")
    _require_prepared_dataset_transport()
    _prepare_cli_workdir(worker_site, venv_python, dagml_cli, workdir, dataset_path, dataset_pickle, graph)
    (workdir / "dsl.json").write_text(json.dumps(dsl))
    manifests = controller_manifests(dsl)
    (workdir / "controllers.json").write_text(json.dumps(manifests))
    (workdir / "envelope.json").write_text(json.dumps(envelope))
    (workdir / "graph.json").write_text(json.dumps(graph))
    capture = workdir / "results.jsonl"
    # Fresh capture per launch: a stale structured error frame from an earlier run in a REUSED workdir
    # must not be read back as this run's error_kind — that could flip a no-frame CLI/planner crash into a
    # spurious DagMlUnsupported fallback (P0 round-5 must-fix). The error_kind classification is only sound
    # over frames written by THIS subprocess.
    capture.unlink(missing_ok=True)
    oof_average_path = workdir / "oof_average.json"
    oof_average_path.unlink(missing_ok=True)
    node_results_path = workdir / "native_node_results.json"
    node_results_path.unlink(missing_ok=True)
    artifact_dir = workdir / "refit_artifacts"
    artifact_dir.mkdir(exist_ok=True)
    for stale_artifact in artifact_dir.glob("*.joblib"):
        stale_artifact.unlink()
    fitted_x_dir = workdir / "fitted_x"
    fitted_x_dir.mkdir(exist_ok=True)
    for stale_chain in fitted_x_dir.glob("*.joblib"):
        stale_chain.unlink()
    shim = write_launcher_shim(workdir / "n4a_adapter", venv_python, worker_site=worker_site, sidecars_only=True)

    env = {
        **(os.environ if worker_site is None else {"DAGML_ADAPTER_ALLOWLIST": str(shim)}),
        "N4A_DAGML_DATASET_PATH": dataset_path,
        "N4A_DAGML_GRAPH_PATH": str(workdir / "graph.json"),
        "N4A_DAGML_RESULT_CAPTURE": str(capture),
        "N4A_DAGML_REFIT_ARTIFACT_DIR": str(artifact_dir),
        "N4A_DAGML_FITTED_X_DIR": str(fitted_x_dir),
    }
    # The adapter PRIORITIZES N4A_DAGML_DATASET_PICKLE / N4A_DAGML_SAMPLE_META_PATH over the dataset
    # path. The child env inherits os.environ, so a stale value from an earlier run (or the caller's
    # shell) would make THIS run load the wrong dataset/metadata. Set each ONLY for the run that needs
    # it and explicitly DROP it otherwise, so a non-augmentation / non-branch run never inherits a stale one.
    if dataset_pickle is not None:
        env["N4A_DAGML_DATASET_PICKLE"] = dataset_pickle
    else:
        env.pop("N4A_DAGML_DATASET_PICKLE", None)
    if sample_metadata is not None:
        (workdir / "sample_meta.json").write_text(json.dumps(sample_metadata))
        env["N4A_DAGML_SAMPLE_META_PATH"] = str(workdir / "sample_meta.json")
    else:
        env.pop("N4A_DAGML_SAMPLE_META_PATH", None)
    # Per-call seed for the fresh-python worker (no os.environ mutation).
    env["N4A_RANDOM_STATE"] = str(run_seed(random_state))
    from .resources import current_execution_resources

    resources = current_execution_resources()
    resource_args = ["--cpu-threads", str(resources.cpu_threads)]
    for device in resources.gpu_devices:
        resource_args.extend(("--gpu-device", device))
    proc = _run_cli(
        [
            dagml_cli, "run-process-dsl-cv-refit-bundle",
            "--dsl", str(workdir / "dsl.json"), "--controllers", str(workdir / "controllers.json"),
            "--envelope", str(workdir / "envelope.json"), "--adapter", str(shim), *(["--persistent"] if worker_site is None else []),
            "--selection-metric", selection_metric,
            *(["--root-seed", str(dsl["root_seed"])] if dsl.get("root_seed") is not None else []),
            *([] if refit else ["--no-refit"]),
            *([] if refit_top_k == 1 else ["--refit-top-k", str(refit_top_k)]),
            "--oof-average-output", str(oof_average_path),
            "--node-results-output", str(node_results_path),
            *resource_args,
            "--bundle-id", "bundle:n4a", "--plan-id", "plan:n4a",
            "--output", str(workdir / "bundle.json"), "--prediction-cache-output", str(workdir / "cache.json"),
        ],
        env, worker_site, resources.cpu_threads,
    )
    results = [json.loads(line) for line in capture.read_text().splitlines() if line.strip()] if capture.exists() else []
    if proc.returncode == 0:
        # The coordinator resolves output ports and produces native nodes. The
        # Python callbacks precede those decisions. The adapter capture
        # supplies the host CV search sidecars.
        results = [frame for frame in results if frame.get("type") == "nirs4all_cv_search"]
        results.extend(json.loads(node_results_path.read_text()))
        results.extend(json.loads(oof_average_path.read_text()))
    return {"returncode": proc.returncode, "stdout": proc.stdout + proc.stderr, "results": results}


def run_refit_phase_cli(
    *, dsl: dict[str, Any], envelope: dict[str, Any], graph: dict[str, Any],
    training_sample_ids: list[str], dataset_path: str, workdir: Path,
    dagml_cli: str, venv_python: str, dataset_pickle: str | None = None,
    sample_metadata: dict[str, dict[str, Any]] | None = None,
    random_state: int | None = None,
    package_id: str | None = None,
    worker_site: Path | None = None,
) -> dict[str, Any]:
    """Run one no-splitter REFIT with attested row order.

    The opt-in worker_site profile follows run_cv_refit_bundle and needs a new workdir.
    """
    if named_model_input_spec(dsl) is not None:
        raise NotImplementedError("named Torch requires attested fixed-cohort views from the in-process binding; ordinary CLI execution is unsupported")
    _require_prepared_dataset_transport()
    _prepare_cli_workdir(worker_site, venv_python, dagml_cli, workdir, dataset_path, dataset_pickle, graph)
    for name, payload in (
        ("dsl", dsl), ("controllers", controller_manifests(dsl)),
        ("envelope", envelope), ("graph", graph),
        ("training_sample_ids", training_sample_ids),
    ):
        (workdir / f"{name}.json").write_text(json.dumps(payload))
    capture = workdir / "results.jsonl"
    capture.unlink(missing_ok=True)
    artifact_dir = workdir / "refit_artifacts"
    artifact_dir.mkdir(exist_ok=True)
    for stale_artifact in artifact_dir.glob("*.joblib"):
        stale_artifact.unlink()
    fitted_x_dir = workdir / "fitted_x"
    fitted_x_dir.mkdir(exist_ok=True)
    for stale_chain in fitted_x_dir.glob("*.joblib"):
        stale_chain.unlink()
    shim = write_launcher_shim(workdir / "n4a_adapter", venv_python, worker_site=worker_site)
    env = {
        **(os.environ if worker_site is None else {"DAGML_ADAPTER_ALLOWLIST": str(shim)}),
        "N4A_DAGML_DATASET_PATH": dataset_path,
        "N4A_DAGML_GRAPH_PATH": str(workdir / "graph.json"),
        "N4A_DAGML_RESULT_CAPTURE": str(capture),
        "N4A_DAGML_REFIT_ARTIFACT_DIR": str(artifact_dir),
        "N4A_DAGML_FITTED_X_DIR": str(fitted_x_dir),
    }
    if dataset_pickle is None:
        env.pop("N4A_DAGML_DATASET_PICKLE", None)
    else:
        env["N4A_DAGML_DATASET_PICKLE"] = dataset_pickle
    if sample_metadata is None:
        env.pop("N4A_DAGML_SAMPLE_META_PATH", None)
    else:
        (workdir / "sample_meta.json").write_text(json.dumps(sample_metadata))
        env["N4A_DAGML_SAMPLE_META_PATH"] = str(workdir / "sample_meta.json")
    env["N4A_RANDOM_STATE"] = str(run_seed(random_state))
    from .resources import current_execution_resources

    resources = current_execution_resources()
    resource_args = ["--cpu-threads", str(resources.cpu_threads)]
    for device in resources.gpu_devices:
        resource_args.extend(("--gpu-device", device))
    proc = _run_cli(
        [
            dagml_cli, "run-process-dsl-refit-phase",
            "--dsl", str(workdir / "dsl.json"),
            "--controllers", str(workdir / "controllers.json"),
            "--envelope", str(workdir / "envelope.json"),
            "--training-sample-ids", str(workdir / "training_sample_ids.json"),
            "--adapter", str(shim), *(["--persistent"] if worker_site is None else []),
            "--output", str(workdir / "phase.json"),
            *(["--package-id", package_id, "--package-output", str(workdir / "initial_full_refit_package.json")]
              if package_id is not None else []),
            *resource_args,
        ],
        env, worker_site, resources.cpu_threads,
    )
    results = [json.loads(line) for line in capture.read_text().splitlines() if line.strip()] if capture.exists() else []
    return {
        "returncode": proc.returncode,
        "stdout": proc.stdout + proc.stderr,
        "results": results,
        "phase_output": workdir / "phase.json",
        "artifact_dir": artifact_dir,
    }
