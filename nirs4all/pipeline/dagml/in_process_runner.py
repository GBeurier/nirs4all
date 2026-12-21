"""In-process dag-ml execution (Mechanism B) — the perf-parity twin of :mod:`.cli_runner`.

``cli_runner.run_cv_refit_bundle`` drives ``dag-ml-cli`` as a SUBPROCESS: it writes the DSL /
envelope / graph to disk, launches the process adapter, and reads back ``bundle.json``. This module
runs the SAME campaign IN-PROCESS through the PyO3 bridge (``dag_ml._dag_ml.run_cv_refit_in_process``)
— no subprocess, no per-call import tax. The bridge owns the data path (the SAME envelope-based Rust
``InMemoryDataProvider`` the CLI uses, so the per-fold ``data_views``/``sample_ids`` are produced
IDENTICALLY); only operator execution crosses back to Python, through an ``op_callback`` that closes
over the SAME :func:`node_runner.run_node` the subprocess adapter calls.

The returned ``{node_results, scores}`` carries the native ``ScoreSet`` (cross-fold OOF average +
the REFIT final/test reports) — byte-identical to the subprocess ``bundle.scores`` — so the caller
maps it into a ``RunResult`` with the SAME score-extraction (:func:`result._scores_to_run_result`).

Parity contract: in-process scores == subprocess scores == legacy, for any pipeline the static subprocess
path supports. The dataset / fold-children / sample-metadata are loaded with the EXACT same logic the
subprocess adapter uses (:func:`process_adapter._build_handler`), so identity (and therefore the wire
ids) match — the only divergence is that the materialization happens in THIS process, not a child.
Generated-view campaigns can also run in an isolated Python worker through
:mod:`.generated_subprocess`; the static CLI has no generated-view callback.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import pickle
from pathlib import Path
from typing import Any

from nirs4all.pipeline.dagml_bridge import controller_manifests, named_model_input_spec

from .cancellation import DagRunCancelled
from .diagram_trace import active_diagram_trace
from .identity import mint_identity
from .node_runner import clear_cv_weight_transfers, run_node
from .resolver import MaterializationResolver
from .resources import current_execution_resources
from .training_controls import validate_cv_weight_transfer_graph


def in_process_enabled() -> bool:
    """True when the in-process mechanism (Mechanism B) is selected (ADR-17 cutover: ON by default).

    Since the ADR-17 cutover the in-process PyO3 path is the DEFAULT: an UNSET ``N4A_DAGML_INPROCESS``
    means ENABLED (no per-call subprocess import tax). The env var only lets a caller force the
    SUBPROCESS path (Mechanism A) for debugging / isolation: a value in ``{0, false, off}``
    (case-insensitive) returns ``False`` (subprocess); ANY other value — incl. ``1``/``true``/``on`` —
    returns ``True`` (in-process).

    This is the OPT-IN flag's semantics only; whether the in-process path can actually be USED also
    depends on the ``dag_ml._dag_ml`` extension loading (:func:`_dagml_extension_loads`). The router
    (:func:`run_cv_refit_bundle_router`) falls back to subprocess when the extension fails to load even
    if this returns ``True`` — a real in-process RUNTIME error is NOT caught (it propagates).
    """
    value = os.environ.get("N4A_DAGML_INPROCESS")
    if value is None:
        return True
    return value.strip().lower() not in {"0", "false", "off"}


def _dagml_extension_loads() -> bool:
    """True when the compiled in-process PyO3 extension ``dag_ml._dag_ml`` imports AND loads.

    The ONLY signal that gates in-process vs subprocess fallback: a wheel install that ships a working
    extension can run in-process; one missing it (or whose ``.so`` fails to LOAD) cannot, and must use
    the subprocess CLI instead. Actually IMPORTS the extension (find_spec alone would pass a corrupt
    ``.so`` that fails on load), but does NOTHING ELSE — it never runs a campaign — so a genuine
    in-process runtime/operator error (raised later, inside :func:`run_cv_refit_bundle`) is never
    misread here as "extension unavailable" and silently rerouted to subprocess.
    """
    import importlib

    try:
        importlib.import_module("dag_ml._dag_ml")
    except ImportError:
        return False
    return True


def _load_dataset(dataset_path: str, dataset_pickle: str | None) -> tuple[Any, dict[str, dict[int, list[int]]] | None, dict[str, tuple[Any, dict[int, int], set[int]]] | None]:
    """Load the dataset and optional fold-local data, mirroring the subprocess adapter.

    A ``dataset_pickle`` (augmentation runs) is preferred over the reloadable path: a dict payload
    carries ``{"dataset": ..., "fold_children": ..., "fold_feature_views": ...}``, a bare pickle is the
    dataset alone; without a pickle the dataset is reloaded from the path. Identical to the subprocess
    child's load, so ``mint_identity`` yields the same wire ids the DSL / envelope / fold-set use.
    """
    if dataset_pickle:
        with open(dataset_pickle, "rb") as handle:
            payload = pickle.load(handle)  # noqa: S301 - host-written dataset for this run
        if isinstance(payload, dict):
            return payload["dataset"], payload.get("fold_children"), payload.get("fold_feature_views")
        return payload, None, None
    from nirs4all.data.config import DatasetConfigs

    return DatasetConfigs(dataset_path).get_dataset_at(0), None, None


def run_cv_refit_bundle(
    *,
    dsl: dict[str, Any],
    envelope: dict[str, Any],
    graph: dict[str, Any],
    dataset_path: str,
    selection_metric: str = "rmse",
    sample_metadata: dict[str, dict[str, Any]] | None = None,
    dataset_pickle: str | None = None,
    dataset: Any | None = None,
    fold_children: dict[str, dict[int, list[int]]] | None = None,
    fold_feature_views: dict[str, tuple[Any, dict[int, int], set[int]]] | None = None,
    random_state: int | None = None,
    refit: bool = True,
    refit_top_k: int = 1,
    training_sample_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Run a CV+refit bundle IN-PROCESS; return ``{returncode, stdout, results, scores}``.

    Drop-in for :func:`cli_runner.run_cv_refit_bundle` (same keyword signature minus the subprocess-only
    ``workdir`` / ``dagml_cli`` / ``venv_python``): the router can dispatch to either by the env flag.

    * ``scores`` — the native ``ScoreSet`` (``{reports: [...]}``), byte-identical to the subprocess
      ``bundle.scores`` the CLI emits; mapped by :func:`result._scores_to_run_result`.
    * ``results`` — the per-node ``NodeResult`` frames (FIT_CV validation/OOF + REFIT predictions),
      matching the subprocess ``results.jsonl`` capture.
    * ``returncode`` / ``stdout`` — always ``0`` / ``""`` on success; a bridge refusal raises
      (``DagMlError``) instead of returning a non-zero code, so the caller's ``returncode != 0`` guard
      is a no-op here (success-path parity).

    ``dataset`` is the host's ALREADY-MATERIALIZED ``SpectroDataset`` (with ``fold_children`` and
    optional ``fold_feature_views`` for a
    fold-local augmentation run): when given, the resolver is built from it directly — no disk reload.
    ``run_via_dagml`` already materialized this exact dataset (its identity fingerprint equals the
    reloadable path's, verified in :func:`dataset._dataset_inputs`) and, for augmentation / rep-fusion,
    it IS the object that was pickled for the subprocess — so the resolver is byte-identical to the
    reload/pickle path. When ``dataset`` is ``None`` the dataset is loaded per :func:`_load_dataset`.
    """
    import importlib

    # The compiled PyO3 extension `dag_ml._dag_ml` is not re-exported by the package facade and
    # ships no stub, so import it dynamically (the facade only wraps the control-plane JSON fns).
    dag_ml_ext = importlib.import_module("dag_ml._dag_ml")

    if dataset is None:
        dataset, fold_children, fold_feature_views = _load_dataset(dataset_path, dataset_pickle)
    view_store = getattr(dataset, "_generated_view_store", None)
    if sample_metadata is None:
        meta_path = os.environ.get("N4A_DAGML_SAMPLE_META_PATH")
        if meta_path and Path(meta_path).exists():
            sample_metadata = json.loads(Path(meta_path).read_text(encoding="utf-8"))

    # The op_callback IS process_adapter._build_handler's lambda — the SAME run_node over the SAME
    # resolver/nodes/edges/y_transform/store, so operators execute identically to the subprocess.
    resolver = MaterializationResolver(dataset, mint_identity(dataset), fold_children, fold_feature_views)
    named_input = named_model_input_spec(dsl)
    if named_input is not None:
        from .fixed_cohort_views import FixedCohortViewStore

        if view_store is not None:
            raise ValueError("named Torch requires fixed IO cohorts rather than generated views")
        view_store = FixedCohortViewStore(resolver, named_input, envelope)
    validate_cv_weight_transfer_graph(graph, resolver)
    nodes = {node["id"]: node for node in graph["nodes"]}
    edges = graph.get("edges", [])
    y_transform_node = next((node for node in graph["nodes"] if node["kind"] == "y_transform"), None)
    store: dict[Any, Any] = {}
    from .progress import execution_progress

    observer = execution_progress()
    progress_bundle, progress_folds = observer.open_bundle(dsl, graph, refit_only=training_sample_ids is not None) if observer is not None else (0, {})
    diagram = active_diagram_trace()
    if diagram is not None:
        diagram.open(graph, dsl, envelope)

    cancelled: DagRunCancelled | None = None

    def op_callback(task: dict[str, Any]) -> dict[str, Any]:
        nonlocal cancelled
        if view_store is not None and task["node_plan"]["kind"] in {"model", "tuner", "transform"} and not task.get("data_view_receipts"):
            raise ValueError("generated model or transform task is missing native data-view receipts")
        generated_views = view_store.bind_task(task) if view_store is not None and task.get("data_view_receipts") else None
        node = nodes[task["node_plan"]["node_id"]]
        if observer is not None:
            observer.task(progress_bundle, progress_folds, task, node, completed=False)
        try:
            result = run_node(task, resolver, nodes.__getitem__, store, edges, y_transform_node, sample_metadata, generated_views,
                              graph_metadata=graph.get("metadata"))
        except DagRunCancelled as exc:
            # The native bridge wraps Python callback failures in DagMlRuntimeError.
            cancelled = exc
            raise
        if observer is not None:
            observer.task(progress_bundle, progress_folds, task, node, completed=True)
        return result

    bridge_args = (
        json.dumps(dsl), json.dumps(envelope),
        json.dumps(controller_manifests(dsl)), op_callback,
    )
    resources = json.dumps(current_execution_resources().to_contract())
    # Native selection must use the same seed as the signed compiled campaign.
    root_seed = dsl.get("root_seed")
    if root_seed is None:
        root_seed = random_state if random_state is not None else 0
    try:
        if training_sample_ids is None:
            payload = json.loads(dag_ml_ext.run_cv_refit_in_process(
                *bridge_args, selection_metric, resources, refit, refit_top_k, view_store, root_seed,
            ))
        else:
            # Operator selection already has validation evidence. Run only the chosen fit.
            payload = json.loads(dag_ml_ext.execute_phase_in_process(
                *bridge_args, "REFIT", training_sample_ids=training_sample_ids, resource_limits_json=resources,
                **({"view_callback": view_store} if view_store is not None else {}),
            ))
            if payload["phase"] != "REFIT":
                raise ValueError("selected operator returned an unexpected phase")
    except dag_ml_ext.DagMlRuntimeError:
        if cancelled is not None:
            raise cancelled from None
        raise
    finally:
        clear_cv_weight_transfers(store)
    if view_store is not None:
        manifest = payload.get("generated_view_manifest")
        if not isinstance(manifest, dict):
            raise ValueError("generated DAG-ML run is missing its native data-view manifest")
        if named_input is not None:
            dataset._dagml_fixed_cohort_view_manifest = manifest
        else:
            dataset._dagml_generated_view_manifest = manifest
    node_results = payload.get("node_results", [])
    from .native_vote import collect_vote_evidence
    from .node_runner import collect_cv_searches

    outcome = {
        "returncode": 0,
        "stdout": "",
        "results": node_results,
        "scores": payload.get("scores"),
        "mixed_columns": payload.get("mixed_columns", {}),
        "residual_gates": payload.get("residual_gates", []),
        "variant_catalog": payload.get("variant_catalog", []),
        "selected_refit_variant_ids": payload.get("selected_refit_variant_ids", []),
        "generated_view_manifest": payload.get("generated_view_manifest"),
        "classification_evidence": collect_vote_evidence(store),
        "cv_searches": collect_cv_searches(store) if not refit else [],
        # The fitted REFIT estimators the run produced, captured HOST-SIDE from the live `store` the
        # op_callback closed over (P3 Slice 2c-i, D1 — zero ABI change). The store STILL holds the REFIT
        # estimators keyed by the artifact-handle ints, and each REFIT NodeResult carries those same
        # handles in `artifact_handles`, so we read the fitted models back without any node_runner / bridge
        # / Rust change. The subprocess adapter serializes the same capture shape to a run-local
        # sidecar, which its parent loads after CLI completion.
        "refit_artifacts": _capture_refit_artifacts(node_results, store),
    }
    if diagram is not None:
        diagram.completed = True
    return outcome


def _capture_refit_artifacts(node_results: list[dict[str, Any]], store: dict[int, Any]) -> list[dict[str, Any]]:
    """Capture the fitted REFIT estimators from the live in-process model store (P3 Slice 2c-i, D1).

    Each REFIT ``NodeResult`` records its persisted model under ``artifact_handles[artifact_id]`` with the
    integer ``handle`` that keys :data:`store` (the in-process model store the op_callback closed over, set
    at REFIT in :func:`~nirs4all.pipeline.dagml.node_runner.run_model_node`), and the matching descriptor
    in ``artifacts[*]`` (``id`` / ``kind`` / ``controller_id`` / ``backend``). We pair the two by
    ``artifact_id`` and read ``store[handle]`` (``{estimator, y_transform}``), so the captured payload
    carries the LIVE fitted ``estimator`` + ``y_transform`` plus the ArtifactRef descriptor fields the
    writer needs. The store only ever holds REFIT artifacts (FIT_CV/OOF estimators are NEVER stored — see
    the node runner), so this captures the leakage-safe refit models only.

    MULTIPLE artifacts (D3): a branch / stacking / operator-expanded shape emits several REFIT model nodes,
    each its own handle in the store, so this returns a LIST (one entry per REFIT artifact). A handle absent
    from the store (defensive — should not happen for a REFIT artifact) is skipped.
    """
    descriptors: dict[str, dict[str, Any]] = {}
    captured: list[dict[str, Any]] = []
    for frame in node_results:
        result = frame.get("result") if frame.get("type") == "result" else frame
        if not result:
            continue
        for descriptor in result.get("artifacts", []) or []:
            descriptors[descriptor["id"]] = descriptor
        for artifact_id, handle_ref in (result.get("artifact_handles") or {}).items():
            handle = handle_ref.get("handle")
            bundle = store.get(handle) if handle is not None else None
            if bundle is None:
                continue
            descriptor = descriptors.get(artifact_id, {})
            from .named_torch_estimator import DagMLNamedTorchEstimator
            from .target_capture import captured_target_transform

            named_origin = {}
            if isinstance(bundle["estimator"], DagMLNamedTorchEstimator):
                from .node_runner import validate_named_refit_origin

                validate_named_refit_origin(bundle, descriptor)
                named_origin = {
                    "named_refit_origin": json.loads(json.dumps(bundle["named_refit_origin"])),
                    "named_refit_fingerprint": bundle["named_refit_fingerprint"],
                    "content_fingerprint": descriptor["content_fingerprint"],
                }
            late_origin = {}
            if hasattr(bundle["estimator"], "_nirs4all_late_partial_refit_origin"):
                from .multimodal_contracts import validate_late_partial_refit_origin

                validate_late_partial_refit_origin(bundle, descriptor)
                late_origin = {
                    "late_partial_refit_origin": json.loads(json.dumps(bundle["late_partial_refit_origin"])),
                    "late_partial_refit_fingerprint": bundle["late_partial_refit_fingerprint"],
                    "content_fingerprint": descriptor["content_fingerprint"],
                }

            captured.append(
                {
                    "artifact_id": artifact_id,
                    "estimator": bundle["estimator"],
                    **{key: bundle[key] for key in ("fold_estimators", "stacking_schema", "fold_stacking_schemas") if key in bundle},
                    "y_transform": captured_target_transform(
                        bundle["y_transform"], bundle.get("target_decoder"), bundle["estimator"]
                    ),
                    "kind": descriptor.get("kind"),
                    "controller_id": descriptor.get("controller_id"),
                    "backend": descriptor.get("backend"),
                    **named_origin,
                    **late_origin,
                }
            )
    return captured


def _refit_artifact_path(directory: Path, artifact_id: str) -> Path:
    """Use a stable, filename-safe key for a run-local fitted artifact."""
    return directory / f"{hashlib.sha256(artifact_id.encode('utf-8')).hexdigest()}.joblib"


def _load_subprocess_refit_artifacts(
    node_results: list[dict[str, Any]], directory: Path, *, trusted_sha256: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Load trusted Python artifacts declared by native REFIT frames.

    Same-run callers own their fresh private directory. For cold replay supply
    digests by artifact ID from the trusted producer independently of the files.
    The digest detects substitution. It cannot establish trust in Python code.
    """
    import joblib

    captured: list[dict[str, Any]] = []
    for frame in node_results:
        result = frame.get("result") if frame.get("type") == "result" else frame
        if not isinstance(result, dict):
            continue
        for descriptor in result.get("artifacts", []) or []:
            artifact_id = descriptor["id"]
            path = _refit_artifact_path(directory, artifact_id)
            if not path.exists():
                raise RuntimeError(f"subprocess REFIT artifact {artifact_id!r} was not captured")
            if trusted_sha256 is None:
                payload = joblib.load(path)  # noqa: S301 - run-local file written by the trusted adapter
            else:
                data = path.read_bytes()
                if hashlib.sha256(data).hexdigest() != trusted_sha256.get(artifact_id):
                    raise ValueError(f"subprocess REFIT artifact {artifact_id!r} has no matching trusted SHA-256")
                payload = joblib.load(io.BytesIO(data))  # noqa: S301 - exact bytes of a trusted host artifact
            if not isinstance(payload, dict) or payload.get("artifact_id") != artifact_id:
                raise ValueError(f"subprocess REFIT artifact {artifact_id!r} does not match its descriptor")
            from .named_torch_estimator import DagMLNamedTorchEstimator

            if isinstance(payload["estimator"], DagMLNamedTorchEstimator):
                from .node_runner import validate_named_refit_origin

                validate_named_refit_origin(payload, descriptor)
            captured.append(payload)
    return captured


def attach_test_cohort(dataset: Any, graph: dict[str, Any], envelope: dict[str, Any]) -> None:
    """Bind a retained cohort independently of the training fold universe."""
    # A held-out test cohort is a separate native authority. FIT_CV may read it
    # through a non-fit companion view, but the ordinary training envelope and
    # fold relations must continue to describe only the CV universe.
    test = list(dataset.index_column("sample", {"partition": "test"})) if dataset is not None else []
    if dataset is not None and test:
        import dag_ml

        from nirs4all.data.multimodal import MultimodalSpectroDataset

        from .envelope import build_test_envelope, target_names
        from .raw_training_lowerer import _array_content_fingerprint

        source_metadata = None
        if graph.get("metadata", {}).get("prediction_availability") is not None:
            from .source_missing import prediction_source_presence_metadata

            source_metadata = prediction_source_presence_metadata(dataset, [int(row) for row in test])
        test_envelope = build_test_envelope(dataset, mint_identity(dataset), test, envelope, metadata_by_sample=source_metadata)
        cohort_builder = getattr(dag_ml, "attach_predict_cohort_to_envelope", None)
        if not callable(cohort_builder):
            raise RuntimeError("the installed DAG-ML runtime lacks the native test-cohort constructor")
        if isinstance(dataset, MultimodalSpectroDataset):
            # Raw source blocks cannot be concatenated into a numeric matrix.
            # Bind the external cohort to its typed, source-aware buffers.
            data_content_fingerprint = dataset.content_hash(sample_rows=test)
        else:
            data_content_fingerprint = _array_content_fingerprint("X", dataset.x({"partition": "test"}, layout="2d"))
        envelope.update(
            cohort_builder(
                envelope,
                {
                    "role": "external_test",
                    "relations": test_envelope["coordinator_relations"],
                    "target_names": target_names(dataset),
                    "data_content_fingerprint": data_content_fingerprint,
                    "target_content_fingerprint": _array_content_fingerprint("y", dataset.y({"partition": "test"})),
                },
            ).to_dict()
        )


def _split_host_evidence(frames: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Separate local vote and search receipts from native CLI node results."""
    evidence = []
    searches = []
    native_frames = []
    for frame in frames:
        if frame.get("type") == "nirs4all_cv_search":
            if frame.get("schema_version") != 1 or not isinstance(frame.get("search"), dict):
                raise ValueError("invalid CV search sidecar")
            searches.append(frame["search"])
        elif frame.get("type") == "nirs4all_classification_evidence":
            records = frame.get("records")
            if frame.get("schema_version") != 1 or not isinstance(records, list) or not all(isinstance(record, dict) for record in records):
                raise ValueError("invalid classification evidence sidecar")
            evidence.extend(records)
        else:
            native_frames.append(frame)
    return native_frames, evidence, searches


def run_cv_refit_bundle_router(
    *,
    dsl: dict[str, Any],
    envelope: dict[str, Any],
    graph: dict[str, Any],
    dataset_path: str,
    workdir: Any,
    dagml_cli: str,
    venv_python: str,
    selection_metric: str = "rmse",
    sample_metadata: dict[str, dict[str, Any]] | None = None,
    dataset_pickle: str | None = None,
    dataset: Any | None = None,
    fold_children: dict[str, dict[int, list[int]]] | None = None,
    fold_feature_views: dict[str, tuple[Any, dict[int, int], set[int]]] | None = None,
    random_state: int | None = None,
    refit: bool = True,
    refit_top_k: int = 1,
    training_sample_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Route CV/refit to the direct binding, static CLI, or generated Python worker.

    All branches return the SAME outcome shape — ``{returncode, stdout, results, scores}`` — so the
    ``_run_*`` call sites read ``outcome["scores"]`` uniformly (no ``bundle.json`` re-read). The in-process
    branch (the DEFAULT since the ADR-17 cutover — :func:`in_process_enabled`) drives
    :func:`run_cv_refit_bundle` here and gets ``scores`` directly from the bridge. The subprocess branch
    (Mechanism A) drives :func:`cli_runner.run_cv_refit_bundle` and lifts ``scores`` from the
    ``bundle.json`` the CLI wrote.

    MECHANISM CASCADE (ADR-17): try in-process when it is selected AND the ``dag_ml._dag_ml`` extension
    loads (:func:`_dagml_extension_loads`); if the extension does NOT load (a wheel install missing /
    with a broken ``.so``), fall through to the subprocess CLI; the subprocess branch then requires the
    ``dag-ml-cli`` binary and raises :class:`DagMlUnavailable` when it is missing too (NEITHER mechanism
    available → ``run()`` falls back to legacy with a warning). The ``dag-ml-cli`` existence check lives
    HERE, in the subprocess branch ONLY — so an in-process-capable wheel never needs the sibling CLI.

    Crucially the extension probe gates ONLY the import/LOAD, never the campaign: a real in-process
    runtime/operator error from :func:`run_cv_refit_bundle` propagates untouched (never silently
    rerouted to subprocess or swallowed into legacy).

    Keeping ``workdir`` / ``dagml_cli`` / ``venv_python`` in the signature lets the call sites pass the
    SAME kwargs to either path; the in-process branch ignores those subprocess-only inputs.

    ``dataset`` (the host's already-materialized ``SpectroDataset``, with ``fold_children`` for a
    fold-local augmentation run) lets the direct binding build its resolver without reloading it.
    The static CLI ignores it and re-materializes from ``dataset_path`` / ``dataset_pickle``;
    the generated worker uses its view store but reloads the fixed PLAN dataset separately.

    ``random_state`` seeds the static CLI adapter as before. The direct host is
    seeded by ``run_via_dagml``; the generated worker seeds its own Python RNG
    and passes the same seed to DAG-ML's control RNG. Generated views never use
    the static CLI because it has no callback or receipt transport.
    """
    attach_test_cohort(dataset, graph, envelope)
    fold_set = (dsl.get("split_invocation") or {}).get("fold_set")
    if isinstance(fold_set, dict):
        for node in graph.get("nodes", []):
            if node.get("kind") in {"model", "tuner"}:
                metadata = dict(node.get("metadata") or {})
                metadata["nirs4all_pipeline_fold_set"] = fold_set
                node["metadata"] = metadata
    if training_sample_ids is not None:
        # AOM can consume the projected training folds on the host. The owner
        # phase still receives a concrete recipe without another split.
        dsl = {key: value for key, value in dsl.items() if key != "split_invocation"}
    view_store = getattr(dataset, "_generated_view_store", None)
    if view_store is not None and not _dagml_extension_loads():
        raise NotImplementedError("generated data views require the DAG-ML Python binding")
    if in_process_enabled() and _dagml_extension_loads():
        return run_cv_refit_bundle(
            dsl=dsl,
            envelope=envelope,
            graph=graph,
            dataset_path=dataset_path,
            selection_metric=selection_metric,
            sample_metadata=sample_metadata,
            dataset_pickle=dataset_pickle,
            dataset=dataset,
            fold_children=fold_children,
            fold_feature_views=fold_feature_views,
            random_state=random_state,
            refit=refit,
            refit_top_k=refit_top_k, training_sample_ids=training_sample_ids,
        )
    if active_diagram_trace() is not None:
        raise NotImplementedError("Measured diagrams require the in-process DAG-ML binding")
    if named_model_input_spec(dsl) is not None:
        raise NotImplementedError("named Torch requires the in-process DAG-ML binding with attested fixed-cohort views; ordinary CLI execution is unsupported")
    if view_store is not None:
        from .generated_subprocess import run_generated_subprocess

        return run_generated_subprocess(
            dsl=dsl, envelope=envelope, graph=graph, dataset=dataset,
            dataset_path=dataset_path, dataset_pickle=dataset_pickle,
            workdir=workdir, venv_python=venv_python,
            selection_metric=selection_metric, sample_metadata=sample_metadata,
            random_state=random_state, refit=refit, refit_top_k=refit_top_k,
            training_sample_ids=training_sample_ids,
        )

    # Subprocess branch (Mechanism A): either in-process was disabled or its extension did not load.
    # The dag-ml-cli existence check belongs HERE (not at the run() entry) so an in-process-capable
    # wheel never requires the sibling cargo-built CLI; a missing CLI here means NEITHER mechanism is
    # available, so raise DagMlUnavailable for run() to fall back to legacy with a warning.
    from .errors import DagMlUnavailable

    if not Path(dagml_cli).exists():
        raise DagMlUnavailable(
            f"the dag-ml backend is not available: the in-process extension 'dag_ml._dag_ml' "
            f"did not load and the dag-ml-cli binary was not found at {dagml_cli} "
            "(build it: cargo build -p dag-ml-cli --release)"
        )

    if training_sample_ids is not None:
        from .cli_runner import run_refit_phase_cli

        phase = run_refit_phase_cli(
            dsl=dsl, envelope=envelope, graph=graph, training_sample_ids=training_sample_ids,
            dataset_path=dataset_path, workdir=workdir, dagml_cli=dagml_cli, venv_python=venv_python,
            dataset_pickle=dataset_pickle, sample_metadata=sample_metadata, random_state=random_state,
        )
        if phase["returncode"]:
            return phase
        output = json.loads(phase["phase_output"].read_text())
        if output["phase"] != "REFIT":
            raise ValueError("selected operator CLI returned an unexpected phase")
        _, votes, _ = _split_host_evidence(phase["results"])
        return {
            "classification_evidence": votes,
            "returncode": 0, "stdout": phase["stdout"], "results": output["node_results"],
            "scores": output["scores"],
            "refit_artifacts": _load_subprocess_refit_artifacts(output["node_results"], phase["artifact_dir"]),
        }

    from .cli_runner import run_cv_refit_bundle as _subprocess_run_cv_refit_bundle

    outcome = _subprocess_run_cv_refit_bundle(
        dsl=dsl,
        envelope=envelope,
        graph=graph,
        dataset_path=dataset_path,
        workdir=workdir,
        dagml_cli=dagml_cli,
        venv_python=venv_python,
        selection_metric=selection_metric,
        sample_metadata=sample_metadata,
        dataset_pickle=dataset_pickle,
        random_state=random_state,
        refit=refit,
        refit_top_k=refit_top_k,
    )
    native_frames, evidence, searches = _split_host_evidence(outcome["results"])
    outcome["results"] = native_frames
    outcome["classification_evidence"] = evidence
    outcome["cv_searches"] = searches
    # Lift the native ScoreSet from the bundle the CLI wrote, so the outcome shape matches the
    # in-process branch (the call sites read outcome["scores"], not bundle.json). Only on success;
    # a non-zero returncode is handled by the caller's guard before scores are ever consumed.
    bundle_path = Path(workdir) / "bundle.json"
    bundle = json.loads(bundle_path.read_text()) if outcome["returncode"] == 0 and bundle_path.exists() else {}
    outcome["scores"] = bundle.get("scores")
    outcome["mixed_columns"] = bundle.get("metadata", {}).get("mixed_columns", {})
    outcome["residual_gates"] = bundle.get("metadata", {}).get("residual_gates", [])
    outcome["variant_catalog"] = bundle.get("metadata", {}).get("variant_catalog", [])
    # A single CLI winner lives on ExecutionBundle itself. Only a top-k
    # refit writes the ordered list to metadata.
    primary = bundle.get("selected_variant_id")
    outcome["selected_refit_variant_ids"] = (
        [primary] if refit_top_k == 1 and primary is not None
        else bundle.get("metadata", {}).get("selected_refit_variant_ids", [])
    )
    # The adapter serializes its fitted REFIT models to this run's private artifact directory.
    # Only descriptors in the captured native results can select files for loading.
    outcome["refit_artifacts"] = _load_subprocess_refit_artifacts(native_frames, Path(workdir) / "refit_artifacts") if outcome["returncode"] == 0 else []
    return outcome
