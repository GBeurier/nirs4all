"""nirs4all process adapter — speaks the dag-ml JSONL frame protocol.

Wraps :func:`run_node` in the stdin/stdout control-frame loop that ``dag-ml-cli`` drives
(``--describe`` handshake, then ``init``/``task``/``close`` frames, or bare one-shot
tasks). Mirrors ``dag-ml/examples/adapters/sklearn_process_controller.py`` exactly, but the
node execution fetches real ``SpectroDataset`` rows + real operators instead of synthesizing.

Launched per worker by the coordinator. ``main`` loads the dataset and the compiled graph
from env (``N4A_DAGML_DATASET_PATH`` / ``N4A_DAGML_GRAPH_PATH``) — the coordinator passes
only ``sample_ids`` per task, so the adapter owns the ``sample_id → X/y`` materialization
(the resolver) and the ``node_id → operator`` lookup (the compiled graph). :func:`run_jsonl_loop`
is dependency-injected so it is testable in-process with no subprocess.

Note: the launcher must re-exec this under the project venv — ``dag-ml-cli`` runs a ``.py``
adapter under the *system* ``python3`` (which lacks nirs4all), so a non-``.py`` shim is used.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable
from typing import IO, Any, Protocol

# `run_node` is NOT imported at module scope: it pulls sklearn + the whole nirs4all package (~1.4s).
# The `--describe` handshake answers from a STATIC payload and must pay none of that, so the heavy
# import is deferred into `_build_handler` (the worker path) — see `main`.


class _Writer(Protocol):
    def write(self, text: str, /) -> int: ...
    def flush(self) -> None: ...

_FRAME_SCHEMA_VERSION = 1
_DESCRIPTION_SCHEMA_VERSION = 1
_PROTOCOL = "dag-ml-process-adapter"
_CAPABILITIES = ["control_frames_v1", "node_task_json_v1", "node_result_json_v1", "persistent_workers", "worker_env", "stateful_refit_artifacts"]

NodeHandler = Callable[[dict[str, Any]], dict[str, Any]]


class _ClosingNodeHandler:
    """Delegate task execution and retain an explicit worker cleanup callback."""

    def __init__(self, handle: NodeHandler, close: Callable[[], None]) -> None:
        self._handle = handle
        self._close = close

    def __call__(self, task: dict[str, Any]) -> dict[str, Any]:
        return self._handle(task)

    def close(self) -> None:
        self._close()


def describe() -> dict[str, Any]:
    """The coordinator handshake description (modes + capabilities advertised)."""
    return {
        "schema_version": _DESCRIPTION_SCHEMA_VERSION,
        "protocol": _PROTOCOL,
        "adapter_id": "nirs4all-dagml-process-adapter",
        "supported_modes": ["one_shot", "jsonl"],
        "capabilities": sorted(_CAPABILITIES),
    }


def _emit(out: _Writer, payload: dict[str, Any]) -> None:
    # Append a complete frame, rather than interleaving encoder chunks from
    # several persistent workers writing the same capture.
    out.write(json.dumps(payload, sort_keys=True) + "\n")
    out.flush()


def _error(code: str, message: str) -> dict[str, Any]:
    return {"type": "error", "schema_version": _FRAME_SCHEMA_VERSION, "error": {"code": code, "message": message, "retryable": False}}


def _classifying_handler(handle: NodeHandler, capture_path: str | None) -> NodeHandler:
    """Wrap the node handler so a node-execution exception is CLASSIFIED into a structured error frame.

    A failure inside ``run_node`` is one of three kinds, which the host must NOT conflate (parity with the
    in-process path, where a deliberately-unsupported condition is catchable and a genuine bug propagates):

    * the node raised :class:`~nirs4all.pipeline.dagml.errors.DagMlUnsupported` (a shape the dag-ml path
      cannot run) → ``error_kind = "unsupported"`` (the host reports an explicit refusal); else
    * an operator failed in cross-validation → ``error_kind = "operator_failure"`` (a comparison goes on without its variant); else
    * ANY other exception (a GENUINE bug — e.g. a model fit failure) → ``error_kind = "error"`` (the host
      propagates the real error).

    The classification is written as a DEDICATED STRUCTURED FIELD on a JSONL error frame appended to the
    result-capture file (the channel the host reads as ``outcome["results"]``), NOT free text in stdout —
    so a genuine error whose message merely *contains* the marker words cannot spoof it. The exception is
    then re-raised so the adapter still exits non-zero (the CLI surfaces the run failure).
    """
    from dag_ml import OperatorFailure

    from .errors import ERROR_KIND_GENERIC, ERROR_KIND_OPERATOR, ERROR_KIND_UNSUPPORTED, DagMlUnsupported
    from .result import _legacy_fold_id

    def wrapped(task: dict[str, Any]) -> dict[str, Any]:
        try:
            return handle(task)
        except Exception as exc:
            operator = isinstance(exc, OperatorFailure)
            kind = ERROR_KIND_OPERATOR if operator else ERROR_KIND_UNSUPPORTED if isinstance(exc, DagMlUnsupported) else ERROR_KIND_GENERIC
            if capture_path:
                message = f"{(str(exc).splitlines() or [''])[0]}, fold {_legacy_fold_id(task['fold_id'])}" if operator else str(exc)
                frame = _error(type(exc).__name__, message)
                frame["error_kind"] = kind
                with open(capture_path, "a", encoding="utf-8") as capture_file:
                    _emit(capture_file, frame)
            raise

    close = getattr(handle, "close", None)
    if callable(close):
        return _ClosingNodeHandler(wrapped, close)
    return wrapped


def run_jsonl_loop(infile: IO[str], outfile: _Writer, handle: NodeHandler) -> None:
    """Drive the control-frame loop: ``init``/``close`` acks, ``task`` results, bare one-shot tasks.

    A failed operator gives an error frame, and the worker stays ready for the next variant.
    """
    from dag_ml import OperatorFailure

    try:
        for raw in infile:
            line = raw.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                _emit(outfile, _error("invalid_json", str(exc)))
                continue
            frame_type = payload.get("type") if isinstance(payload, dict) else None
            if frame_type is None:  # bare one-shot task
                _emit(outfile, handle(payload))
            elif frame_type == "init":
                _emit(outfile, {"type": "ack", "schema_version": _FRAME_SCHEMA_VERSION, "status": "initialized"})
            elif frame_type == "task":
                task = payload.get("task")
                if not isinstance(task, dict):
                    _emit(outfile, _error("invalid_task_frame", "task frame is missing object field `task`"))
                else:
                    try:
                        _emit(outfile, {"type": "result", "schema_version": _FRAME_SCHEMA_VERSION, "result": handle(task)})
                    except OperatorFailure as exc:
                        _emit(outfile, _error("operator_failure", str(exc)))
            elif frame_type == "close":
                _emit(outfile, {"type": "ack", "schema_version": _FRAME_SCHEMA_VERSION, "status": "closed"})
                return
            else:
                _emit(outfile, _error("unsupported_frame", f"unsupported frame type `{frame_type}`"))
    finally:
        close = getattr(handle, "close", None)
        if callable(close):
            close()


def _build_handler() -> NodeHandler:
    """Construct the node handler from the dataset + compiled graph named in the env.

    A ``sample_augmentation`` run pickles the AUGMENTED ``SpectroDataset`` (the synthetic rows are
    stochastic and not reproducible across processes, so re-running augmentation here would diverge);
    ``N4A_DAGML_DATASET_PICKLE`` then points the adapter at that exact materialized dataset so its
    ``mint_identity`` + resolver match the wire ids the DSL/envelope/fold-set were built from. Without
    augmentation the plain path-load is used.

    A **fold-local** augmentation run pickles ``{"dataset": ..., "fold_children": ...}`` instead of a
    bare dataset: ``fold_children`` (``{fold_label: {origin_int: [child_int, ...]}}``) tells the
    resolver which synthetic children belong to which fold's fit-train (a stateful augmenter was fit
    inside each fold's train only, so each fold has different children). Interleaved preprocessing
    also carries ``fold_feature_views`` for fold-specific fitted spectra. A bare-dataset pickle (the
    stateless global slice) carries no fold map — the resolver discovers the dataset-global children.
    """
    import pickle

    from dag_ml import OperatorFailure

    from nirs4all.data.config import DatasetConfigs

    from .identity import mint_identity
    from .node_runner import bind_target_inputs, clear_cv_weight_transfers, run_node
    from .operator_failure import non_finite_predictions
    from .resolver import MaterializationResolver
    from .training_controls import validate_cv_weight_transfer_graph

    fold_children: dict[str, dict[int, list[int]]] | None = None
    fold_feature_views: dict[str, tuple[Any, dict[int, int], set[int]]] | None = None
    pickle_path = os.environ.get("N4A_DAGML_DATASET_PICKLE")
    if pickle_path:
        with open(pickle_path, "rb") as pickle_file:
            payload = pickle.load(pickle_file)  # noqa: S301 - host-written augmented dataset for this run
        if isinstance(payload, dict):
            dataset = payload["dataset"]
            fold_children = payload.get("fold_children")
            fold_feature_views = payload.get("fold_feature_views")
        else:
            dataset = payload
    else:
        dataset = DatasetConfigs(os.environ["N4A_DAGML_DATASET_PATH"]).get_dataset_at(0)
    resolver = MaterializationResolver(dataset, mint_identity(dataset), fold_children, fold_feature_views)
    with open(os.environ["N4A_DAGML_GRAPH_PATH"], encoding="utf-8") as graph_file:
        graph = json.load(graph_file)
    validate_cv_weight_transfer_graph(graph, resolver)
    nodes = {node["id"]: node for node in graph["nodes"]}
    target_inputs = bind_target_inputs(nodes, graph)
    edges = graph.get("edges", [])
    # Optional sample_id -> metadata map: lets a separation-branch model honor its branch_view
    # selector (the runtime delivers the full fold + the selector; the adapter applies it). Absent
    # for non-branch pipelines, where every NodeTask data view carries no branch_view (a no-op).
    sample_metadata = None
    meta_path = os.environ.get("N4A_DAGML_SAMPLE_META_PATH")
    if meta_path:
        with open(meta_path, encoding="utf-8") as metadata_file:
            sample_metadata = json.load(metadata_file)
    store: dict[Any, Any] = {}
    def handle_task(task: dict[str, Any]) -> dict[str, Any]:
        if (os.environ.get("N4A_DAGML_HPO_MODE") == "1"
                and str(task.get("variant_id", "")).startswith("host_hpo:trial:")):
            from .multimodal_tuning import _evaluate_host_task

            result = _evaluate_host_task(
                task, resolver=resolver, nodes=nodes, graph=graph, model_store=store,
                view_store=None, operator_seed=int(os.environ.get("N4A_RANDOM_STATE", "0")),
            )
        else:
            result = run_node(task, resolver, nodes.__getitem__, store, edges, target_inputs(task), sample_metadata,
                              graph_metadata=graph.get("metadata"))
        if (error := non_finite_predictions(task, result)) is not None:  # JSON has no NaN.
            raise OperatorFailure(error)
        capture = os.environ.get("N4A_DAGML_RESULT_CAPTURE")
        if capture and task["phase"] == "FIT_CV":
            key = ("host_hpo_evidence", task["node_plan"]["node_id"], task.get("variant_id") or "base", "FIT_CV", task.get("fold_id"))
            if key in store:
                with open(capture, "a", encoding="utf-8") as stream:
                    _emit(stream, {"type": "nirs4all_cv_search", "schema_version": 1, "search": store[key]})
        _capture_refit_sidecar(result, store, os.environ.get("N4A_DAGML_REFIT_ARTIFACT_DIR"))
        return result

    return _ClosingNodeHandler(handle_task, lambda: clear_cv_weight_transfers(store))


def _capture_refit_sidecar(result: dict[str, Any], store: dict[int, Any], directory: str | None) -> None:
    """Persist the worker's fitted REFIT estimator for host-side archive export."""
    if not directory or not result.get("artifact_handles"):
        return
    from pathlib import Path

    import joblib

    from .in_process_runner import _capture_refit_artifacts, _refit_artifact_path

    for artifact in _capture_refit_artifacts([result], store):
        joblib.dump(artifact, _refit_artifact_path(Path(directory), artifact["artifact_id"]), compress=3)


class _Tee:
    """Write to two text streams (stdout for the coordinator + a robust capture file)."""

    def __init__(self, primary: IO[str], secondary: IO[str]) -> None:
        self._primary = primary
        self._secondary = secondary

    def write(self, text: str) -> int:
        self._secondary.write(text)
        # An unbuffered coordinator can close/kill us as soon as the response
        # is visible. Finish its capture before publishing the response.
        self._secondary.flush()
        return self._primary.write(text)

    def flush(self) -> None:
        self._secondary.flush()
        self._primary.flush()


def main(argv: list[str]) -> int:
    if len(argv) > 1 and argv[1] == "--describe":
        _emit(sys.stdout, describe())
        return 0
    # Seed the worker's FRESH global RNG the SAME way legacy run(random_state=) does, BEFORE any dataset
    # materialization or operator fitting. dag-ml-cli re-execs this adapter in a new python whose global
    # numpy/random state is unseeded, so an UNSEEDED stochastic operator (e.g. RandomForestRegressor())
    # would otherwise ignore run(random_state=) on the subprocess path. `run_via_dagml` forwards the seed
    # via N4A_RANDOM_STATE (inherited through cli_runner's child env); absent it, the global RNG is left
    # alone (an unseeded run, as before).
    seed = os.environ.get("N4A_RANDOM_STATE")
    if seed is not None:
        from nirs4all.pipeline.random_state import init_global_random_state

        init_global_random_state(int(seed))
    capture = os.environ.get("N4A_DAGML_RESULT_CAPTURE")
    handler = _classifying_handler(_build_handler(), capture)
    if capture and "--sidecars-only" not in argv[1:]:
        # CV uses the coordinator's resolved frames. Other commands still
        # capture their responses inside the adapter, avoiding pipe
        # buffering that can split a large result frame across reads.
        with open(capture, "a", encoding="utf-8") as capture_file:
            run_jsonl_loop(sys.stdin, _Tee(sys.stdout, capture_file), handler)
    else:
        run_jsonl_loop(sys.stdin, sys.stdout, handler)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
