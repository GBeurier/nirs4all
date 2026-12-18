"""Negative protocol tests for the private Methods multimodal JSONL transport."""

import io
import json
from typing import Any
from unittest import mock

import pytest

from nirs4all.pipeline.dagml.methods_process import serve

CID = "controller:methods.python.multimodal"
INIT = {"type": "init", "schema_version": 1, "controller_id": CID,
        "worker_index": 0, "worker_count": 1}
CLOSE = {"type": "close", "schema_version": 1}
SPEC = ["controller_id", "allow_fit", "operator", "artifact", "close"]
P = pytest.param


def _bridge(operation: str, version: object = 1, **fields: object) -> dict[str, Any]:
    task = {"operation": operation, "schema_version": version, **fields}
    return {"type": "portable_artifact", "schema_version": 1, "task": task}


def _export(version: object = 1, **extra: object) -> dict[str, Any]:
    return _bridge("export_artifact_payload", version, artifact_id="a1", **extra)


def _hydrate(payload: object) -> dict[str, Any]:
    return _bridge("hydrate_artifact_payload", request={}, payload=payload)


def _task(phase: str) -> dict[str, Any]:
    task = {"node_id": "n1", "phase": phase}
    return {"type": "task", "schema_version": 1, "task": task}


RELEASE = _bridge("release_hydrated_artifact_payload",
                  handle={"kind": "model", "owner_controller": CID, "handle": "h1"})


def _run(allow_fit: bool, *frames: object) -> tuple[mock.Mock, list[dict[str, Any]]]:
    ctrl = mock.Mock(spec=SPEC, controller_id=CID, allow_fit=allow_fit)
    ctrl.artifact.return_value = [1, 2, 3]
    text = "".join((f if isinstance(f, str) else json.dumps(f)) + "\n" for f in frames)
    out = io.StringIO()
    serve(ctrl, io.StringIO(text), out)
    return ctrl, [json.loads(line) for line in out.getvalue().splitlines()]


@pytest.mark.parametrize(("allow_fit", "frames"), [
    P(True, [_task("FIT_CV")], id="task-before-init"),
    P(True, [{**INIT, "worker_count": 2}], id="multiple-workers"),
    P(False, [INIT, _task("REFIT")], id="replay-refit"),
    P(True, [INIT, INIT], id="duplicate-init"),
    P(True, [{**INIT, "controller_id": "controller:other"}], id="foreign-controller"),
    P(True, [{**INIT, "schema_version": 1.0}], id="float-version"),
    P(True, [{**INIT, "schema_version": True}], id="bool-version"),
    P(True, [INIT, {"type": "close"}], id="missing-version"),
    P(True, [INIT, {**_export(), "schema_version": 2}], id="foreign-frame-version"),
    P(True, [INIT, _export(version=2)], id="foreign-bridge-version"),
    P(True, [INIT, _export(extra=1)], id="unknown-bridge-field"),
    P(True, [INIT, "{not json"], id="invalid-json"),
    P(True, [INIT, _task("PREDICT")], id="training-predict"),
    P(True, [INIT, _hydrate([1])], id="training-hydrate"),
    P(False, [INIT, _task("FIT_CV")], id="replay-fit-cv"),
    P(False, [INIT, _export()], id="replay-export"),
    P(False, [INIT, _hydrate([256])], id="replay-payload-range"),
])
def test_bad_frame_aborts(allow_fit: bool, frames: list[object]) -> None:
    ctrl, out = _run(allow_fit, *frames, _export() if allow_fit else RELEASE, CLOSE)
    assert (out[-1]["type"], out[-1]["schema_version"]) == ("error", 1)
    assert out[-1]["error"]["retryable"] is False
    assert ctrl.mock_calls == [mock.call.close()]


def test_export_dispatches_exactly_once() -> None:
    ctrl, out = _run(True, INIT, _export(), CLOSE)
    message = {"operation": "export", "artifact_id": "a1"}
    assert ctrl.mock_calls == [mock.call.artifact(message), mock.call.close()]
    assert [frame["type"] for frame in out] == ["ack", "portable_artifact", "ack"]
    assert out[1]["result"] == {"operation": "exported_artifact_payload",
                                "schema_version": 1, "payload": [1, 2, 3]}


def test_eof_closes_controller() -> None:
    assert _run(True, INIT)[0].mock_calls == [mock.call.close()]
