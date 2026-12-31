"""Portable, prediction-only neural regression pipelines."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any


def write_onnx_neural(
    graph: bytes,
    *,
    feature_names: Sequence[str],
    target_names: Sequence[str],
    input_representation: str,
    output_representation: str,
) -> bytes:
    """Bind the complete fitted ONNX graph to its physical input and output axes."""
    from . import _native

    axes = json.dumps(
        {
            "feature_names": feature_names,
            "target_names": target_names,
            "input_representation": input_representation,
            "output_representation": output_representation,
        }
    )
    return _native.write_onnx_neural(graph, axes)


def inspect_onnx_neural(archive: bytes) -> dict[str, Any]:
    """Verify a neural archive and describe its axes without loading ONNX Runtime."""
    from . import _native

    return _native.inspect_onnx_neural(archive)


def predict_onnx_neural(
    archive: bytes,
    values: Any,
    *,
    sample_ids: Sequence[str],
    feature_names: Sequence[str],
    input_representation: str,
) -> dict[str, Any]:
    """Run a named dense batch on CPU and return the matrix and its verified axes."""
    import numpy as np

    from . import _native

    values = np.asarray(values)
    if values.ndim != 2 or values.dtype.kind not in "iuf":
        raise ValueError("expected a real, two-dimensional numeric matrix")
    # Preserve the raw measurements until the admitted graph declares its port.
    batch = np.ascontiguousarray(values, dtype=np.float64)
    request = json.dumps(
        {
            "sample_ids": sample_ids,
            "feature_names": feature_names,
            "input_representation": input_representation,
            "shape": batch.shape,
        }
    )
    plan = _native.prepare_onnx_neural(archive, request, batch)
    info = plan.info
    if info["input_dtype"] == "float32":
        batch = batch.astype(np.float32)

    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        plan.model, sess_options=options, providers=["CPUExecutionProvider"]
    )
    name = info["output_name"]
    (result,) = session.run([name], {info["input_name"]: batch})
    receipt = plan.seal(name, result)
    return dict(
        receipt, profile=info["profile"], values=result, runtime=ort.__version__
    )
