"""Use Core's admitted ONNX linear profile with a caller-provided CPU runtime."""

from __future__ import annotations

import json
from types import ModuleType
from typing import TYPE_CHECKING, Any, cast

from ._n4a import _native

if TYPE_CHECKING:
    import numpy as np

__all__ = ["inspect_onnx_linear", "predict_onnx_linear", "write_onnx_linear"]

_CPU_PROVIDER = "CPUExecutionProvider"


def write_onnx_linear(
    graph: bytes,
    *,
    feature_names: list[str],
    target_names: list[str],
    input_representation: str,
    output_representation: str,
) -> bytes:
    """Write an ONNX linear archive with explicitly ordered feature and target names."""
    axes = json.dumps(
        {
            "feature_names": feature_names,
            "target_names": target_names,
            "input_representation": input_representation,
            "output_representation": output_representation,
        }
    )
    return cast(bytes, _native("write_onnx_linear")(graph, axes))


def inspect_onnx_linear(archive: bytes) -> dict[str, Any]:
    """Return Core's verified ONNX linear metadata without loading a runtime."""
    return cast(dict[str, Any], json.loads(_native("inspect_onnx_linear")(archive)))


def _float32_buffer(values: np.ndarray, name: str) -> memoryview:
    import numpy as np

    if not isinstance(values, np.ndarray) or np.ma.isMaskedArray(values):
        raise TypeError(f"{name} must be an unmasked NumPy ndarray")
    if values.dtype != np.dtype(np.float32) or not values.flags.c_contiguous:
        raise ValueError(f"{name} must be C-contiguous with native float32 dtype")
    return memoryview(values)


def predict_onnx_linear(
    archive: bytes,
    values: np.ndarray,
    *,
    feature_names: list[str],
    sample_ids: list[str],
    input_representation: str,
    ort: ModuleType,
) -> dict[str, Any]:
    """Predict point values with the supplied ONNX Runtime module on CPU.

    Core validates the archive, input matrix and sealed output. Keep the
    borrowed input array unchanged until this call returns. The result carries
    the CPU runtime identity along with the array and Core receipt.
    """
    with _float32_buffer(values, "values") as buffer:
        request = json.dumps(
            {
                "feature_names": feature_names,
                "sample_ids": sample_ids,
                "input_representation": input_representation,
                "shape": list(values.shape),
            }
        )
        plan = _native("prepare_onnx_linear")(archive, request, buffer)
        info = json.loads(plan.info())
        if _CPU_PROVIDER not in ort.get_available_providers():
            raise RuntimeError(f"ONNX Runtime does not provide {_CPU_PROVIDER}")
        session = ort.InferenceSession(
            plan.model(),
            providers=[_CPU_PROVIDER],
            enable_fallback=False,
            read_config_from_model=False,
        )
        session.disable_fallback()
        if session.get_providers() != [_CPU_PROVIDER]:
            raise RuntimeError(f"ONNX Runtime did not select only {_CPU_PROVIDER}")

        input_name = info["input_name"]
        output_ports = session.get_outputs()
        if [(port.name, port.type) for port in session.get_inputs()] != [
            (input_name, "tensor(float)")
        ] or [(port.name, port.type) for port in output_ports] != [
            (info["output_name"], "tensor(float)")
        ]:
            raise RuntimeError(
                "ONNX Runtime input or output names and types disagree with Core"
            )
        output_name = output_ports[0].name
        (output,) = session.run([output_name], {input_name: values})
    with _float32_buffer(output, "ONNX Runtime output") as buffer:
        receipt = json.loads(
            plan.seal(output_name, json.dumps(list(output.shape)), buffer)
        )
    return {
        **receipt,
        "values": output,
        "runtime": {"version": ort.__version__, "provider": _CPU_PROVIDER},
    }
