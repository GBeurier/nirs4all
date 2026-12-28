"""Export a fitted linear model through Core."""

import json


def write_onnx_linear(
    graph: bytes,
    *,
    feature_names: list[str],
    target_names: list[str],
    input_representation: str,
    output_representation: str,
) -> bytes:
    """Write an ONNX linear archive with explicitly ordered feature and target names."""
    from . import _native

    axes = json.dumps(
        {
            "feature_names": feature_names,
            "target_names": target_names,
            "input_representation": input_representation,
            "output_representation": output_representation,
        }
    )
    return _native.write_onnx_linear(graph, axes)
