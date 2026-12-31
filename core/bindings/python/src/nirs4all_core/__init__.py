"""Compiled support for nirs4all and archive access for its products."""

__version__ = "0.11.2"

from ._archive import predict_methods_archive_v2_matrix
from ._n4a import (
    inspect_n4a_bytes,
    open_n4a_file,
    predict_n4a_native,
    produce_n4a_native,
    write_n4a_container,
    write_n4a_file,
)
from ._onnx_neural import inspect_onnx_neural, predict_onnx_neural, write_onnx_neural

__all__ = [
    "inspect_n4a_bytes",
    "inspect_onnx_neural",
    "open_n4a_file",
    "predict_methods_archive_v2_matrix",
    "predict_n4a_native",
    "predict_onnx_neural",
    "produce_n4a_native",
    "write_n4a_container",
    "write_n4a_file",
    "write_onnx_neural",
]
