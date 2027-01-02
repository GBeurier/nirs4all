"""Compiled support for nirs4all and archive access for its products."""

__version__ = "0.11.3"

from ._n4a import open_n4a_file, write_n4a_container, write_n4a_file
from ._onnx_neural import inspect_onnx_neural, predict_onnx_neural, write_onnx_neural

__all__ = [
    "inspect_onnx_neural",
    "open_n4a_file",
    "predict_onnx_neural",
    "write_n4a_container",
    "write_n4a_file",
    "write_onnx_neural",
]
