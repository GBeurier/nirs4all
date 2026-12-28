"""Compiled support for nirs4all and archive access for its products."""

__version__ = "0.11.0"

from ._archive import predict_methods_archive_v2_matrix
from ._n4a import (
    inspect_n4a_bytes,
    open_n4a_file,
    predict_n4a_native,
    produce_n4a_native,
    write_n4a_container,
    write_n4a_file,
)

__all__ = [
    "inspect_n4a_bytes",
    "open_n4a_file",
    "predict_methods_archive_v2_matrix",
    "predict_n4a_native",
    "produce_n4a_native",
    "write_n4a_container",
    "write_n4a_file",
]
