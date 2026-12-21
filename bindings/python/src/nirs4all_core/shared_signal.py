"""Publish and map one sealed dense f64 signal on little-endian Linux."""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


@dataclass(frozen=True)
class PublishedSignal:
    """A publisher-owned descriptor and its opaque transport record."""

    fd: int
    descriptor: str


def _native_transport() -> ModuleType:
    if sys.platform != "linux" or sys.byteorder != "little":
        raise RuntimeError("Sealed signal transport requires little-endian Linux")
    try:
        from . import _native
    except ImportError as error:
        raise RuntimeError("Sealed signal transport requires the Core native extension") from error
    if not hasattr(_native, "publish_sealed_signal") or not hasattr(_native, "open_sealed_signal"):
        raise RuntimeError("Sealed signal transport is unavailable in this Core native extension")
    return _native


def _ordered_axes(
    sample_ids: Sequence[str], wavelengths: Sequence[float],
) -> tuple[tuple[str, ...], tuple[float, ...]]:
    if isinstance(sample_ids, (str, bytes)) or isinstance(wavelengths, (str, bytes)):
        raise TypeError("Sealed signals require ordered sequences of sample IDs and wavelengths")
    return tuple(sample_ids), tuple(wavelengths)


@contextmanager
def publish_signal(
    values: np.ndarray,
    *,
    source_id: str,
    sample_ids: Sequence[str],
    wavelengths: Sequence[float],
) -> Iterator[PublishedSignal]:
    """Publish a sample-major f64 matrix with wavelengths in nanometres.

    The native publisher fills the sealed file from the input buffer. Keep
    the input unchanged during publication. Pass the yielded fd to authorized
    workers under the same descriptor number and keep this context open until
    each consumer has mapped it. The context owns and closes the fd.
    """
    native = _native_transport()
    import numpy as np

    ids, coordinates = _ordered_axes(sample_ids, wavelengths)
    if not isinstance(values, np.ndarray) or np.ma.isMaskedArray(values):
        raise ValueError("Sealed signal values must be an unmasked NumPy array")
    array = np.asarray(values)
    if array.dtype != np.dtype("<f8") or not array.dtype.isnative:
        raise ValueError("Sealed signal values must have native little-endian float64 dtype")
    if array.shape != (len(ids), len(coordinates)) or not array.size:
        raise ValueError("Sealed signal shape must match the non-empty sample and wavelength axes")
    if not array.flags.c_contiguous or not array.flags.aligned:
        raise ValueError("Sealed signal values must be C-contiguous and aligned")
    with memoryview(array).cast("B") as buffer:
        fd, descriptor = native.publish_sealed_signal(buffer, source_id, ids, coordinates)
    try:
        yield PublishedSignal(fd, descriptor)
    finally:
        os.close(fd)


def map_signal(
    descriptor: str,
    *,
    source_id: str,
    sample_ids: Sequence[str],
    wavelengths: Sequence[float],
) -> np.ndarray:
    """Map a verified signal without copying and retain its read-only backing.

    The caller owns any inherited descriptor. The returned array retains its
    mapping independently and remains readable after that descriptor closes.
    """
    native = _native_transport()
    import numpy as np

    ids, coordinates = _ordered_axes(sample_ids, wavelengths)
    mapping = native.open_sealed_signal(descriptor, source_id, ids, coordinates)
    return np.frombuffer(mapping, dtype="<f8").reshape(len(ids), len(coordinates))
