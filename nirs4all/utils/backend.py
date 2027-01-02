"""Which libraries of networks are installed, without importing them."""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from contextlib import suppress
from functools import cache
from typing import Any, TypeVar, cast

F = TypeVar("F", bound=Callable)
_LIBRARIES = ("torch", "tensorflow", "jax")


def framework(framework_name: str) -> Callable[[F], F]:
    """Mark a function that builds a network with its library, so that a run can take the function as a model.

    Args:
        framework_name: `"pytorch"`, `"tensorflow"` or `"jax"`.

    Example:
        >>> @framework("tensorflow")
        ... def build_cnn(input_shape, params):
        ...     ...
    """

    def mark(function: F) -> F:
        cast(Any, function).framework = framework_name
        return function

    return mark


def is_available(backend: str) -> bool:
    """Whether a library is installed, such as `"torch"` or `"xgboost"`. `"PyTorch"` is `"torch"`, and `"NumPy"` is `"numpy"`."""
    names = (backend, backend.lower().replace("pytorch", "torch"))
    return any(importlib.util.find_spec(name) is not None for name in names)


def is_tensorflow_available() -> bool:
    """Whether TensorFlow is installed."""
    return is_available("tensorflow")


def is_gpu_available(backend: str | None = None) -> bool:
    """Whether a library of networks finds a GPU. This imports the library.

    Args:
        backend: `"torch"`, `"tensorflow"` or `"jax"`. By default, any of them.
    """
    if backend is None:
        return any(map(_finds_gpu, _LIBRARIES))
    return _finds_gpu("torch" if backend == "pytorch" else backend)


def load_tensorflow() -> Any:
    """Import TensorFlow after Triton. `torch` loads Triton later, and the process crashes when TensorFlow came first."""
    with suppress(ImportError):
        import triton  # noqa: F401
    import tensorflow

    return tensorflow


@cache
def _finds_gpu(library: str) -> bool:
    if not is_available(library):
        return False
    if library == "torch":
        import torch

        return bool(torch.cuda.is_available())
    if library == "tensorflow":
        return bool(load_tensorflow().config.list_physical_devices("GPU"))
    if library == "jax":
        import jax

        return bool(jax.default_backend() == "gpu")
    raise ValueError(f"{library!r} is not one of {', '.join(_LIBRARIES)}")
