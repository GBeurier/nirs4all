"""Owner diagnostics over aligned arrays. Imports are lazy for inspection-only installs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def _array(values: Any) -> Any:
    import numpy as np

    if isinstance(values, bool):
        return int(values)
    if isinstance(values, np.floating):
        values = float(values)
    if isinstance(values, float) and not np.isfinite(values):
        return None
    if isinstance(values, (bytes, np.bytes_)):
        raise ValueError("Class labels must be integers or strings")
    if isinstance(values, np.generic):
        return _array(values.item())
    if isinstance(values, np.ndarray):
        if np.ma.isMaskedArray(values) and np.ma.is_masked(values):
            raise ValueError("Arrays must be aligned on observed rows before scoring")
        return _array(values.tolist())
    if isinstance(values, (list, tuple)):
        return [_array(v) for v in values]
    if hasattr(values, "to_numpy"):
        return _array(values.to_numpy())
    return values


def diagnostics(request: Mapping[str, Any]) -> dict[str, Any]:
    """Score observations and predictions or the supplied folds."""
    from ._native_pipeline import _invoke, _library
    from ._run_result import _numbers

    return _numbers(_invoke(None, "diagnostics", {name: _array(value) for name, value in request.items()}, methods_library=_library(None)))
