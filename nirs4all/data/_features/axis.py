"""Interpret recorded feature coordinates without inventing units."""

from __future__ import annotations

from typing import Any

import numpy as np

_AXIS_KINDS = {"nm": "wavelength", "cm-1": "wavenumber"}


def feature_index_axis(n_features: int) -> dict[str, Any]:
    """Return the axis of features without a recorded physical coordinate."""
    return {"values": [float(index) for index in range(n_features)], "unit": None, "kind": "feature_index"}


def recorded_axis(dataset: Any, n_features: int) -> dict[str, Any]:
    """Return the recorded spectral axis of a single-source dataset.

    Args:
        dataset: Materialized dataset with recorded feature metadata.
        n_features: Number of raw input columns.

    Returns:
        A wavelength (``nm``) or wavenumber (``cm-1``) axis when the dataset has
        one source with numeric headers in that explicitly declared unit, otherwise a
        ``feature_index`` axis with a null unit.
    """
    # header_unit() falls back to cm-1 when no unit was declared; never report that default.
    if getattr(dataset, "n_sources", None) != 1 or dataset.headers(0) is None or not dataset.header_unit_recorded(0):
        return feature_index_axis(n_features)
    unit = dataset.header_unit(0)
    if unit not in _AXIS_KINDS:
        return feature_index_axis(n_features)
    try:
        values = np.asarray(dataset.float_headers(0), dtype=np.float64)
    except ValueError:
        # Non-numeric headers carry names, not coordinates.
        return feature_index_axis(n_features)
    if values.shape != (n_features,) or not np.isfinite(values).all():
        return feature_index_axis(n_features)
    return {"values": values.tolist(), "unit": unit, "kind": _AXIS_KINDS[unit]}
