"""Run an analysis of n4m on matrices with Core, such as the distances between two sets of spectra."""

from __future__ import annotations

import json
import os
from typing import Any
from uuid import uuid4

import n4m
import numpy as np


def procedure_outputs(role: Any, values: Any, *, axis: Any = None, target: Any = None) -> dict[str, Any]:
    """The named results of `role`, an object of `n4m.roles` with its parameters.

    Args:
        role: The analysis.
        values: One row for each sample.
        axis: The position of each column, such as its wavelength.
        target: The second matrix of an analysis that compares two sets of samples.
    """
    from nirs4all_core.methods import run_procedure_json

    data = _source(values, "source")
    if axis is not None:
        data["axis"] = axis
    params = {name: value for name, value in role.get_params(deep=False).items() if value is not None}
    operation = {"method_id": role._method_id, "params": params, "sample_ids": data["sample_ids"]}
    if target is not None:
        operation["target_domain"] = ["independent", _source(target, "target")]
    library = os.environ.get("N4M_LIBRARY_PATH") or str(n4m.library_path())
    answer = json.loads(run_procedure_json(_json(data), _json(operation), library, f"procedure:{uuid4().hex}"))
    (record,) = answer["procedure_results"]
    return {entry["name"]: float(entry["value"]) if entry["kind"] == "scalar" else entry["values"] for entry in record["outputs"]}


def _source(values: Any, name: str) -> dict[str, Any]:
    x = np.asarray(values, dtype=float)
    if x.ndim != 2:
        raise ValueError("an analysis reads a matrix with one row for each sample")
    if not np.isfinite(x).all():
        raise ValueError("an analysis reads finite numbers, and the matrix has missing or infinite cells")
    return {"sample_ids": [f"{name}:{row}" for row in range(len(x))], "cols": x.shape[1], "x": x.ravel()}


def _json(value: Any) -> str:
    return json.dumps(value, allow_nan=False, default=lambda item: item.tolist())
