"""Run an analysis of n4m on matrices with Core, such as the distances between two sets of spectra."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from typing import Any
from uuid import uuid4

import n4m
import numpy as np


def procedure_outputs(
    role: Any, values: Any, *, axis: Any = None, sample_ids: Sequence[str] | None = None, target: Any = None, target_ids: Sequence[str] | None = None
) -> dict[str, Any]:
    """The named results of `role`, an object of `n4m.roles` with its parameters.

    Args:
        role: The analysis.
        values: One row for each sample.
        axis: The position of each column, such as its wavelength.
        sample_ids: The name of the sample of each row of ``values``.
        target: The second matrix of an analysis that compares two sets of samples.
        target_ids: The name of the sample of each row of ``target``. An analysis with ``paired=True`` compares the
            rows of the same sample, in any order, and needs both lists.
    """
    from nirs4all_core._native import run_procedure_json

    data = _source(values, "source", sample_ids)
    if axis is not None:
        data["axis"] = axis
    params = {name: value for name, value in role.get_params(deep=False).items() if value is not None}
    operation = {"method_id": role._method_id, "params": params, "sample_ids": data["sample_ids"]}
    if target is not None:
        paired = bool(params.get("paired"))
        if paired and (sample_ids is None or target_ids is None):
            raise ValueError("paired samples need `sample_ids` and `target_ids`")
        operation["target_domain"] = ["paired" if paired else "independent", _source(target, "target", target_ids)]
    library = os.environ.get("N4M_LIBRARY_PATH") or str(n4m.library_path())
    answer = json.loads(run_procedure_json(_json(data), _json(operation), library, f"procedure:{uuid4().hex}"))
    (record,) = answer["procedure_results"]
    return {entry["name"]: float(entry["value"]) if entry["kind"] == "scalar" else entry["values"] for entry in record["outputs"]}


def _source(values: Any, name: str, ids: Sequence[str] | None) -> dict[str, Any]:
    x = np.asarray(values, dtype=float)
    if x.ndim != 2:
        raise ValueError("an analysis reads a matrix with one row for each sample")
    if not np.isfinite(x).all():
        raise ValueError("an analysis reads finite numbers, and the matrix has missing or infinite cells")
    names = [f"{name}:{row}" for row in range(len(x))] if ids is None else list(ids)
    return {"sample_ids": names, "cols": x.shape[1], "x": x.ravel()}


def _json(value: Any) -> str:
    return json.dumps(value, allow_nan=False, default=lambda item: item.tolist())
