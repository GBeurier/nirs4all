"""Public Methods operations over IO dataset packages and named chart sources."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from importlib import import_module
from typing import Any, cast
from uuid import uuid4

from nirs4all.pipeline.dagml.methods_runtime import resolve_methods_library_path
from nirs4all.pipeline.engine import resolve_engine


def _json(value: Any) -> str:
    return json.dumps(value, allow_nan=False, default=lambda item: item.tolist())


def is_catalog_recipe(pipeline: Any) -> bool:
    """Identify a complete Core pipeline or stack request."""
    return isinstance(pipeline, Mapping) and (set(pipeline) == {"stack"} or {"steps", "candidates"} <= pipeline.keys())


def analyze_numerical(source: Mapping[str, Any], operation: Mapping[str, Any], *, sample_ids: list[str], methods_library_path: str | None = None) -> dict[str, Any]:
    """Run a structured numerical procedure on the named observations in order."""
    resolve_engine()
    methods = import_module("nirs4all_core.methods")
    request = {"source": source, "operation": operation, "sample_ids": sample_ids}
    return cast(dict[str, Any], json.loads(methods.run_numerical_procedure_json(_json(request), resolve_methods_library_path(methods_library_path))))


def analyze(source: Mapping[str, Any], operation: Mapping[str, Any], *, methods_library_path: str | None = None) -> dict[str, Any]:
    """Run a named analytical operation and return Core's typed procedure record."""
    methods = import_module("nirs4all_core.methods")

    resolve_engine()
    return cast(dict[str, Any], json.loads(methods.run_procedure_json(_json(source), _json(operation), resolve_methods_library_path(methods_library_path), f"procedure:{uuid4().hex}")))


def procedure_outputs(role: Any, values: Any, *, axis: Any = None, sample_ids: list[str] | None = None,
                      target: Any = None, target_ids: list[str] | None = None) -> dict[str, Any]:
    """Convert host matrices and an explicit native procedure to a Core chart.

    Independent arrays receive disjoint local row identities. A paired domain
    requires explicit identifiers on both sides for alignment in Core.
    """
    import numpy as np

    def source(matrix: Any, ids: list[str] | None, prefix: str) -> dict[str, Any]:
        x = np.asarray(matrix, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError("A procedure source must be a matrix")
        return {"sample_ids": ids if ids is not None else [f"{prefix}{i}" for i in range(len(x))],
                "cols": x.shape[1], "x": x.ravel()}

    data = source(values, sample_ids, "source:")
    if axis is not None:
        data["axis"] = axis
    params = {name: value for name, value in role.get_params(deep=False).items() if value is not None}
    operation = {"method_id": role._method_id, "params": params, "sample_ids": data["sample_ids"]}
    if target is not None:
        paired = params.get("paired", False)
        if paired and (sample_ids is None or target_ids is None):
            raise ValueError("Paired domains require explicit sample IDs")
        operation["target_domain"] = ["paired" if paired else "independent", source(target, target_ids, "target:")]
    (record,) = analyze(data, operation)["procedure_results"]
    return {entry["name"]: float(entry["value"]) if entry["kind"] == "scalar" else entry["values"] for entry in record["outputs"]}


class CatalogResult:
    """A Core pipeline record, including data operations without a predictor."""

    execution_engine = "native"
    execution_lane = "native_methods"

    def __init__(self, record: dict[str, Any], library: str, pipeline: Mapping[str, Any], source_id: str, prediction_names: list[str] | None) -> None:
        self.record = record
        self._library = library
        self._pipeline = copy.deepcopy(pipeline)
        self._source_id = source_id
        self._prediction_names = copy.deepcopy(prediction_names)

    def retrain(self, dataset: Mapping[str, Any], *, operands: Mapping[str, Any] | None = None, name: str = "") -> CatalogResult:
        """Fit the same recipe on new identities without reusing row-bound operands."""
        session = CatalogSession(self._pipeline, methods_library_path=self._library, source_id=self._source_id, name=name)
        return session.run(dataset, operands=operands, prediction_names=self._prediction_names)

    def predict(self, x: Any, *, sample_ids: list[str]) -> dict[str, Any]:
        """Replay the portable refit on an explicitly identified cohort."""
        methods = import_module("nirs4all_core.methods")

        request = {"model": self.record, "x": x, "sample_ids": sample_ids}
        return cast(dict[str, Any], json.loads(methods.predict_pipeline_json(_json(request), self._library, f"predict:{uuid4().hex}")))


class CatalogSession:
    """Execute a Core recipe against IO packages using one Methods runtime."""

    def __init__(self, pipeline: Mapping[str, Any], *, methods_library_path: str | None = None, source_id: str = "spectra", name: str = "") -> None:
        self.pipeline = pipeline
        self.source_id = source_id
        self.name = name
        self.library = resolve_methods_library_path(methods_library_path)
        self.result: CatalogResult | None = None
        self.closed = False

    def run(self, dataset: Mapping[str, Any], *, operands: Mapping[str, Any] | None = None, prediction_names: list[str] | None = None) -> CatalogResult:
        """Fit or analyze the declared training population through Core."""
        methods = import_module("nirs4all_core.methods")

        if self.closed:
            raise ValueError("Catalog session is closed")
        request: dict[str, Any] = {"dataset": dataset}
        if set(self.pipeline) == {"stack"}:
            request.update(self.pipeline)
        else:
            request["pipeline"] = self.pipeline
        if operands is not None:
            request["operands"] = operands
        if prediction_names is not None:
            request["prediction_names"] = prediction_names
        record = methods.run_pipeline_json(_json(request), self.source_id, self.library, self.name or f"pipeline:{uuid4().hex}")
        self.result = CatalogResult(json.loads(record), self.library, self.pipeline, self.source_id, prediction_names)
        return self.result

    def predict(self, x: Any, *, sample_ids: list[str]) -> dict[str, Any]:
        """Replay the most recent predictor without another fit."""
        if self.result is None:
            raise ValueError("No fitted catalog result")
        return self.result.predict(x, sample_ids=sample_ids)

    def retrain(self, dataset: Mapping[str, Any], *, operands: Mapping[str, Any] | None = None) -> CatalogResult:
        """Replace the last fit only when the new campaign completes."""
        if self.result is None:
            raise ValueError("No fitted catalog result")
        self.result = self.result.retrain(dataset, operands=operands, name=self.name)
        return self.result

    def close(self) -> None:
        """Release the session's reference to its last result."""
        self.result = None
        self.closed = True
