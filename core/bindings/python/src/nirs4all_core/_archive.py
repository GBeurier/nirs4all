"""Closed Methods matrix replay for the benchmarks."""

import json
from pathlib import Path
from typing import Any

from ._n4a import N4aFile, _budget


def predict_methods_archive_v2_matrix(
    path: str | Path | N4aFile,
    sample_ids: list[str],
    x: list[list[float]],
    expected_target_names: list[str],
    *,
    methods_library_path: str | Path,
    methods_library_sha256: str,
    request_id: str,
    outcome_id: str,
    run_id: str,
    warnings: Any = (),
    diagnostics: Any = None,
    entrypoint: str | None = None,
    memory_budget_bytes: int | None = None,
) -> dict[str, Any]:
    """Execute one closed, attested X-only Archive V2 prediction.

    Core derives every DAG-ML replay contract, requires one finalized output
    binding and one external data requirement, checks sample/target order, and
    loads a private snapshot of the exact SHA-256-addressed libn4m after ABI
    2.5 preflight. Python only transports the host matrix and strict JSON
    result; it cannot select a fallback, fit/refit phase or callback.
    """

    from . import _native

    request = {
        "sample_ids": sample_ids,
        "x": x,
        "expected_target_names": expected_target_names,
        "methods_library_path": str(Path(methods_library_path)),
        "methods_library_sha256": methods_library_sha256,
        "request_id": request_id,
        "outcome_id": outcome_id,
        "run_id": run_id,
        "warnings": warnings,
        "diagnostics": {} if diagnostics is None else diagnostics,
    }
    try:
        text = json.dumps(request, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise TypeError("Archive V2 matrix prediction request must be JSON-compatible") from error
    payload = _native.predict_methods_archive_v2_matrix_json(
        path, text, entrypoint=entrypoint, memory_budget_bytes=_budget(memory_budget_bytes)
    )
    return json.loads(payload)
