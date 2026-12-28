"""Methods procedures and operator descriptions."""
from __future__ import annotations

import json
from collections.abc import Mapping
from os import PathLike
from typing import Any

from dag_ml import HostControllerSpecs, _coerce_json

from .. import _native

UnsupportedRecipe = _native.UnsupportedRecipe
explain_pipeline_json = _native.explain_pipeline_json
generated_sample_ids_json = _native.generated_sample_ids_json
n4m_host_controller_specs_json = _native.n4m_host_controller_specs_json
n4m_terminal_procedure_refs_json = _native.n4m_terminal_procedure_refs_json
n4m_terminal_procedure_role_refs_json = _native.n4m_terminal_procedure_role_refs_json
predict_pipeline_json = _native.predict_pipeline_json
run_numerical_procedure_json = _native.run_numerical_procedure_json
run_pipeline_json = _native.run_pipeline_json
run_procedure_json = _native.run_procedure_json


def n4m_host_controller_specs(n4m_manifest: Any) -> HostControllerSpecs:
    """Derive one HostControllerSpec per graph role of an n4m method manifest."""
    return HostControllerSpecs(n4m_host_controller_specs_json(_coerce_json(n4m_manifest)))


def methods_pls_role_pipeline_contract(params: Mapping[str, Any]) -> dict[str, Any]:
    """Compile the explicit closed PLS role profile without accessing data or Methods."""
    return json.loads(_native.methods_pls_role_pipeline_contract_json(_coerce_json(params)))


def inspect_methods_role_pipeline_params(payload_bytes: bytes, methods_library_path: str | PathLike[str]) -> dict[str, Any]:
    """Import closed PLS RAW N4ME states and return native-verified parameters, without fit.

    This does not grant controller trust or validate a surrounding archive;
    callers must use the signed package/container validator first.
    """
    if not isinstance(payload_bytes, bytes):
        raise TypeError("Methods RAW inspection requires bytes")
    return json.loads(_native.inspect_methods_role_pipeline_params_json(payload_bytes, str(methods_library_path)))
