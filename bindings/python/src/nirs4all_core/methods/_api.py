"""Methods training and replay. Generic result objects belong to dag_ml."""
from __future__ import annotations

import json
from collections.abc import Mapping
from os import PathLike
from typing import Any

from dag_ml import (
    HostControllerSpecs,
    JsonContract,
    PortablePredictorPackage,
    PortableRefitPackageV3,
    PortableRefitReplayOutcomeV3,
    TrainingReplayOutcome,
    TrainingReplayRequest,
    TrainingRequest,
    TrainingResult,
    _coerce_json,
)

from .. import _native
from .._native import (
    MethodsTerminalPredictionResult,
    n4m_host_controller_specs_json,
    native_fold_hpo_state_from_package_json,
    validate_methods_plan_json,
    validate_native_fold_hpo_state_json,
)

# Re-exported by the lazy methods namespace.
MethodsTerminalPredictionReceipt = _native.MethodsTerminalPredictionReceipt
generated_sample_ids_json = _native.generated_sample_ids_json
n4m_terminal_procedure_refs_json = _native.n4m_terminal_procedure_refs_json
n4m_terminal_procedure_role_refs_json = _native.n4m_terminal_procedure_role_refs_json
explain_pipeline_json = _native.explain_pipeline_json
predict_pipeline_json = _native.predict_pipeline_json
run_cv_refit_methods_in_process = _native.run_cv_refit_methods_in_process
run_numerical_procedure_json = _native.run_numerical_procedure_json
run_pipeline_json = _native.run_pipeline_json
UnsupportedRecipe = _native.UnsupportedRecipe
run_procedure_json = _native.run_procedure_json


_native_methods_pls_role_pipeline_contract_json = _native.methods_pls_role_pipeline_contract_json
_native_inspect_methods_role_pipeline_params_json = _native.inspect_methods_role_pipeline_params_json
_native_configure_methods_runtime = _native.configure_methods_runtime
_native_execute_loaded_methods_portable_refit_replay_v3_json = _native.execute_loaded_methods_portable_refit_replay_v3_json
_native_execute_loaded_methods_predictor_replay_json = _native.execute_loaded_methods_predictor_replay_json
_native_execute_methods_cv_refit_terminal_predict_json = _native.execute_methods_cv_refit_terminal_predict_json
_native_execute_methods_portable_full_refit_json = _native.execute_methods_portable_full_refit_json
_native_execute_methods_training_json = _native.execute_methods_training_json


def validate_plan(plan: Any) -> None:
    """Check generic execution and Methods feasibility before any controller runs."""
    validate_methods_plan_json(_coerce_json(plan))


def configure_methods_runtime(library_path: str | PathLike[str]) -> str:
    """Configure the exact dynamically loaded Methods library for this process.

    This performs no controller registration and never searches a
    sibling checkout or the process ``PATH``.
    """

    return _native_configure_methods_runtime(str(library_path))


class NativeFoldHpoState(JsonContract):
    """Complete native fold-HPO evidence validated without numerical execution.

    Read exported evidence through ``native_fold_hpo_state_from_package``:
    standalone state validation does not attest its containing package.
    """

    @classmethod
    def _validate_json(cls, json_text: str) -> None:
        validate_native_fold_hpo_state_json(json_text)


def native_fold_hpo_state_from_package(package: Any) -> NativeFoldHpoState:
    """Read immutable scope evidence from a natively validated Package V2.

    An invalid package or absent state raises the native contract error.
    This metadata reader has no callbacks and never calls FIT or HPO.
    Resume requires the complete package, not this standalone projection.
    """
    return NativeFoldHpoState(
        native_fold_hpo_state_from_package_json(_coerce_json(package))
    )


def n4m_host_controller_specs(n4m_manifest: Any) -> HostControllerSpecs:
    """Derive one HostControllerSpec per graph role of an n4m method manifest."""
    return HostControllerSpecs(n4m_host_controller_specs_json(_coerce_json(n4m_manifest)))


def execute_methods_training_json(
    request_json: str,
    data_envelopes_json: str,
    relations_json: str,
    training_influence_json: str,
    methods_inputs_json: str,
    methods_library_path: str | PathLike[str],
    outcome_id: str,
    run_id: str,
    bundle_id: str,
    warnings_json: str = "[]",
    diagnostics_json: str = "{}",
) -> TrainingResult:
    """Run the portable Methods lane with no Python operator callback.

    Every executable node must be a native Methods controller: Methods PLS or
    Ridge, or an n4m role estimator controller (``controller:n4m.<role>``).

    ``methods_inputs_json`` is a strict map of host-owned full datasets.  The
    native scheduler selects FIT_CV/REFIT rows by its signed identity views;
    a host cannot choose positional subsets.  ``methods_library_path`` must
    name the exact absolute ``libn4m`` configured for this process.
    """

    return TrainingResult(
        _native_execute_methods_training_json(
            request_json,
            data_envelopes_json,
            relations_json,
            training_influence_json,
            methods_inputs_json,
            str(methods_library_path),
            outcome_id,
            run_id,
            bundle_id,
            warnings_json,
            diagnostics_json,
        )
    )


def execute_methods_training(
    request: Any,
    data_envelopes: Any,
    relations: Any,
    training_influence: Any,
    methods_inputs: Any,
    *,
    methods_library_path: str | PathLike[str],
    outcome_id: str,
    run_id: str,
    bundle_id: str,
    warnings: Any = (),
    diagnostics: Any = None,
) -> TrainingResult:
    """Execute one strictly native Methods training request.

    The graph must contain only native Methods executable nodes (Methods PLS
    or Ridge, or ``controller:n4m.<role>`` estimators). Host-sidecar
    controllers and Python operator fallback are refused before numerical
    execution.
    """

    return execute_methods_training_json(
        _coerce_json(request),
        _coerce_json(data_envelopes),
        _coerce_json(relations),
        _coerce_json(training_influence),
        _coerce_json(methods_inputs),
        methods_library_path,
        outcome_id,
        run_id,
        bundle_id,
        _coerce_json(warnings),
        _coerce_json({} if diagnostics is None else diagnostics),
    )


def execute_methods_cv_refit_terminal_predict_json(
    request_json: str,
    data_envelopes_json: str,
    relations_json: str,
    training_influence_json: str,
    methods_inputs_json: str,
    predict_envelope_json: str,
    predict_input_json: str,
    methods_library_path: str | PathLike[str],
    outcome_id: str,
    run_id: str,
    bundle_id: str,
    package_id: str,
    terminal_selector_json: str,
    warnings_json: str = "[]",
    diagnostics_json: str = "{}",
) -> MethodsTerminalPredictionResult:
    """Run the narrow native PLS CV -> REFIT -> X-only terminal PREDICT lane.

    This low-level entry accepts already serialized strict JSON. It has no
    ``op_callback``/model callback argument. The native preflight rejects
    transforms, generated variants, HPO, calibration, groups, metadata, OOF
    dependencies, non-PLS controllers, non-KFold splits, labels in the
    terminal payload, and unsupported terminal ports before `libn4m` is
    configured or CV begins. Native CV does compute its mandatory internal,
    ephemeral OOF score to select the one refit candidate; this API accepts
    no OOF edge, cache, reduction, or stacking input/output contract.
    The returned result and its ``terminal_receipt`` are frozen native objects;
    ``terminal_prediction`` and ``terminal_receipt.to_dict()`` are ordinary,
    non-attesting snapshots.
    """

    return _native_execute_methods_cv_refit_terminal_predict_json(
        request_json,
        data_envelopes_json,
        relations_json,
        training_influence_json,
        methods_inputs_json,
        predict_envelope_json,
        predict_input_json,
        str(methods_library_path),
        outcome_id,
        run_id,
        bundle_id,
        package_id,
        terminal_selector_json,
        warnings_json,
        diagnostics_json,
    )


def execute_methods_cv_refit_terminal_predict(
    request: Any,
    data_envelopes: Any,
    relations: Any,
    training_influence: Any,
    methods_inputs: Any,
    predict_envelope: Any,
    predict_input: Any,
    *,
    methods_library_path: str | PathLike[str],
    outcome_id: str,
    run_id: str,
    bundle_id: str,
    package_id: str,
    terminal_node_id: str,
    terminal_port: str,
    warnings: Any = (),
    diagnostics: Any = None,
) -> MethodsTerminalPredictionResult:
    """Run strict native PLS CV, one REFIT, and one sealed X-only prediction.

    The accepted model is deliberately bounded to a single raw-array
    ``controller:methods.pls`` node with one numeric target, explicit IDs, an
    explicit no-shuffle KFold, and `refit_one`. ``predict_input`` must contain
    only ``sample_ids``, ``x``, and the one ``target_names`` value; its V2
    inference cohort must independently attest the raw X fingerprint. The
    unavoidable CV score is internal and ephemeral OOF only; caller-visible
    OOF consumption, retention, reduction, and stacking are refused.
    Its authoritative receipt is a frozen native object tied to that exact
    terminal execution; decoded package, prediction, and receipt views do not
    themselves attest anything.
    """

    return execute_methods_cv_refit_terminal_predict_json(
        _coerce_json(request),
        _coerce_json(data_envelopes),
        _coerce_json(relations),
        _coerce_json(training_influence),
        _coerce_json(methods_inputs),
        _coerce_json(predict_envelope),
        _coerce_json(predict_input),
        methods_library_path,
        outcome_id,
        run_id,
        bundle_id,
        package_id,
        _coerce_json(
            {
                "node_id": terminal_node_id,
                "port": terminal_port,
            }
        ),
        _coerce_json(warnings),
        _coerce_json({} if diagnostics is None else diagnostics),
    )


def execute_methods_portable_full_refit_json(
    source_package_json: str,
    target_request_json: str,
    data_envelopes_json: str,
    relations_json: str,
    training_influence_json: str,
    methods_inputs_json: str,
    methods_library_path: str | PathLike[str],
    recipe_id: str,
    package_id: str,
    outcome_id: str,
    run_id: str,
    bundle_id: str,
) -> PortableRefitPackageV3:
    """Run one fresh native Methods full refit and return Package V3.

    The V2 source package contributes only its validated selected recipe. The
    target request, envelopes, relation set, influence manifest, and numeric
    inputs must attest a distinct training cohort. The native scheduler then
    executes only the selected `REFIT` phase and emits a new V3 child; no CV,
    SELECT, source artifact, or host-sidecar is reused.
    """

    return PortableRefitPackageV3(
        _native_execute_methods_portable_full_refit_json(
            source_package_json,
            target_request_json,
            data_envelopes_json,
            relations_json,
            training_influence_json,
            methods_inputs_json,
            str(methods_library_path),
            recipe_id,
            package_id,
            outcome_id,
            run_id,
            bundle_id,
        )
    )


def execute_methods_portable_full_refit(
    source_package: Any,
    target_request: Any,
    data_envelopes: Any,
    relations: Any,
    training_influence: Any,
    methods_inputs: Any,
    *,
    methods_library_path: str | PathLike[str],
    recipe_id: str,
    package_id: str,
    outcome_id: str,
    run_id: str,
    bundle_id: str,
) -> PortableRefitPackageV3:
    """Typed facade for :func:`execute_methods_portable_full_refit_json`."""

    return execute_methods_portable_full_refit_json(
        PortablePredictorPackage(source_package).json(),
        TrainingRequest(target_request).json(),
        _coerce_json(data_envelopes),
        _coerce_json(relations),
        _coerce_json(training_influence),
        _coerce_json(methods_inputs),
        methods_library_path,
        recipe_id,
        package_id,
        outcome_id,
        run_id,
        bundle_id,
    )


def execute_loaded_methods_predictor_replay_json(
    package_json: str,
    request_json: str,
    data_envelopes_json: str,
    methods_inputs_json: str,
    methods_library_path: str | PathLike[str],
    outcome_id: str,
    run_id: str,
    warnings_json: str = "[]",
    diagnostics_json: str = "{}",
) -> TrainingReplayOutcome:
    """Replay a portable Methods Package V2 without Python callbacks or sidecars."""

    return _native_execute_loaded_methods_predictor_replay_json(
        package_json,
        request_json,
        data_envelopes_json,
        methods_inputs_json,
        str(methods_library_path),
        outcome_id,
        run_id,
        warnings_json,
        diagnostics_json,
    )


def replay_loaded_methods_predictor_package(
    package: Any,
    request: Any,
    data_envelopes: Any,
    methods_inputs: Any,
    *,
    methods_library_path: str | PathLike[str],
    outcome_id: str,
    run_id: str,
    warnings: Any = (),
    diagnostics: Any = None,
) -> Any:
    """Typed facade for native Methods PREDICT replay."""

    return TrainingReplayOutcome(
        execute_loaded_methods_predictor_replay_json(
            _coerce_json(package),
            _coerce_json(request),
            _coerce_json(data_envelopes),
            _coerce_json(methods_inputs),
            methods_library_path,
            outcome_id,
            run_id,
            _coerce_json(warnings),
            _coerce_json({} if diagnostics is None else diagnostics),
        )
    )


def execute_loaded_methods_portable_refit_replay_v3_json(
    package_json: str,
    request_json: str,
    data_envelopes_json: str,
    methods_inputs_json: str,
    methods_library_path: str | PathLike[str],
    outcome_id: str,
    run_id: str,
    warnings_json: str = "[]",
    diagnostics_json: str = "{}",
) -> PortableRefitReplayOutcomeV3:
    """Replay a native Methods Package V3 child without callbacks or sidecars."""

    return PortableRefitReplayOutcomeV3(
        _native_execute_loaded_methods_portable_refit_replay_v3_json(
            package_json,
            request_json,
            data_envelopes_json,
            methods_inputs_json,
            str(methods_library_path),
            outcome_id,
            run_id,
            warnings_json,
            diagnostics_json,
        )
    )


def replay_loaded_methods_portable_refit_package_v3(
    package: Any,
    request: Any,
    data_envelopes: Any,
    methods_inputs: Any,
    *,
    methods_library_path: str | PathLike[str],
    outcome_id: str,
    run_id: str,
    warnings: Any = (),
    diagnostics: Any = None,
) -> PortableRefitReplayOutcomeV3:
    """Typed facade for replaying one fresh Package V3 child."""

    return execute_loaded_methods_portable_refit_replay_v3_json(
        PortableRefitPackageV3(package).json(),
        TrainingReplayRequest(request).json(),
        _coerce_json(data_envelopes),
        _coerce_json(methods_inputs),
        methods_library_path,
        outcome_id,
        run_id,
        _coerce_json(warnings),
        _coerce_json({} if diagnostics is None else diagnostics),
    )


def methods_pls_role_pipeline_contract(params: Mapping[str, Any]) -> dict[str, Any]:
    """Compile the explicit closed PLS role profile without accessing data or Methods."""
    return json.loads(_native_methods_pls_role_pipeline_contract_json(_coerce_json(params)))


def inspect_methods_role_pipeline_params(payload_bytes: bytes, methods_library_path: str | PathLike[str]) -> dict[str, Any]:
    """Import closed PLS RAW N4ME states and return native-verified parameters, without fit.

    This does not grant controller trust or validate a surrounding archive;
    callers must use the signed package/container validator first.
    """
    if not isinstance(payload_bytes, bytes):
        raise TypeError("Methods RAW inspection requires bytes")
    return json.loads(_native_inspect_methods_role_pipeline_params_json(payload_bytes, str(methods_library_path)))
