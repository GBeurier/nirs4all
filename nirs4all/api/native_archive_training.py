"""Callback-free Methods training that closes directly into Core Archive V2.

This module accepts explicit raw arrays, one KFold-like splitter and one sklearn
``PLSRegression`` declaration. The explicit PLS RolePipeline profile also runs
independent native searches within the declared outer folds and at final REFIT.
Single- and multi-target regression are supported when target identities are
explicit.
DAG-ML owns scheduling and archive-member assembly, Methods owns fit/predict and
portable RAW bytes, and Core alone writes and validates the ``.n4a`` container.
"""

from __future__ import annotations

import copy
import importlib
import json
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from nirs4all.pipeline.dagml.core_archive_replay import _resolve_methods_library_path
from nirs4all.pipeline.dagml.fit_identity import normalize_fit_identity
from nirs4all.pipeline.dagml.host_container import replace_file
from nirs4all.pipeline.dagml.raw_training_lowerer import lower_raw_array_training_contracts
from nirs4all.pipeline.dagml.result import _scores_to_run_result

from .result import RunResult


class NativeArchiveTrainingError(RuntimeError):
    """The installed native stack cannot produce a portable Archive V2."""


class NativeMethodsHpoCapabilityError(NativeArchiveTrainingError, ValueError):
    """The public HPO request exceeds the selected portable Methods slice."""


@dataclass(frozen=True)
class _PortableMethodsHpo:
    """Closed public projection onto DAG-ML's controller-owned Methods HPO."""

    trials: int
    seed: int
    low: int
    high: int
    step: int
    sampler: str
    pruner: str
    n_startup_trials: int
    resume_package_json: str | None


class NativeMethodsArchiveRunResult(RunResult):
    """A normal score projection retaining only portable Methods contracts."""

    def __init__(
        self,
        projected: RunResult,
        *,
        dag_ml: Any,
        core: Any,
        training_result: Any,
        outcome: Mapping[str, Any],
        package: Mapping[str, Any],
        outcome_contract: Any,
        package_contract: Any,
        package_json: str,
        archive_id: str,
        methods_library_path: str,
        pipeline: list[Any],
    ) -> None:
        super().__init__(
            predictions=projected.predictions,
            per_dataset={dataset_name: {**info, "engine": "native", "execution_lane": "native_methods"} for dataset_name, info in projected.per_dataset.items()},
        )
        self._dagml_score_set = dict(outcome["score_set"])
        self._native_dag_ml = dag_ml
        self._native_core = core
        self._native_training_result = training_result
        self._native_outcome = dict(outcome)
        self._native_package = dict(package)
        self._native_outcome_contract = outcome_contract
        self._native_package_contract = package_contract
        self._native_package_json = package_json
        self._native_archive_id = archive_id
        self._methods_library_path = methods_library_path
        self._native_pipeline = list(pipeline)
        self._native_archive_reference: dict[str, str] | None = None
        self._native_export_validation: tuple[Path, Any] | None = None

    @property
    def native_archive_reference(self) -> dict[str, str] | None:
        """Return the Core-issued id/checksum of the last successful save."""

        if self._native_archive_reference is None:
            return None
        return dict(self._native_archive_reference)

    @property
    def native_execution_is_live(self) -> bool:
        """Whether the native training resources have not yet been detached."""

        return bool(getattr(self._native_training_result, "is_attached", False))

    @property
    def tuning_best_params(self) -> dict[str, Any]:
        """Return the DAG-selected native Methods parameters without Python HPO."""

        fold_state = self._fold_hpo_state()
        if fold_state is not None:
            winner = fold_state["refit_scope"].get("winner_params")
            operation = fold_state.get("base_plan", {}).get("campaign", {}).get("metadata", {}).get("native_hpo_operation", {})
            paths = operation.get("parameter_paths")
            if (
                not isinstance(winner, Mapping) or not isinstance(paths, Mapping) or not winner or set(winner) != set(paths)
                or any(name != path for name, path in paths.items())
                or set(winner) - {"n_components", "scale"}
                or ("scale" in winner and type(winner["scale"]) is not bool)
                or ("n_components" in winner and (type(winner["n_components"]) is not int or not 1 <= winner["n_components"] <= 3))
            ):
                raise NativeArchiveTrainingError("native fold HPO outcome omitted typed REFIT winner parameters")
            return {f"model.{name}": value for name, value in winner.items()}
        state = self._native_outcome.get("native_hpo_resume_state")
        if not isinstance(state, Mapping):
            fallback: dict[str, Any] = super().tuning_best_params
            return fallback
        incumbent = state.get("incumbent")
        terminals = state.get("terminal_trials")
        if not isinstance(incumbent, Mapping) or not isinstance(terminals, Sequence):
            raise NativeArchiveTrainingError("native Methods HPO outcome omitted incumbent evidence")
        trial_id = incumbent.get("trial_id")
        plan = self._native_outcome.get("effective_plan", {})
        campaign = plan.get("campaign", {}) if isinstance(plan, Mapping) else {}
        metadata = campaign.get("metadata", {}) if isinstance(campaign, Mapping) else {}
        operation = metadata.get("native_hpo_operation", {}) if isinstance(metadata, Mapping) else {}
        phase_search = isinstance(operation, Mapping) and operation.get("schema_version") == 2
        selected_variant = self._native_outcome.get("selected_variant_id")
        for terminal in terminals:
            if not isinstance(terminal, Mapping) or not isinstance(terminal.get("trial"), Mapping):
                continue
            trial = terminal["trial"]
            if phase_search:
                if not isinstance(selected_variant, str) or not selected_variant or terminal.get("variant_id") != selected_variant:
                    continue
            elif trial.get("id") != trial_id:
                continue
            parameters = trial.get("parameters")
            if phase_search and isinstance(operation, Mapping):
                from nirs4all.pipeline.dagml.native_pls_phase_controls import NATIVE_PLS_PHASE_PROFILE

                paths = operation.get("parameter_paths")
                if (
                    operation.get("native_profile") != NATIVE_PLS_PHASE_PROFILE
                    or not isinstance(paths, Mapping) or not paths or set(paths) - {"n_components", "scale"}
                    or any(name != path for name, path in paths.items())
                    or not isinstance(parameters, Mapping) or set(parameters) != set(paths)
                ):
                    break
                projected: dict[str, Any] = {}
                for name, parameter in parameters.items():
                    if not isinstance(parameter, Mapping) or parameter.get("active") is not True:
                        break
                    value = parameter.get("value")
                    if name == "n_components" and parameter.get("integer") is True:
                        if isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value) and float(value).is_integer() and 1 <= value <= 3:
                            projected["model.n_components"] = int(value)
                            continue
                    elif name == "scale" and parameter.get("native_kind") == "categorical" and parameter.get("category_type") == "boolean":
                        index = parameter.get("category_index")
                        if type(index) is int and index in (0, 1):
                            projected["model.scale"] = index == 1
                            continue
                    break
                else:
                    return projected
                break
            if not isinstance(parameters, Mapping) or set(parameters) != {"n_components"}:
                break
            parameter = parameters["n_components"]
            if not isinstance(parameter, Mapping):
                break
            value = parameter.get("value")
            if isinstance(value, (int, float)) and not isinstance(value, bool) and float(value).is_integer():
                return {"model.n_components": int(value)}
            break
        raise NativeArchiveTrainingError("native Methods HPO outcome cannot identify its incumbent parameters")

    @property
    def tuning_best_value(self) -> float | None:
        """Return native HPO's best score; fold mode reports REFIT inner OOF."""

        fold_state = self._fold_hpo_state()
        state = fold_state["refit_scope"].get("resume_state") if fold_state is not None else self._native_outcome.get("native_hpo_resume_state")
        if not isinstance(state, Mapping):
            fallback: float | None = super().tuning_best_value
            return fallback
        incumbent = state.get("incumbent")
        score = incumbent.get("score") if isinstance(incumbent, Mapping) else None
        if not isinstance(score, (int, float)) or isinstance(score, bool) or not np.isfinite(score):
            raise NativeArchiveTrainingError("native Methods HPO outcome omitted a finite incumbent score")
        return float(score)

    def _fold_hpo_state(self) -> Mapping[str, Any] | None:
        """Read the separate native ledger without conflating campaign HPO."""

        from nirs4all.pipeline.dagml.native_pls_phase_controls import NATIVE_PLS_PHASE_PROFILE

        state = self._native_outcome.get("native_fold_hpo_state")
        if state is None:
            return None
        base = state.get("base_plan") if isinstance(state, Mapping) else None
        campaign = base.get("campaign") if isinstance(base, Mapping) else None
        metadata = campaign.get("metadata") if isinstance(campaign, Mapping) else None
        operation = metadata.get("native_hpo_operation") if isinstance(metadata, Mapping) else None
        if (
            not isinstance(state, Mapping) or state.get("schema_version") != 1
            or not isinstance(state.get("refit_scope"), Mapping)
            or not isinstance(state.get("outer_scopes"), list) or not state["outer_scopes"]
            or self._native_outcome.get("native_hpo_resume_state") is not None
            or state.get("selected_variant_id") != self._native_outcome.get("selected_variant_id")
            or not isinstance(state["refit_scope"].get("resume_state"), Mapping)
            or not isinstance(operation, Mapping) or operation.get("schema_version") != 3 or operation.get("scope") != "fold"
            or operation.get("native_profile") != NATIVE_PLS_PHASE_PROFILE
        ):
            raise NativeArchiveTrainingError("native fold HPO outcome omitted its separate scoped study ledger")
        return state

    @property
    def tuning_scope_results(self) -> dict[str, Any]:
        """Return outer/REFIT native study evidence as an independent snapshot.

        Empty for campaign HPO. The REFIT inner score differs from the public
        outer-CV score; effective saved parameters can include refit overrides.
        """

        state = self._fold_hpo_state()
        if state is None:
            return {}
        return copy.deepcopy({"outer_scopes": state["outer_scopes"], "refit_scope": state["refit_scope"]})

    @property
    def tuning_resume_package(self) -> dict[str, Any] | None:
        """Return the immutable Package V2 snapshot accepted for HPO resume."""

        execution_bundle = self._native_package.get("execution_bundle")
        if not isinstance(execution_bundle, Mapping) or not any(
            isinstance(execution_bundle.get(name), Mapping) for name in ("native_hpo_resume_state", "native_fold_hpo_state")
        ):
            return None
        package = json.loads(self._native_package_json)
        if not isinstance(package, dict):
            raise NativeArchiveTrainingError("native HPO Package V2 snapshot is not an object")
        return package

    def export(
        self,
        output_path: str | Path,
        format: str = "n4a",
        source: dict[str, Any] | None = None,
        chain_id: str | None = None,
        *,
        compatibility: str | None = None,
    ) -> Path:
        """Write the captured Package V2/N4MM as a native-package Core container without refitting or host models."""

        if format != "n4a":
            raise ValueError("native Methods export supports only format='n4a' (Core native Package V2 container)")
        if source is not None or chain_id is not None or compatibility is not None:
            raise NotImplementedError("native Methods Archive V2 export rejects legacy selectors and compatibility refits")
        path = Path(output_path)
        if path.suffix.lower() != ".n4a":
            raise ValueError("native Methods export requires a .n4a path")
        try:
            from nirs4all.pipeline.dagml.core_archive_replay import validate_core_methods_archive_v2
            from nirs4all.pipeline.dagml.native_archive_replay import contract_bytes, write_methods_archive_v2

            path.parent.mkdir(parents=True, exist_ok=True)
            # Core validates the container and its selected native closure; Python
            # validates replay against the selected runtime before exposing the
            # destination. In particular failed HPO provenance must not replace an
            # existing good archive. Core never replaces, so the candidate is staged
            # at a new path and this export replaces the destination atomically.
            with tempfile.TemporaryDirectory(prefix=".n4a-publish-", dir=path.parent) as staging:
                candidate = Path(staging) / path.name
                reference = write_methods_archive_v2(
                    candidate,
                    archive_id=self._native_archive_id,
                    outcome=contract_bytes(self._native_outcome_contract, "TrainingOutcome"),
                    package=self._native_package_json.encode("utf-8"),
                )
                archive_id = reference["archive_id"]
                archive_sha256 = reference["archive_sha256"]
                validation = validate_core_methods_archive_v2(candidate, methods_library_path=self._methods_library_path)
                replace_file(candidate, path)
        except Exception as error:
            raise NativeArchiveTrainingError("DAG-ML/Core refused native Package V2 publication") from error
        self._native_archive_reference = {
            "archive_id": archive_id,
            "archive_sha256": archive_sha256,
        }
        self._native_export_validation = (path, validation)
        return path

    def close(self) -> None:
        """Release native handles while retaining immutable package/archive bytes."""

        if getattr(self._native_training_result, "is_attached", False):
            detach = getattr(self._native_training_result, "detach", None)
            if callable(detach):
                detach()


def run_native_methods_archive(
    pipeline: Any,
    dataset: Any,
    *,
    name: str = "",
    verbose: int = 1,
    save_artifacts: bool = True,
    save_charts: bool = False,
    plots_visible: bool = False,
    random_state: int | None = None,
    refit: Any = True,
    cache: Any = None,
    project: str | None = None,
    report_naming: str = "nirs",
    results_path: Any = None,
    session: Any = None,
    runner_kwargs: Mapping[str, Any] | None = None,
    native_profile: str | None = None,
) -> NativeMethodsArchiveRunResult:
    """Run the frozen portable Methods subset without ``PipelineRunner``."""

    if not isinstance(pipeline, list):
        raise TypeError("engine='native' requires a list pipeline")
    if not isinstance(dataset, Mapping):
        raise TypeError("engine='native' requires dataset={'X': matrix, 'y': targets, 'sample_ids': ids, 'target_names': optional_names}")
    unknown = set(dataset) - {
        "X",
        "y",
        "sample_ids",
        "target_names",
        "groups",
        "metadata",
    }
    missing = {"X", "y", "sample_ids"} - set(dataset)
    if unknown:
        raise ValueError(f"engine='native' dataset has unsupported keys: {sorted(unknown)}")
    if missing:
        raise ValueError(f"engine='native' dataset is missing required keys: {sorted(missing)}")
    if not save_artifacts:
        raise ValueError("engine='native' requires save_artifacts=True for its N4MM artifact")
    if isinstance(verbose, bool) or not isinstance(verbose, int) or not 0 <= verbose <= 3:
        raise ValueError("verbose must be an integer in 0..3")
    if save_charts or plots_visible:
        raise NotImplementedError("engine='native' does not expose chart controls")
    if refit is not True:
        raise NotImplementedError("engine='native' requires the native refit")
    if cache is not None or project is not None or results_path is not None:
        raise NotImplementedError("engine='native' does not use legacy cache, project, or results_path")
    native_session = None
    if session is not None:
        from nirs4all.api.session import Session

        if not isinstance(session, Session):
            raise TypeError("engine='native' session must be a nirs4all.Session")
        native_session = session
    if report_naming != "nirs":
        raise NotImplementedError("engine='native' supports report_naming='nirs' only")
    native_options = dict(runner_kwargs or {})
    methods_library_override = native_options.pop("methods_library_path", None)
    if native_options:
        raise NotImplementedError(f"engine='native' rejects legacy runner options: {sorted(native_options)}")
    if random_state is not None and (isinstance(random_state, bool) or not isinstance(random_state, int) or random_state < 0):
        raise TypeError("engine='native' random_state must be a non-negative integer or None")

    seed = 12345 if random_state is None else random_state
    phase_profile = None
    if native_profile is None:
        portable_pipeline, hpo = _extract_portable_methods_hpo(pipeline, seed=seed)
    else:
        from nirs4all.pipeline.dagml.native_pls_phase_controls import (
            NATIVE_PLS_PHASE_PROFILE,
            normalize_native_pls_phase_controls,
        )

        if native_profile != NATIVE_PLS_PHASE_PROFILE:
            raise ValueError(f"unsupported native_profile: {native_profile!r}")
        if session is not None:
            raise ValueError("native PLS phase controls require a standalone run")
        phase_profile = normalize_native_pls_phase_controls(pipeline, seed=seed)
        portable_pipeline, hpo = phase_profile.pipeline, phase_profile.hpo
    features, targets, sample_ids, target_names = _normalize_training_arrays(dataset)
    searches_components = phase_profile is None or any(axis["name"] == "n_components" for axis in phase_profile.search_axes)
    if hpo is not None and searches_components and features.shape[1] < 3:
        raise NativeMethodsHpoCapabilityError("engine='native' portable Methods HPO v1 evaluates n_components=1..3 and therefore requires X to contain at least 3 features")
    identity = normalize_fit_identity(
        features,
        targets,
        sample_ids=sample_ids,
        groups=dataset.get("groups"),
        metadata=dataset.get("metadata"),
        require_explicit_sample_ids=True,
    )
    fold_plan = None
    if phase_profile is not None and phase_profile.hpo_scope == "fold":
        from nirs4all.pipeline.dagml.native_pls_fold_hpo import prepare_native_pls_fold_plan

        fold_plan = prepare_native_pls_fold_plan(phase_profile, identity, n_features=features.shape[1], split_groups=dataset.get("groups"))
        portable_pipeline = fold_plan.pipeline
    if native_session is not None:
        native_session._prepare_native_run()
    dag_ml, core = _require_archive_runtime()
    methods_library_path = _resolve_methods_library_path(methods_library_override)
    contracts = lower_raw_array_training_contracts(
        portable_pipeline,
        features,
        targets,
        identity_frame=identity,
        seed=seed,
        portable_methods=True,
        target_names=target_names,
        native_role_profile=phase_profile.base_params if phase_profile is not None else None,
    )
    if phase_profile is not None:
        from nirs4all.pipeline.dagml.native_pls_phase_controls import attach_native_pls_phase_controls

        contracts = attach_native_pls_phase_controls(contracts, phase_profile, core.methods, fold_plan=fold_plan)
    elif hpo is not None:
        contracts = _attach_portable_methods_hpo(contracts, hpo)
    prepared = contracts.to_prepared()
    requirement_keys = sorted(prepared.data_envelopes)
    if len(requirement_keys) != 1:
        raise NativeArchiveTrainingError("portable Methods PLS requires exactly one signed data requirement")
    target_matrix = targets.reshape(-1, 1) if targets.ndim == 1 else targets
    methods_inputs = {
        requirement_keys[0]: {
            "sample_ids": list(identity.sample_ids),
            "x": features.tolist(),
            "y": target_matrix.tolist(),
            "target_names": list(target_names),
        }
    }
    request = dag_ml.sign_training_request(prepared.request)
    from nirs4all.core.logging import get_logger
    from nirs4all.core.logging.config import configure_run_logging

    configure_run_logging(verbose)
    logger = get_logger(__name__)
    logger.info("Training native Methods pipeline: %d samples, %d features", features.shape[0], features.shape[1])
    logger.debug("Native runtime: %s; seed: %d; HPO: %s", methods_library_path, seed, hpo is not None)
    training_result: Any | None = None
    try:
        training_result = core.methods.execute_methods_training(
            request,
            prepared.data_envelopes,
            prepared.relations,
            prepared.training_influence,
            methods_inputs,
            methods_library_path=methods_library_path,
            outcome_id=prepared.outcome_id,
            run_id=prepared.run_id,
            bundle_id=prepared.bundle_id,
            warnings=prepared.warnings,
            diagnostics={
                **dict(prepared.diagnostics or {}),
                "nirs4all_execution": ("methods_controller_owned_hpo_archive_v2" if hpo is not None else "methods_callback_free_archive_v2"),
            },
        )
        package_object = training_result.export_portable_predictor_package(
            f"package:{prepared.outcome_id}",
            fitted_artifact_mode="portable_required",
            artifact_load_mode="native_portable",
        )
        outcome_object = training_result.outcome
        outcome = _to_mapping(outcome_object, "TrainingOutcome")
        package = _to_mapping(package_object, "Package V2")
        package_json = _json_contract(package_object, package, "Package V2")
        score_set = outcome.get("score_set")
        fingerprint = outcome.get("outcome_fingerprint")
        if not isinstance(score_set, Mapping) or not isinstance(fingerprint, str) or not fingerprint:
            raise NativeArchiveTrainingError("native Methods training omitted score/archive identity evidence")
        projected = _scores_to_run_result(
            dict(score_set),
            name or "native",
            _native_model_name(pipeline),
            "rmse",
            "regression",
        )
        result = NativeMethodsArchiveRunResult(
            projected,
            dag_ml=dag_ml,
            core=core,
            training_result=training_result,
            outcome=outcome,
            package=package,
            outcome_contract=outcome_object,
            package_contract=package_object,
            package_json=package_json,
            archive_id=f"archive:{fingerprint}",
            methods_library_path=methods_library_path,
            pipeline=pipeline,
        )
        if native_session is not None:
            native_session._adopt_native_result(result, dataset)
        logger.info("Native Methods training complete")
        return result
    except BaseException:
        if training_result is not None and getattr(training_result, "is_attached", False):
            training_result.detach()
        raise


def _require_archive_runtime() -> tuple[Any, Any]:
    try:
        dag_ml = importlib.import_module("dag_ml")
        core = importlib.import_module("nirs4all_core")
    except ImportError as error:
        raise NativeArchiveTrainingError("engine='native' requires matching dag-ml and nirs4all-core native wheels") from error
    required_dagml = (
        "compile_pipeline_dsl_artifact_with_controllers",
        "sign_training_request",
    )
    missing = [name for name in required_dagml if not callable(getattr(dag_ml, name, None))]
    if missing:
        raise NativeArchiveTrainingError("installed dag-ml lacks native Archive V2 producer capabilities: " + ", ".join(missing))
    if not callable(getattr(getattr(core, "methods", None), "execute_methods_training", None)):
        raise NativeArchiveTrainingError("installed nirs4all-core lacks native Methods training")
    if not callable(getattr(core, "write_native_predictor_package", None)):
        raise NativeArchiveTrainingError("installed nirs4all-core lacks the native Package V2 writer")
    return dag_ml, core


def _extract_portable_methods_hpo(
    pipeline: list[Any],
    *,
    seed: int,
) -> tuple[list[Any], _PortableMethodsHpo | None]:
    """Extract the first executable API-001 HPO slice from a Methods pipeline.

    Python only validates and translates the public request. DAG-ML owns folds,
    OOF scoring, selection and refit; the official Methods controller owns the
    optimizer state machine. Checkpoint/restart crosses Python only as a
    complete validated Package V2; an opaque N4MOPT checkpoint is never a
    public authority boundary.
    """

    model_steps = [(index, step) for index, step in enumerate(pipeline) if isinstance(step, Mapping) and "finetune_params" in step]
    if not model_steps:
        return list(pipeline), None
    if len(model_steps) != 1:
        raise ValueError("native Methods HPO requires exactly one finetune_params model step")
    index, step = model_steps[0]
    if set(step) != {"model", "finetune_params"}:
        raise ValueError("native Methods HPO model step supports only model and finetune_params")
    params = step["finetune_params"]
    if not isinstance(params, Mapping):
        raise TypeError("native Methods HPO finetune_params must be a mapping")
    allowed = {
        "approach",
        "direction",
        "engine",
        "metric",
        "model_params",
        "n_startup_trials",
        "n_trials",
        "pruner",
        "resume_package",
        "sampler",
        "seed",
    }
    unknown = sorted(set(params) - allowed)
    if unknown:
        raise ValueError(f"native Methods HPO does not support finetune_params keys {unknown}")
    if str(params.get("engine", "n4m")).strip().lower() not in {"n4m", "methods", "libn4m"}:
        raise ValueError("native Methods HPO requires finetune_params.engine='n4m'")
    if params.get("approach", "grouped") != "grouped":
        raise ValueError("native Methods HPO supports only approach='grouped'")
    if str(params.get("metric", "rmse")).strip().lower() != "rmse":
        raise ValueError("native Methods HPO currently selects only the native OOF RMSE")
    if str(params.get("direction", "minimize")).strip().lower() != "minimize":
        raise ValueError("native Methods HPO RMSE requires direction='minimize'")
    sampler = str(params.get("sampler", "random")).strip().lower()
    if sampler not in {"random", "tpe"}:
        raise ValueError("native Methods HPO supports only sampler='random' or sampler='tpe'")
    pruner = str(params.get("pruner", "none")).strip().lower()
    if pruner not in {"none", "median"}:
        raise ValueError("native Methods HPO supports only pruner='none' or pruner='median'")

    trials = params.get("n_trials", 20)
    hpo_seed = params.get("seed", seed)
    if not isinstance(trials, int) or isinstance(trials, bool) or not 1 <= trials <= 256:
        raise ValueError("native Methods HPO n_trials must be an integer in 1..256")
    n_startup_trials = params.get("n_startup_trials", min(2, trials) if sampler == "tpe" else 0)
    if not isinstance(hpo_seed, int) or isinstance(hpo_seed, bool) or hpo_seed < 0:
        raise ValueError("native Methods HPO seed must be a non-negative integer")
    if not isinstance(n_startup_trials, int) or isinstance(n_startup_trials, bool) or not 0 <= n_startup_trials <= trials:
        raise ValueError("native Methods HPO n_startup_trials must be an integer in 0..n_trials")
    space = params.get("model_params")
    if not isinstance(space, Mapping) or set(space) != {"n_components"}:
        raise ValueError("native Methods HPO first slice requires exactly model_params.n_components")
    low, high, step_size = _normalize_n_components_space(space["n_components"])
    if (low, high, step_size) != (1, 3, 1):
        raise NativeMethodsHpoCapabilityError(
            "engine='native' portable Methods HPO v1 requires "
            "model_params.n_components exactly ['int', 1, 3, 1] "
            f"(received low={low}, high={high}, step={step_size}); "
            "broader spaces are not exposed by this public slice"
        )
    resume_package_json = _normalize_resume_package_json(params.get("resume_package"))

    stripped = list(pipeline)
    stripped[index] = {"model": step["model"]}
    return stripped, _PortableMethodsHpo(
        trials=trials,
        seed=hpo_seed,
        low=low,
        high=high,
        step=step_size,
        sampler=sampler,
        pruner=pruner,
        n_startup_trials=n_startup_trials,
        resume_package_json=resume_package_json,
    )


def _normalize_resume_package_json(value: Any) -> str | None:
    """Serialize only a complete Package V2 carrying typed Methods HPO state."""

    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError("native Methods HPO resume_package must be a Package V2 mapping")
    execution_bundle = value.get("execution_bundle")
    if not isinstance(execution_bundle, Mapping) or not isinstance(
        execution_bundle.get("native_hpo_resume_state"), Mapping
    ):
        raise NativeMethodsHpoCapabilityError(
            "native Methods HPO resume_package must be a complete Package V2 with typed native_hpo_resume_state"
        )
    try:
        return json.dumps(value, allow_nan=False, separators=(",", ":"), sort_keys=True)
    except (TypeError, ValueError) as error:
        raise TypeError("native Methods HPO resume_package must contain only finite JSON values") from error


def _normalize_n_components_space(value: Any) -> tuple[int, int, int]:
    """Normalize only public range spellings; runtime support is checked next."""

    if isinstance(value, Mapping):
        keys = set(value)
        unknown = keys - {"type", "min", "max", "low", "high", "step", "log"}
        bound_keys = keys - {"type", "step", "log"}
        if unknown or bound_keys not in ({"low", "high"}, {"min", "max"}):
            raise NativeMethodsHpoCapabilityError(
                "engine='native' portable Methods HPO v1 requires exactly one complete n_components bound pair: type='int' with low/high or min/max; mixed, duplicated, partial, or unknown aliases are refused"
            )
        if value.get("type") != "int" or value.get("log", False) is not False:
            raise NativeMethodsHpoCapabilityError("engine='native' portable Methods HPO v1 requires one linear integer n_components range")
        if bound_keys == {"low", "high"}:
            low, high = value["low"], value["high"]
        else:
            low, high = value["min"], value["max"]
        step = value.get("step", 1)
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if len(value) not in (3, 4) or value[0] != "int":
            raise NativeMethodsHpoCapabilityError("engine='native' portable Methods HPO v1 requires n_components=['int', 1, 3, 1]")
        low, high = value[1], value[2]
        step = value[3] if len(value) == 4 else 1
    else:
        raise NativeMethodsHpoCapabilityError("engine='native' portable Methods HPO v1 requires n_components=['int', 1, 3, 1]")
    if any(not isinstance(item, int) or isinstance(item, bool) for item in (low, high, step)):
        raise NativeMethodsHpoCapabilityError("engine='native' portable Methods HPO v1 requires integer n_components bounds and step")
    if low < 1 or high < low or step < 1:
        raise NativeMethodsHpoCapabilityError("engine='native' portable Methods HPO v1 requires n_components bounds 1..=3 with step=1")
    return low, high, step


def _attach_portable_methods_hpo(contracts: Any, hpo: _PortableMethodsHpo) -> Any:
    """Attach the public request to Dag-ML's signed scheduler HPO operation."""

    spec = contracts.request_spec
    graph = copy.deepcopy(dict(spec.graph))
    model_nodes = [node for node in graph.get("nodes", []) if node.get("kind") == "model"]
    if len(model_nodes) != 1:
        raise NativeArchiveTrainingError("native Methods HPO requires exactly one model node")
    target = model_nodes[0]
    target["operator"] = "pls"

    manifests = [copy.deepcopy(dict(manifest)) for manifest in spec.controller_manifests]
    model_manifests = [manifest for manifest in manifests if manifest.get("controller_id") == "controller:methods.pls"]
    if len(model_manifests) != 1:
        raise NativeArchiveTrainingError("native Methods HPO requires the Methods PLS controller")
    tuner = copy.deepcopy(model_manifests[0])
    tuner.update(
        {
            "controller_id": "controller:tuner.methods",
            "operator_kind": "tuner",
            "input_ports": [],
            "output_ports": [],
        }
    )
    manifests.append(tuner)

    campaign = copy.deepcopy(dict(spec.campaign))
    generation = campaign.get("generation")
    if not isinstance(generation, dict) or generation.get("dimensions"):
        raise NativeArchiveTrainingError("native Methods HPO requires one unexpanded base variant")
    metadata = campaign.setdefault("metadata", {})
    if not isinstance(metadata, dict) or "native_hpo_operation" in metadata:
        raise NativeArchiveTrainingError("native Methods HPO campaign metadata is ambiguous")
    metadata["native_hpo_operation"] = {
        "operation_id": "hpo:nirs4all.native.methods",
        "study": {
            "controller_id": "controller:tuner.methods",
            "study_id": "study:nirs4all.native.methods",
            "backend_abi": "n4m-abi-2.4",
            "search_space": {
                "parameters": [
                    {
                        "kind": "int",
                        "name": "n_components",
                        "low": hpo.low,
                        "high": hpo.high,
                        "step": hpo.step,
                        "log": False,
                    }
                ]
            },
            "optimizer": {
                "sampler": hpo.sampler,
                "pruner": hpo.pruner,
                "direction": "minimize",
                "metric": "rmse",
                "seed": hpo.seed,
                "n_startup_trials": hpo.n_startup_trials,
                "max_resource": 0,
                "reduction_factor": 0,
            },
        },
        "trials": hpo.trials,
        "target_node_id": target["id"],
        "parameter_paths": {"n_components": "n_components"},
    }
    if hpo.resume_package_json is not None:
        metadata["native_hpo_operation"]["resume_package_json"] = hpo.resume_package_json
    return replace(
        contracts,
        request_spec=replace(
            spec,
            graph=graph,
            campaign=campaign,
            controller_manifests=manifests,
        ),
        diagnostics={
            **dict(contracts.diagnostics or {}),
            "nirs4all_execution": "methods_controller_owned_hpo_archive_v2",
            "nirs4all_methods_hpo_resume": "package_v2",
        },
    )


def _normalize_training_arrays(
    dataset: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, Sequence[Any], tuple[str, ...]]:
    features = np.ascontiguousarray(np.asarray(dataset["X"], dtype=np.dtype("<f8")))
    targets = np.ascontiguousarray(np.asarray(dataset["y"], dtype=np.dtype("<f8")))
    if features.ndim != 2 or targets.ndim not in (1, 2):
        raise ValueError("engine='native' requires 2-D X and 1-D or 2-D y")
    if features.shape[0] == 0 or features.shape[0] != targets.shape[0]:
        raise ValueError("engine='native' requires aligned non-empty X and y")
    target_width = 1 if targets.ndim == 1 else targets.shape[1]
    if target_width == 0:
        raise ValueError("engine='native' requires at least one target column")
    if not np.isfinite(features).all():
        raise ValueError("engine='native' requires finite X and y")
    if not np.isfinite(targets).all():
        raise ValueError(
            "engine='native' requires complete targets; the general DAG-ML profile excludes samples with a "
            "missing target from training and scoring and predicts them: pass a SpectroDataset or dataset "
            "configuration with engine='dag-ml'"
        )
    sample_ids = dataset["sample_ids"]
    if not isinstance(sample_ids, Sequence) or isinstance(sample_ids, (str, bytes)):
        raise TypeError("engine='native' sample_ids must be a sequence")
    target_names = _normalize_target_names(dataset.get("target_names"), target_width)
    return features, targets, sample_ids, target_names


def _normalize_target_names(value: Any, target_width: int) -> tuple[str, ...]:
    if value is None:
        if target_width == 1:
            return ("y",)
        raise ValueError("engine='native' multi-target y requires explicit target_names")
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise TypeError("engine='native' target_names must be a sequence of strings")
    if len(value) != target_width:
        raise ValueError(f"engine='native' target_names length must match y width {target_width}")
    names = tuple(value)
    if not all(isinstance(name, str) and name.strip() for name in names):
        raise ValueError("engine='native' target_names must be non-empty strings")
    if len(set(names)) != len(names):
        raise ValueError("engine='native' target_names must be unique")
    return names


def _to_mapping(value: Any, label: str) -> Mapping[str, Any]:
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        value = to_dict()
    if not isinstance(value, Mapping):
        raise NativeArchiveTrainingError(f"native {label} is not a mapping")
    return value


def _json_contract(value: Any, mapping: Mapping[str, Any], label: str) -> str:
    """Retain a native contract's exact JSON, with a strict facade fallback."""

    serialize = getattr(value, "json", None)
    if callable(serialize):
        payload = serialize()
        if isinstance(payload, str):
            return payload
    try:
        return json.dumps(mapping, allow_nan=False, separators=(",", ":"), sort_keys=True)
    except (TypeError, ValueError) as error:
        raise NativeArchiveTrainingError(f"native {label} is not finite JSON") from error


def _native_model_name(pipeline: list[Any]) -> str:
    final = pipeline[-1] if pipeline else None
    if isinstance(final, Mapping) and "model" in final:
        final = final["model"]
    name = getattr(final, "__name__", None) or type(final).__name__
    return name if isinstance(name, str) and name else "MethodsPLS"


__all__ = [
    "NativeArchiveTrainingError",
    "NativeMethodsHpoCapabilityError",
    "NativeMethodsArchiveRunResult",
    "run_native_methods_archive",
]
