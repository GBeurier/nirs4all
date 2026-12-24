"""Historical sklearn training controls, applied inside each native fit scope.

These are estimator set_params overrides, not arbitrary fit keyword arguments.
The historical controller ignored unknown keys; the general DAG host diagnoses
them instead. Explicit SGD CV-weight requests use a separate run-scoped transfer
owner; setting an estimator's warm_start parameter alone cannot transfer weights.
"""

from __future__ import annotations

import json
import sys
import warnings
from collections.abc import Mapping
from typing import Any

from nirs4all.core.logging import get_logger

from .cv_weight_transfer import WarmStartRequest, parse_warm_start_request, validate_sgd_profile
from .framework_templates import template_framework
from .operator_parameters import decode_constructor_value, encode_constructor_value

logger = get_logger(__name__)


def _requests_cv_weight_transfer(value: Any, seen: set[int] | None = None) -> bool:
    if isinstance(value, (list, Mapping)):
        if seen is None:
            seen = set()
        if id(value) in seen:
            return False
        seen.add(id(value))
    if isinstance(value, list):
        return any(_requests_cv_weight_transfer(child, seen) for child in value)
    if isinstance(value, Mapping):
        refit = value.get("refit_params")
        if isinstance(refit, Mapping) and refit.get("warm_start") is True:
            return True
        return any(_requests_cv_weight_transfer(child, seen) for key, child in value.items()
                   if key not in {"params", "train_params", "refit_params", "finetune_params"})
    return False


def _warn_patience_without_validation_rows(model: Any, metadata: Mapping[str, Any]) -> None:
    """Say that a declared patience is not used: PyTorch and JAX fits hold out no rows."""
    if getattr(model, "framework", None) not in {"pytorch", "jax"}:
        return
    if any("patience" in controls for controls in metadata.values()):
        epochs, final = (effective_training_controls(metadata, phase).get("epochs", model.epochs) for phase in ("FIT_CV", "REFIT"))
        warnings.warn(
            "'patience' has no effect: PyTorch and JAX models are fitted on all training rows, without validation rows "
            f"to monitor, so all {epochs} epochs run{'' if final == epochs else f' ({final} in the final fit)'}. Choose 'epochs' by cross-validation.",
            UserWarning, stacklevel=2,
        )


def _trained_network(value: Any) -> Any:
    """Return the PyTorch or Keras network of ``value`` if an earlier training left a trace in it."""
    if template_framework(value) == "tensorflow" and int(getattr(getattr(value, "optimizer", None), "iterations", 0)) > 0:
        return value
    torch = sys.modules.get("torch")
    network = value if torch is None or isinstance(value, torch.nn.Module) else getattr(value, "model", None)
    trained = torch is not None and isinstance(network, torch.nn.Module) and (
        any(hasattr(part, "_nirs4all_trained") for part in network.modules())
        or any(weight.grad is not None for weight in network.parameters())
        or any(key.endswith("num_batches_tracked") and count > 0 for key, count in network.named_buffers()))
    return network if trained else None


def validate_training_control_declarations(value: Any) -> None:
    """Validate configuration shape before public dispatch, without fitting."""
    network = _trained_network(value)
    if network is not None:
        warnings.warn(
            f"The network {type(network).__name__} was trained before this run, and every fit starts from its weights. If it saw rows "
            "of this dataset, the validation and test scores are too good. For an honest score, pass a new network or its factory.",
            UserWarning, stacklevel=2,
        )
    if isinstance(value, list):
        if _requests_cv_weight_transfer(value):
            for step in value:
                if isinstance(step, Mapping) and "model" in step:
                    continue
                if callable(getattr(step, "split", None)) and callable(getattr(step, "get_n_splits", None)):
                    continue
                raise NotImplementedError("refit_params.warm_start CV-weight transfer requires a flat numeric model/splitter recipe without preprocessing, augmentation or branches")
        for step in value:
            validate_training_control_declarations(step)
    elif isinstance(value, dict):
        metadata = {}
        for key in ("train_params", "refit_params"):
            if key in value:
                if "model" not in value and value.get("framework") != "autogluon":
                    raise ValueError(f"{key} must belong to a model step")
                metadata[f"nirs4all_{key}"] = encode_training_controls(value[key], name=key)
        model = value.get("model")
        if metadata:
            if _requests_cv_weight_transfer(value) and value.get("finetune_params") is not None:
                raise NotImplementedError("CV-weight transfer does not support model-local finetune_params")
            from sklearn.base import clone

            from .autogluon_estimator import autogluon_step_estimator
            from .framework_estimator import DagMLFrameworkEstimator, framework_model_params
            from .torch_estimator import DagMLTorchEstimator, torch_model_params

            autogluon = autogluon_step_estimator(value)
            if autogluon is not None:
                model = autogluon
            else:
                torch_params = torch_model_params(model)
                if torch_params is not None:
                    model = DagMLTorchEstimator(**torch_params)
                else:
                    framework_params = framework_model_params(model)
                    if framework_params is not None:
                        model = DagMLFrameworkEstimator(**framework_params)

            apply_model_training_controls(clone(model), metadata, "FIT_CV")
            apply_model_training_controls(clone(model), metadata, "REFIT")
            _warn_patience_without_validation_rows(model, metadata)
        for key, child in value.items():
            # The residual payload is an operator's constructor configuration.
            # Its train_params belong to the residual learner, not a pipeline step.
            if key not in {"params", "train_params", "refit_params", "finetune_params", "residual"}:
                validate_training_control_declarations(child)


def encode_training_controls(value: Any, *, name: str) -> dict[str, Any]:
    """Encode controls without the lossy repr fallback used by old metadata."""
    if value is None:
        return {}
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise TypeError(f"{name} must be a mapping with string keys")
    encoded: dict[str, Any] = json.loads(json.dumps(encode_constructor_value(dict(value)), allow_nan=False))
    return encoded


def effective_training_controls(metadata: Mapping[str, Any], phase: str) -> dict[str, Any]:
    """Resolve refit-over-train precedence without mutating graph metadata."""
    train = dict(metadata.get("nirs4all_train_params") or {})
    refit = dict(metadata.get("nirs4all_refit_params") or {})
    if phase == "REFIT":
        train.update(refit)
    controls: dict[str, Any] = decode_constructor_value(train)
    return controls


def cv_weight_transfer_request(metadata: Mapping[str, Any]) -> WarmStartRequest | None:
    """Decode the explicit REFIT request without treating it as a fit keyword."""
    refit = decode_constructor_value(dict(metadata.get("nirs4all_refit_params") or {}))
    train = decode_constructor_value(dict(metadata.get("nirs4all_train_params") or {}))
    return parse_warm_start_request(refit, train_params=train)


def validate_cv_weight_transfer_graph(graph: Mapping[str, Any], resolver: Any) -> None:
    """Refuse unsupported representation/lifecycle recipes before any callback fit."""
    requested = [node for node in graph.get("nodes", [])
                 if cv_weight_transfer_request(node.get("metadata") or {}) is not None]
    if not requested:
        return
    dataset = resolver._dataset
    if dataset.features_sources() != 1 or dataset.is_classification:
        raise NotImplementedError("CV-weight transfer requires one numeric feature source and a regression target")
    if (getattr(dataset, "_generated_view_store", None) is not None
            or resolver._augmented_observation_ids or resolver._fold_children or resolver._fold_feature_views):
        raise NotImplementedError("CV-weight transfer does not support augmentation or generated/fold-modified feature representations")
    if any(node.get("kind") in {"transform", "y_transform", "feature_join", "prediction_join"}
           for node in graph.get("nodes", [])):
        raise NotImplementedError("CV-weight transfer does not support feature/target preprocessing, joins or meta-model representations")
    from nirs4all.pipeline.dagml_bridge import _META_MODEL_CONTROLLER_ID, _RESIDUAL_LEARNER_CONTROLLER_ID

    for node in requested:
        metadata = node.get("metadata") or {}
        if (node.get("kind") != "model"
                or node.get("controller_id") in {_META_MODEL_CONTROLLER_ID, _RESIDUAL_LEARNER_CONTROLLER_ID}
                or metadata.get("nirs4all_finetune_params") is not None
                or metadata.get("source_index") is not None
                or metadata.get("source_concat_preprocessing") is not None):
            raise NotImplementedError("CV-weight transfer requires a plain model without local tuning, source branches, residuals or meta-models")


def apply_model_training_controls(model: Any, metadata: Mapping[str, Any], phase: str) -> dict[str, Any]:
    """Apply recognized estimator overrides after candidate selection, before fit."""
    from nirs4all.controllers.models.pipeline_cv import is_aom_estimator, pipeline_cv_policy_required

    from .operator_routing import _coerce_one

    refit = metadata.get("nirs4all_refit_params") or {}
    if refit.get("warm_start") or "warm_start_fold" in refit:
        from sklearn.linear_model import SGDRegressor

        if type(model) is not SGDRegressor:
            raise NotImplementedError("refit warm-start requires captured CV-weight transfer for the closed SGDRegressor profile; a fresh estimator is not equivalent")
    transfer = cv_weight_transfer_request(metadata)
    controls = effective_training_controls(metadata, phase)
    controls.pop("warm_start_fold", None)
    explicit_verbose = "verbose" in controls
    verbose = controls.pop("verbose", 0)
    if type(verbose) is not int or verbose < 0:
        raise ValueError("train/refit_params.verbose must be a non-negative integer")
    from .framework_estimator import DagMLFrameworkEstimator

    if isinstance(model, DagMLFrameworkEstimator) and model.framework == "tensorflow":
        for nested_name, estimator_name, flat_keys in (
            ("compile", "compile_params", {"optimizer", "loss", "metrics", "learning_rate", "lr"}),
            ("fit", "fit_params", {"epochs", "batch_size", "validation_split"}),
        ):
            if nested_name not in controls:
                continue
            nested = controls.pop(nested_name)
            if not isinstance(nested, Mapping) or any(not isinstance(key, str) for key in nested):
                raise TypeError(f"train/refit_params.{nested_name} must be a mapping with string keys")
            merged = dict(nested)
            for key in flat_keys & controls.keys():
                merged[key] = controls.pop(key)
            if nested_name == "fit" and explicit_verbose:
                merged["verbose"] = verbose
            controls[estimator_name] = merged
    pipeline_fold_policy = controls.pop("use_pipeline_folds_for_aom", None)
    if pipeline_fold_policy is not None and not is_aom_estimator(model):
        raise ValueError("train/refit_params.use_pipeline_folds_for_aom requires an AOM estimator")
    if pipeline_cv_policy_required(pipeline_fold_policy) and hasattr(model, "_method_id"):
        raise ValueError(f"{type(model).__name__} of n4m.roles makes its own cv folds and cannot use the folds of the pipeline. Remove "
                         "use_pipeline_folds_for_aom, or use AOMPLSRegressor of n4m.model_selection.aom_search")
    reserved = {"reset_gpu", "fit_influence"} & controls.keys()
    if reserved:
        raise NotImplementedError(f"training controls require their specialized controller owner: {sorted(reserved)}")
    from .autogluon_estimator import DagMLAutoGluonEstimator

    if isinstance(model, DagMLAutoGluonEstimator):
        model.fit_params = {**(model.fit_params or {}), **controls}
        return {"schema": "nirs4all.model-training-controls.v1", "phase": phase,
                "model_params": encode_training_controls(controls, name="effective model parameters"),
                "pipeline_fold_policy_for_aom": pipeline_fold_policy, "verbose": verbose}
    defaults = model.get_params(deep=True) if controls and callable(getattr(model, "get_params", None)) else {}
    unknown = sorted(controls.keys() - defaults.keys())
    if unknown:
        raise ValueError(f"unrecognized training parameters for {type(model).__name__}: {unknown}; these would have been ignored by the historical sklearn controller")
    if controls:
        model.set_params(**{key: _coerce_one(value, defaults.get(key)) for key, value in controls.items()})
    if transfer is not None:
        validate_sgd_profile(model, phase=phase)
    return {"schema": "nirs4all.model-training-controls.v1", "phase": phase,
            "model_params": encode_training_controls(controls, name="effective model parameters"),
            "pipeline_fold_policy_for_aom": pipeline_fold_policy, "verbose": verbose}


def apply_pipeline_folds_to_model(
    model: Any,
    metadata: Mapping[str, Any],
    phase: str,
    fit_ids: list[str],
) -> bool:
    """Apply the materialized outer FoldSet to an AOM model's current fit scope."""
    from nirs4all.controllers.models.pipeline_cv import (
        PrecomputedFoldSplitter,
        apply_pipeline_folds_to_aom_estimator,
        is_aom_estimator,
    )

    if not is_aom_estimator(model):
        return False
    policy = effective_training_controls(metadata, phase).get("use_pipeline_folds_for_aom")
    fold_set = metadata.get("nirs4all_pipeline_fold_set")
    if not isinstance(fold_set, Mapping):
        return apply_pipeline_folds_to_aom_estimator(
            model, None, policy=policy, unavailable_reason="the DAG model task did not carry its materialized FoldSet"
        )
    active_positions = {str(sample_id): position for position, sample_id in enumerate(fit_ids)}
    fold_universe = {str(sample_id) for sample_id in fold_set.get("sample_ids", [])}
    unknown_fit_ids = set(active_positions) - fold_universe
    if unknown_fit_ids:
        return apply_pipeline_folds_to_aom_estimator(
            model,
            None,
            policy=policy,
            unavailable_reason="augmented or branch-local rows are outside the materialized pipeline FoldSet",
        )
    local_folds: list[tuple[list[int], list[int]]] = []
    for fold in fold_set.get("folds", []):
        if not isinstance(fold, Mapping):
            continue
        local_train = [active_positions[str(sample_id)] for sample_id in fold.get("train_sample_ids", []) if str(sample_id) in active_positions]
        local_validation = [active_positions[str(sample_id)] for sample_id in fold.get("validation_sample_ids", []) if str(sample_id) in active_positions]
        if local_train and local_validation:
            local_folds.append((local_train, local_validation))
    candidate = PrecomputedFoldSplitter.from_folds(
        local_folds,
        n_samples=len(fit_ids),
        label=f"dag-ml:{phase.lower()}",
    )
    splitter: PrecomputedFoldSplitter | None = candidate if candidate.get_n_splits() >= 2 else None
    return apply_pipeline_folds_to_aom_estimator(
        model,
        splitter,
        policy=policy,
        unavailable_reason="fewer than two pipeline folds remain in the current DAG fit scope",
    )


def report_model_training_controls(evidence: Mapping[str, Any], model: Any, sample_count: int) -> None:
    """Honor controller verbosity without forcing it into estimator parameters."""
    if evidence["verbose"] > 0:
        logger.info(f"DAG {evidence['phase']}: fitted {type(model).__name__} on {sample_count} training rows; "
                    f"training overrides={evidence['model_params']}")
