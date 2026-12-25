"""Frozen preprocessing primitives for captured-host transfer training.

These are scientific host estimators, not an execution engine. The DAG still
owns training tasks. Frozen state is copied privately before use, and only the
new final estimator receives a fit on the new training partition.
"""

from __future__ import annotations

import hashlib
import json
import pickle
from copy import deepcopy
from typing import Any

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline, make_pipeline


class FrozenTransferTransform(TransformerMixin, BaseEstimator):
    """Apply a captured transformation without fitting it on transfer data.

    ``fit_inputs`` keeps what the source recipe declared, for a later full retrain that fits the transformation again.
    """

    fit_inputs: dict[str, Any] | None = None  # An object of SDK 1.10 does not hold it.

    def __init__(self, fitted: Any, state_fingerprint: str | None = None, fit_inputs: dict[str, Any] | None = None) -> None:
        self.fitted = fitted
        self.fit_inputs = fit_inputs
        self.state_fingerprint = state_fingerprint if state_fingerprint is not None else _state_fingerprint(fitted)

    def __sklearn_clone__(self) -> FrozenTransferTransform:
        # sklearn's ordinary clone would reset the captured transformation.
        # Each task instead owns a private copy of its deliberately frozen state.
        return type(self)(deepcopy(self.fitted), self.state_fingerprint, self.fit_inputs)

    def fit(self, X: Any, y: Any = None) -> FrozenTransferTransform:
        if _state_fingerprint(self.fitted) != self.state_fingerprint:
            raise ValueError("captured transfer state was not hydrated or changed before execution")
        return self

    def transform(self, X: Any) -> Any:
        return self.fitted.transform(X)

    def inverse_transform(self, X: Any) -> Any:
        return self.fitted.inverse_transform(X)

    def __sklearn_is_fitted__(self) -> bool:
        return True


def fresh_training_estimator(estimator: Any) -> Any:
    """Remove our deliberate transfer freezes before a subsequent full retrain."""
    from sklearn.base import clone

    from nirs4all.pipeline.dagml.node_runner import _FrozenTransform
    from nirs4all.pipeline.dagml.target_capture import CapturedTargetTransform

    if estimator is None or isinstance(estimator, str) and estimator == "passthrough":
        return estimator
    if isinstance(estimator, CapturedTargetTransform):
        return fresh_training_estimator(estimator.transformer)
    if isinstance(estimator, FrozenTransferTransform):
        return fresh_training_estimator(estimator.fitted)
    if isinstance(estimator, _FrozenTransform):  # The steps before a model that a search of structures chose.
        if estimator.transformer.source_steps is not None:
            raise ValueError("its preprocessing was fitted for each source on its own")
        steps = [fresh_training_estimator(step) for step in estimator.transformer.steps]
        return make_pipeline(*steps) if steps else "passthrough"
    if isinstance(estimator, Pipeline):
        fresh = clone(estimator)
        if fresh is estimator:
            raise ValueError("cloning retained a captured estimator")
        fresh.steps = [(name, fresh_training_estimator(step)) for name, step in estimator.steps]
        return fresh
    fresh = clone(estimator)
    if fresh is estimator:
        raise ValueError("cloning retained a captured estimator")
    return fresh


def training_fit_inputs(pipeline: Any) -> dict[str, Any] | str:
    """The ``fit_inputs`` of a recipe by class of operator, for a new training, or why the class does not tell them."""
    from nirs4all.pipeline.config.component_serialization import deserialize_component
    from nirs4all.pipeline.config.pipeline_config import PipelineConfigs
    from nirs4all.pipeline.dagml.detect import steps_with_fit_inputs
    from nirs4all.pipeline.dagml_bridge import _qualname

    steps = pipeline.original_template if isinstance(pipeline, PipelineConfigs) else PipelineConfigs._load_steps(pipeline)  # noqa: SLF001
    declared: dict[str, Any] = {}

    def visit(value: Any, inputs: dict[str, Any]) -> bool:
        if isinstance(value, dict):
            return visit(list(value.values()), value.get("fit_inputs") or inputs)
        if isinstance(value, (list, tuple)):
            return all(visit(item, inputs) for item in value)
        return not hasattr(value, "fit") or declared.setdefault(_qualname(value), inputs) == inputs

    if steps_with_fit_inputs(steps) and not visit(deserialize_component(steps), {}):
        return "two steps of the same class declare different fit_inputs"
    return {name: inputs for name, inputs in declared.items() if inputs}


def training_row_steps(pipeline: Any) -> list[Any] | str:
    """The ``exclude`` and ``sample_augmentation`` steps of a recipe, for a transfer, or why it cannot repeat them.

    A transfer has the preprocessing in one frozen piece after these steps, so
    they must work on the original spectra.
    """
    from nirs4all.controllers.data.exclude import ExcludeController
    from nirs4all.pipeline.config.component_serialization import serialize_component
    from nirs4all.pipeline.config.pipeline_config import PipelineConfigs
    from nirs4all.pipeline.config.stored_recipes import write_defaults
    from nirs4all.pipeline.dagml.detect import _has_step, _is_augmentation_step, _is_exclude_step
    from nirs4all.pipeline.dagml.exclude import _reads_spectra, _step_before

    rows: list[Any] = []
    others: list[Any] = []
    for step in pipeline.original_template if isinstance(pipeline, PipelineConfigs) else PipelineConfigs._load_steps(pipeline):  # noqa: SLF001
        exclude = _is_exclude_step(step)
        changes_rows = exclude or _is_augmentation_step(step)
        if _has_step(step, lambda item: _is_exclude_step(item) or _is_augmentation_step(item)) and (not changes_rows or PipelineConfigs._has_gen_keys(step)):  # noqa: SLF001
            return "an exclude or sample_augmentation step is part of a branch or a choice"
        if not changes_rows:
            others.append(step)
            continue
        if exclude:
            filters = ExcludeController()._parse_config(step)[0]  # noqa: SLF001 - reuse the public parsing
            # As a list, the filter runs in Python like the frozen preprocessing.
            step = {**step, "exclude": step["exclude"] if isinstance(step["exclude"], (list, tuple)) else [step["exclude"]]}
        before = _step_before(others)
        # Several filters in one step judge the original spectra wherever the step is.
        if before is not None and (not exclude or len(filters) == 1 and _reads_spectra(filters[0])):
            return f"its {'exclude' if exclude else 'sample_augmentation'} step works on the spectra after {before}"
        rows.append(serialize_component(step))
    written: list[Any] = write_defaults(rows)
    return written


def _operators(estimator: Any) -> list[Any]:
    """The operators of a captured pipeline, also those that a transfer keeps as one frozen step."""
    if not isinstance(estimator, Pipeline):
        return [estimator]
    return [operator for name, step in estimator.steps for operator in (_operators(step) if name == "captured_preprocessing" else [step])]


def model_steps(estimator: Any, fit_inputs: dict[str, Any], keyword: str = "model") -> list[dict[str, Any]]:
    """One step with this keyword, or one step for each operator when the recipe gave one of them ``fit_inputs``."""
    from nirs4all.pipeline.dagml_bridge import _qualname

    chain = _operators(estimator)
    steps = [{keyword if step is chain[-1] else "preprocessing": step, "fit_inputs": fit_inputs.get(_qualname(step), {})} for step in chain]
    return steps if any(step["fit_inputs"] for step in steps) else [{keyword: estimator}]


def transfer_training_steps(estimator: Any, target: Any, new_model: Any = None, fit_inputs: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Freeze the captured X/y transforms and initialize a fresh final model.

    Only the recorded sklearn pipeline boundary is used to separate a final
    estimator from preprocessing. Prediction-only fusion wrappers are not
    guessed into a training graph.
    """
    from nirs4all.pipeline.dagml.target_capture import CapturedTargetTransform

    preprocessing = None
    model = estimator
    if isinstance(estimator, Pipeline):
        if not estimator.steps:
            raise ValueError("transfer requires a nonempty captured pipeline")
        model = estimator.steps[-1][1]
        if len(estimator.steps) > 1:
            preprocessing = estimator[:-1]
    model = model if new_model is None else new_model
    if not callable(getattr(model, "fit", None)) or not callable(getattr(model, "predict", None)):
        raise ValueError("transfer requires a trainable final estimator")
    fresh_model = fresh_training_estimator(model)
    if fresh_model is model:
        raise ValueError("transfer model clone retained the source estimator")
    if preprocessing is not None:
        fresh_model = Pipeline([
            ("captured_preprocessing", FrozenTransferTransform(deepcopy(preprocessing), fit_inputs=fit_inputs or None)),
            ("model", fresh_model),
        ])
    if isinstance(target, CapturedTargetTransform):
        target = target.transformer
    steps = []
    if target is not None:
        if not callable(getattr(target, "transform", None)) or not callable(getattr(target, "inverse_transform", None)):
            raise ValueError("transfer target preprocessing must transform and inverse-transform")
        steps.append({"y_processing": FrozenTransferTransform(deepcopy(target))})
    return [*steps, *model_steps(fresh_model, fit_inputs or {})]


def _state_fingerprint(fitted: Any) -> str:
    # This hashes an already verified trusted Python object; no pickle is read
    # from DSL/JSON. Only the fingerprint enters the native graph contract.
    return "sha256:" + hashlib.sha256(pickle.dumps(fitted, protocol=5)).hexdigest()


def _frozen_transforms(operator: Any) -> list[FrozenTransferTransform]:
    values = [operator]
    if not isinstance(operator, type) and callable(getattr(operator, "get_params", None)):
        values.extend(operator.get_params(deep=True).values())
    return [value for value in values if isinstance(value, FrozenTransferTransform)]


def frozen_fit_inputs(operator: Any) -> dict[str, Any]:
    """What the first recipe declared for the operators that a transfer keeps frozen, for a new fit of them."""
    return {name: inputs for frozen in _frozen_transforms(operator) for name, inputs in (frozen.fit_inputs or {}).items()}


class BoundTransferOperator:
    """Typed process-local binding, never a JSON-reconstructible fitted object."""

    def __init__(self, operator: Any) -> None:
        self.operator = operator

    def instantiate(self, variant_overrides: dict[str, Any] | None) -> Any:
        from sklearn.base import clone

        if variant_overrides:
            raise ValueError("captured transfer does not accept a new parameter search")
        for frozen in _frozen_transforms(self.operator):
            frozen.fit(None)
        return clone(self.operator)


def bind_transfer_operators(nodes: dict[str, dict[str, Any]], steps: list[Any]) -> None:
    """Attach frozen host objects after compilation, preserving native identity.

    The in-process full-train executor alone owns this binding. Its compiled
    JSON graph contains constructor specs and fingerprints, never pickle bytes
    or object handles usable by another process. No normal operator is replaced.
    """
    for step in steps:
        if not isinstance(step, dict):
            step = {"preprocessing": step}
        for keyword, kind in (("model", "model"), ("y_processing", "y_transform"), ("preprocessing", "transform")):
            operator = step.get(keyword)
            frozen = _frozen_transforms(operator)
            if not frozen:
                continue
            candidates = [node for node in nodes.values() if node["kind"] == kind]
            if len(candidates) != 1:
                raise ValueError("captured transfer requires one unambiguous compiled operator")
            node = candidates[0]
            contract = json.dumps(node, sort_keys=True)
            for transform in frozen:
                if transform.state_fingerprint not in contract:
                    raise ValueError("compiled transfer operator lost its captured-state fingerprint")
                transform.fit(None)
            node["_nirs4all_transfer_binding"] = BoundTransferOperator(operator)
