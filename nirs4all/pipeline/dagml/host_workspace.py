"""Publish dense DAG results and a Python REFIT as one Core project entry."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import warnings
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import Context
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from weakref import WeakValueDictionary

from nirs4all.api.result import PredictResult, RunResult
from nirs4all.workspace._project import PROFILE, group_is_open, project_pin, publish_at_current_revision, snapshot_pin

from .workspace_inputs import attach_inputs
from .workspace_record import run_companion

_CODEC = "nirs4all-sdk-host-n4a.v1"


@dataclass(frozen=True)
class RetainedExperiment:
    """Stored run that a fitted model was opened from."""

    workspace_id: str
    run_id: str
    sha256: str
    output_binding_id: str | None = None


@dataclass(frozen=True)
class LiveRefit:
    """The exact fitted wrapper used to write a self-contained host archive."""

    key: tuple[int, Path, str]
    workspace_id: str
    experiment_sha256: str
    archive_sha256: str
    model: Any
    output_chains: tuple[tuple[str, str], ...] = ()

    def release(self) -> None:
        """Stop accepting new live calls when the owning RunResult closes."""
        if _live.get(self.key) is self:
            _live.pop(self.key, None)
        for chain_id, _ in self.output_chains:
            key = self.key[0], self.key[1], chain_id
            if _live.get(key) is self:
                _live.pop(key, None)


_live: WeakValueDictionary[tuple[int, Path, str], LiveRefit] = WeakValueDictionary()


class ProducedRun(dict[str, Any]):
    """Locator in the entries of a run of this process, with the digest of the model file that it wrote.

    The digest lets ``retrain(result.best, ...)`` read this file after the result is closed. It stays in
    memory: a row that is read from disk, pickled or rebuilt has a plain locator.
    """

    def __init__(self, locator: dict[str, Any], process: int, path: Path, archive_sha256: str) -> None:
        super().__init__(locator)
        self.process, self.path, self.archive_sha256 = process, path, archive_sha256

    def __deepcopy__(self, memo: dict[int, Any]) -> ProducedRun:
        return ProducedRun(dict(self), self.process, self.path, self.archive_sha256)

    def __reduce__(self) -> tuple[Any, ...]:
        return dict, (dict(self),)


def _produced_archive(selection: dict[str, Any] | None, path: Path) -> str | None:
    """Digest of the model file, when this process wrote it at this path for the selected entry."""
    locator = selection["result_metadata"]["workspace_run"] if selection is not None else None
    if isinstance(locator, ProducedRun) and (locator.process, locator.path) == (os.getpid(), path.resolve()):
        return "sha256:" + locator.archive_sha256
    return None


def check_host_pipeline(pipeline: Any, *, n_sources: int = 1) -> set[str]:
    """Return optional providers for the concrete components executed by the DAG."""
    from sklearn.base import BaseEstimator, is_classifier, is_regressor
    from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
    from sklearn.ensemble import StackingClassifier, StackingRegressor
    from sklearn.feature_selection import SequentialFeatureSelector
    from sklearn.multioutput import ClassifierChain, MultiOutputClassifier
    from sklearn.pipeline import Pipeline

    from nirs4all.api.general_transfer import FrozenTransferTransform
    from nirs4all.operators.models.meta import MetaModel, StackingConfig
    from nirs4all.operators.models.multimodal import MultimodalClassifier, MultimodalRegressor, TensorPCA
    from nirs4all.operators.models.residual import ResidualModel
    from nirs4all.operators.transforms.sequence import RaggedSeriesEncoder
    from nirs4all.pipeline.dagml_bridge import _step_to_dsl

    from .detect import _branch_body_lists, _duplication_branch_bodies, _is_augmentation_step, _is_by_source_branch_step
    from .host_dependencies import component_provider, transform_provider
    from .operator_parameters import _COMPONENT, encode_constructor_value
    from .public_normalization import normalize_model_steps
    from .residual_run import residual_operator
    from .steps import _is_split_step, _nested_x_operators
    from .target_capture import has_categorical_target_output

    normalized = normalize_model_steps(pipeline) if isinstance(pipeline, list) else []
    steps = [step for step in normalized if not _is_split_step(step)]
    if not steps or len(steps) + 1 < len(normalized):
        raise ValueError("A native workspace host experiment permits at most one splitter")

    providers: set[str] = set()

    def contains_constructor_component(value: Any) -> bool:
        if isinstance(value, dict):
            marker = value.get(_COMPONENT)
            if set(value) == {_COMPONENT} and isinstance(marker, dict) and marker.get("kind") == "component":
                return True
            return any(contains_constructor_component(item) for item in value.values())
        if isinstance(value, (list, tuple)):
            return any(contains_constructor_component(item) for item in value)
        return False

    def inert(value: Any) -> bool:
        if type(value) is str:
            # Component serialization resolves dotted references.
            return not ("." in value and all(part.isidentifier() for part in value.split(".")))
        if type(value) in (tuple, list):
            return all(inert(item) for item in value)
        return type(value) in (type(None), bool, int, float)

    def check_component(step: Any, *, model: bool = False, structural: bool = False) -> None:
        if not model and isinstance(step, dict) and "auto_transfer_preproc" in step:
            from nirs4all.controllers.data.auto_transfer_preproc import AutoTransferPreprocessingController
            from nirs4all.pipeline.config.generator import OR_KEYWORD, PICK_KEYWORD

            requested = step["auto_transfer_preproc"]
            config = {} if requested is None else requested
            refusal = "Native workspace requires measured AutoTransfer with built-in preprocessings and no callbacks"
            if set(step) != {"auto_transfer_preproc"} or type(config) is not dict:
                raise ValueError(refusal)
            if config.get("applicability_checks") is not None:
                raise ValueError(refusal)
            spec = config.get("preprocessing_spec")
            if spec is not None:
                # The selector reads these canonical generator keys. Keep the
                # candidate list concrete and let the existing DSL lower it.
                if type(spec) is not dict or set(spec) - {OR_KEYWORD, PICK_KEYWORD}:
                    raise ValueError(refusal)
                candidates = spec.get(OR_KEYWORD)
                if type(candidates) is not list or not candidates:
                    raise ValueError(refusal)
                if PICK_KEYWORD in spec and type(spec[PICK_KEYWORD]) is not int:
                    raise ValueError(refusal)

                for candidate in candidates:
                    if not isinstance(candidate, BaseEstimator) or any(callable(value) for value in vars(candidate).values()):
                        raise ValueError(refusal)
                    try:
                        check_component(candidate)
                        params = candidate.get_params(deep=False)
                        if not all(inert(value) for value in params.values()):
                            raise ValueError("Non-inert candidate parameters")
                        json.dumps(params, allow_nan=False)
                    except (TypeError, ValueError) as exc:
                        raise ValueError(refusal) from exc
            for name, value in config.items():
                if type(name) is not str:
                    raise ValueError(refusal)
                if name == "preprocessing_spec":
                    continue
                if name == "metric_weights" and type(value) is dict:
                    if any(type(metric) is not str or type(weight) not in (int, float) for metric, weight in value.items()):
                        raise ValueError(refusal)
                elif type(value) not in (type(None), str, bool, int, float):
                    raise ValueError(refusal)
            _step_to_dsl(step)
            try:
                AutoTransferPreprocessingController()._parse_config(config)  # noqa: SLF001 -- shared selection admission
            except ValueError as exc:
                raise ValueError(f"Native workspace measured {exc}") from exc
            providers.add("sdk-auto-transfer")
            return
        if not model and isinstance(step, dict) and "preprocessing" in step and "fit_on_all" in step:
            transform = step["preprocessing"]
            if isinstance(transform, dict):
                raise ValueError("A native workspace host experiment requires a concrete fit_on_all transform")
            check_component(transform)
            lowered = _step_to_dsl(step)
            if lowered.get("metadata", {}).get("nirs4all_fit_on_all") is not True:
                raise ValueError("A native workspace host experiment requires explicit fit_on_all preprocessing")
            providers.add("sdk-fit-on-all")
            return
        if not model and isinstance(step, dict) and ("feature_augmentation" in step or "concat_transform" in step):
            providers.add("nirs4all.operators.transforms.concat")
            for nested in _nested_x_operators(step):
                check_component(measured_transform_instance(nested), structural=True)
            _step_to_dsl(step)
            return
        if not model and isinstance(step, dict) and "exclude" in step:
            from n4m.roles import NativeSampleFilter

            filters = step["exclude"] if isinstance(step["exclude"], list) else [step["exclude"]]
            if not filters or not all(isinstance(item, NativeSampleFilter) and type(item).__module__.startswith("n4m.") for item in filters):
                raise ValueError("A native workspace host experiment requires measured exclusion filters")
            return
        if not model and _is_augmentation_step(step):
            from nirs4all.controllers.data.sample_augmentation import _augmentation_transformers

            for transformer in _augmentation_transformers(step):
                # Augmenters change only the training cohort. Their Methods
                # role exposes augment(), not a fitted inference transform.
                if not type(transformer).__module__.startswith(("sklearn.", "n4m.")):
                    raise ValueError("A native workspace host experiment requires measured augmentation operators")
            return
        target = isinstance(step, dict) and set(step) == {"y_processing"}
        explicit_x = not model and isinstance(step, dict) and set(step) == {"preprocessing"}
        model_step = isinstance(step, dict) and "model" in step
        if model_step and type(step["model"]) is not ResidualModel:
            component, model = step["model"], True
        elif model_step or (isinstance(step, dict) and set(step) == {"residual"} and type(step["residual"]) in (dict, ResidualModel)):
            component, model = residual_operator([step]), True
        elif explicit_x:
            component = step["preprocessing"]
        else:
            component = step["y_processing"] if target else step
        if model_step and type(component) is dict and component == {"framework": "autogluon"}:
            from .autogluon_estimator import validate_autogluon_host_step

            validate_autogluon_host_step(step)
            providers.add("autogluon")
            return
        if model and type(component) in (DagMLNamedTorchEstimator, DagMLTorchEstimator):
            check_torch(step if model_step else {"model": component}, component)
            return
        if model_step and (factory := framework_factory_provider(component)) is not None:
            check_framework_factory(step, *factory)
            return
        if model_step and (declared := framework_template_provider(component)) is not None:
            check_framework_factory(step, declared[0], None, declared[1])
            return
        if model and type(component) in (MultiOutputClassifier, ClassifierChain):
            params = component.get_params(deep=False)
            member = params.pop("estimator" if "estimator" in params else "base_estimator")  # ClassifierChain before scikit-learn 1.7
            if (not type(member).__module__.startswith("sklearn.") or not isinstance(member, BaseEstimator)
                    or not is_classifier(member) or type(member) in (MultiOutputClassifier, ClassifierChain)):
                raise ValueError("A multi-output classifier requires a concrete scikit-learn classifier")
            if params.get("cv") is not None and (type(params["cv"]) is not int or params["cv"] < 2):
                raise ValueError("A classifier chain requires default or integer CV")
            if model_step and set(step) != {"model"}:
                raise ValueError("A multi-output classifier requires fixed training controls")
            check_inert_config(params, "multi-output classifier parameters")
            check_component(member, model=True, structural=True)
            return
        if model and type(component) in (StackingClassifier, StackingRegressor):
            params = component.get_params(deep=False)
            estimators = params.pop("estimators")
            final_estimator = params.pop("final_estimator")
            if params["cv"] is not None and (type(params["cv"]) is not int or params["cv"] < 2):
                raise ValueError("A native workspace stacking estimator requires default or integer CV")
            check_inert_config(params, "stacking parameters")
            if (type(estimators) is not list or not estimators
                    or any(type(pair) is not tuple or len(pair) != 2 or type(pair[0]) is not str for pair in estimators)):
                raise ValueError("A native workspace stacking estimator requires named concrete estimators")
            members = [item for _, item in estimators]
            if final_estimator is not None:
                members.append(final_estimator)
            matches_task = is_classifier if type(component) is StackingClassifier else is_regressor
            for child in members:
                if (not type(child).__module__.startswith("sklearn.") or not isinstance(child, BaseEstimator)
                        or not matches_task(child)):
                    raise ValueError("A native workspace stacking estimator requires matching scikit-learn models")
                check_component(child, model=True, structural=True)
            if model_step and set(step) != {"model"}:
                raise ValueError("A native workspace stacking estimator requires fixed training controls")
            return
        if model and type(component) is TransformedTargetRegressor:
            if component.func is not None or component.inverse_func is not None:
                raise ValueError("A native workspace TransformedTargetRegressor requires an explicit transformer and no callbacks")
            regressor, transformer = component.regressor, component.transformer
            if (not isinstance(regressor, BaseEstimator) or not is_regressor(regressor)
                    or not isinstance(transformer, BaseEstimator) or not callable(getattr(transformer, "inverse_transform", None))
                    or type(regressor) in (Pipeline, TransformedTargetRegressor)
                    or type(transformer) in (Pipeline, ColumnTransformer)):
                raise ValueError("A native workspace TransformedTargetRegressor requires concrete regressor and invertible transformer objects")
            check_component(regressor, model=True, structural=True)
            check_component({"y_processing": transformer}, structural=True)
            controls = {key: value for key, value in step.items() if key != "model"} if model_step else {}
            for name in ("model_params", "train_params", "refit_params"):
                overrides = controls.get(name)
                if isinstance(overrides, dict) and {"regressor", "transformer", "func", "inverse_func"} & overrides.keys():
                    raise ValueError("A native workspace TransformedTargetRegressor cannot replace its measured components or callbacks")
            check_inert_config(controls, "TransformedTargetRegressor controls")
            if model_step:
                lowered = _step_to_dsl(step)
                if lowered.get("generators") or lowered.get("metadata", {}).get("nirs4all_finetune_params") is not None:
                    raise ValueError("A native workspace TransformedTargetRegressor requires fixed components without model-local tuning")
            return
        if model and type(component) in (MetaModel, ResidualModel):
            overrides = {key: value for key, value in step.items() if key != "model"} if model_step else {}
            controls = {"step": overrides, "finetune_space": component.finetune_space}
            children: tuple[Any, ...]
            if type(component) is MetaModel:
                from nirs4all.operators.models.selection import DiversitySelector, ExplicitModelSelector, TopKByMetricSelector

                selector = component.selector
                if (type(component.stacking_config) is not StackingConfig
                        or selector is not None and type(selector) not in (TopKByMetricSelector, ExplicitModelSelector, DiversitySelector)):
                    raise ValueError("A native workspace MetaModel requires built-in stacking configuration without a custom selector")
                if selector is not None:
                    # The concrete selector is lowered to a DAG selection policy.
                    # The host records its constructor, never a Python selection callback.
                    controls["selector"] = vars(selector)
                    providers.add("sdk-meta-selector")
                controls["source_models"] = component.source_models
                wrapper_provider, children = "sdk-meta-model", (component.model,)
            else:
                controls["gate"] = component.gate
                controls["train_params"] = component.train_params
                wrapper_provider, children = "sdk-residual-model", (component.base, component.learner)
            encoded = encode_constructor_value(controls)
            if contains_constructor_component(encoded):
                raise ValueError("A native workspace host experiment requires fixed components without nested estimators")
            try:
                json.dumps(encoded, allow_nan=False)
            except (TypeError, ValueError) as exc:
                raise ValueError("A native workspace host experiment requires inert wrapper controls") from exc
            for child in children:
                if isinstance(child, (dict, MetaModel, ResidualModel)):
                    raise ValueError("A native workspace host experiment requires a concrete measured estimator in each wrapper role")
                check_component(child, model=True)
            providers.add(wrapper_provider)
            return
        if model and type(component) in (Pipeline, MultimodalRegressor, MultimodalClassifier):
            if model_step:
                overrides = {key: value for key, value in step.items() if key != "model"}
                if contains_constructor_component(encode_constructor_value(overrides)):
                    raise ValueError("A native workspace host experiment requires fixed components without nested estimators")
            if type(component) is Pipeline:
                for _, transform in component.steps[:-1]:
                    check_transform(transform, structural=structural)
                check_component(component.steps[-1][1], model=True, structural=structural)
            else:
                providers.add("sdk-multimodal")
                for encoder in component.transformers.values():
                    check_transform(encoder, structural=structural)
                check_component(component.model, model=True, structural=structural)
            return
        if not model and not target and type(component) is TensorPCA:
            providers.add("sdk-multimodal")
            return
        if not model and not target and type(component) is SequentialFeatureSelector:
            params = component.get_params(deep=False)
            estimator = params.pop("estimator")
            if type(params["cv"]) is not int or params["cv"] < 2:
                raise ValueError("A native workspace sequential selector requires integer CV")
            check_inert_config(params, "sequential feature selection parameters")
            check_component(estimator, model=True, structural=True)
            return
        if not model and not target and type(component) is Pipeline:
            for _, transform in component.steps:
                check_transform(transform, structural=structural)
            return
        if not model and not target and type(component) is ColumnTransformer:
            for _, transform, _ in component.transformers:
                check_transform(transform, structural=structural)
            check_transform(component.remainder, structural=structural)
            return
        if not model and not target and type(component) is RaggedSeriesEncoder:
            from n4m.roles import RaggedSummary

            if type(component.procedure) is not RaggedSummary:
                raise ValueError("Workspace series encoding requires a measured Methods RaggedSummary")
            providers.add(type(component).__module__)
            return
        if not model and type(component) is FrozenTransferTransform:
            providers.add("frozen-transfer")
            fitted = component.fitted
            for transform in ([item for _, item in fitted.steps] if type(fitted) is Pipeline else [fitted]):
                check_component({"y_processing": transform} if target else transform)
            return
        module = type(component).__module__
        if model:
            provider = component_provider(component)
            if provider is not None:
                providers.add(provider)
            elif (
                not module.startswith(("sklearn.", "n4m."))
                or getattr(sys.modules.get(module), "__dict__", {}).get(type(component).__name__) is not type(component)
                or not (is_regressor(component) or is_classifier(component))
            ):
                raise ValueError("A native workspace host experiment requires a measured scikit-learn or Methods estimator")
        else:
            provider = transform_provider(component)
            if provider is not None:
                providers.add(provider)
            if ((provider is None and (
                    not module.startswith(("sklearn.", "n4m."))
                    or getattr(sys.modules.get(module), "__dict__", {}).get(type(component).__name__) is not type(component)
                )) or not callable(getattr(component, "transform", None))
                    or (not explicit_x and (is_regressor(component) or is_classifier(component)))
                    or (target and not has_categorical_target_output(component) and not callable(getattr(component, "inverse_transform", None)))):
                raise ValueError("A native workspace host experiment requires transforms and invertible target processing")
        if isinstance(component, BaseEstimator) and any(
            isinstance(value, BaseEstimator) for value in component.get_params(deep=True).values()
        ):
            raise ValueError("A native workspace host experiment requires fixed components without nested estimators")
        if structural and isinstance(component, BaseEstimator):
            check_inert_config(component.get_params(deep=False), "structural operator parameters")
        if model_step and contains_constructor_component(_step_to_dsl(step)):
            # Use the same parsed constructor and training controls as the DAG.
            # Inspect the inert document before a controller can resolve it.
            raise ValueError("A native workspace host experiment requires fixed components without nested estimators")

    def check_transform(transform: Any, *, structural: bool = False) -> None:
        if transform is None or (isinstance(transform, str) and transform in ("passthrough", "drop")):
            return
        check_component(transform, structural=structural)

    from typing import cast

    from n4m.roles import NativeSampleFilter

    from nirs4all.operators.data.repetition import RepetitionConfig
    from nirs4all.operators.filters.native import NativeRoleFilter
    from nirs4all.pipeline.dagml_bridge import _strict_json_safe

    from .detect import (
        _detect_by_source_branch,
        _detect_duplication_branch,
        _detect_rep_fusion,
        _detect_rep_to_sources_by_source,
        _detect_separation_branch,
        _detect_separation_preproc_concat,
        _detect_source_concat_merge,
    )
    from .framework_estimator import DagMLFrameworkEstimator
    from .host_dependencies import (
        _installed_path,
        _transform_source,
        framework_factory_provider,
        framework_template_provider,
        torch_factory_provider,
    )
    from .named_torch_estimator import DagMLNamedTorchEstimator
    from .operator_parameters import decode_constructor_value
    from .steps import _taggers_from_step
    from .torch_estimator import DagMLTorchEstimator
    from .training_controls import apply_model_training_controls

    def check_inert_config(config: Any, name: str) -> None:
        encoded = encode_constructor_value(config)
        if contains_constructor_component(encoded):
            raise ValueError(f"A native workspace host experiment requires inert {name}")
        try:
            json.dumps(encoded, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"A native workspace host experiment requires inert {name}") from exc

    def check_torch(step: dict[str, Any], component: DagMLTorchEstimator) -> None:
        # Validate raw values before the lowering can encode nested components.
        original = component.get_params(deep=False)
        _strict_json_safe(original, "Torch constructor parameters")
        _strict_json_safe({key: value for key, value in step.items() if key != "model"}, "Torch step controls")
        lowered = _step_to_dsl(step)
        metadata = lowered.get("metadata", {})
        if type(component) is DagMLNamedTorchEstimator and "model_input" not in lowered:
            raise ValueError("Measured Named Torch requires the declared named input profile")
        if lowered.get("generators") or metadata.get("nirs4all_finetune_params") is not None:
            raise ValueError("Measured Torch requires concrete constructor and phase training controls")
        params = decode_constructor_value(lowered["params"])
        for phase in ("FIT_CV", "REFIT"):
            candidate = type(component)(**params)
            apply_model_training_controls(candidate, metadata, phase)
            if candidate.factory_path != component.factory_path or candidate.template_blob != component.template_blob:
                raise ValueError("Measured Torch training controls cannot replace the factory or template")
            if candidate.device not in (None, "cpu"):
                raise ValueError("Measured Torch requires CPU training")
            optimizer = candidate.optimizer
            optimizer_name = optimizer.get("type", "Adam") if isinstance(optimizer, dict) else optimizer
            if (not isinstance(optimizer_name, str) or not optimizer_name.isidentifier()
                    or not isinstance(candidate.loss, str) or not candidate.loss.isidentifier()):
                raise ValueError("Measured Torch requires built-in optimizer and loss names")
            if type(candidate) is DagMLNamedTorchEstimator:
                candidate.validate_configuration()
        factory, template = component.factory_path, component.template_blob
        if (factory is None) == (template is None):
            raise ValueError("Measured Torch requires exactly one factory or declared template")
        if factory is not None:
            if not isinstance(factory, str):
                raise ValueError("Measured Torch requires a dotted Python factory path")
            providers.add(torch_factory_provider(factory))
        elif not isinstance(template, str) or not template:
            raise ValueError("Measured Torch requires a declared template")
        providers.add("torch")

    def check_framework_factory(step: dict[str, Any], framework: str, factory_path: str | None,
                                template: dict[str, Any] | None = None) -> None:
        _strict_json_safe({key: value for key, value in step.items() if key != "model"}, "neural factory controls")
        lowered = _step_to_dsl(step)
        metadata = lowered.get("metadata", {})
        if (lowered.get("generators") or metadata.get("nirs4all_finetune_params") is not None
                or contains_constructor_component(lowered)):
            raise ValueError("Measured neural factories require concrete inert parameters")
        params = decode_constructor_value(lowered["params"])

        def fixed_option(value: Any) -> bool:
            if isinstance(value, (tuple, list)):
                return all(fixed_option(item) for item in value)
            return type(value) in (type(None), bool, int, float, str)

        for phase in ("FIT_CV", "REFIT"):
            candidate = DagMLFrameworkEstimator(**params)
            apply_model_training_controls(candidate, metadata, phase)
            if (candidate.framework != framework or candidate.factory_path != factory_path
                    or candidate.template != template or candidate.template_blob is not None):
                raise ValueError("Measured neural training controls cannot replace the factory or declared template")
            if template is not None and candidate.factory_params:
                raise ValueError("Measured neural templates take no model_params")
            if (not all(fixed_option(option) for option in (candidate.factory_params or {}).values())
                    or candidate.optimizer is not None and (not isinstance(candidate.optimizer, str) or not candidate.optimizer.isidentifier())
                    or candidate.loss is not None and (not isinstance(candidate.loss, str) or not candidate.loss.isidentifier())
                    or candidate.metrics is not None and (
                        not isinstance(candidate.metrics, (tuple, list))
                        or any(not isinstance(metric, str) or not metric.isidentifier() for metric in candidate.metrics)
                    )
                    or any(value is not None for value in (candidate.compile_params, candidate.fit_params,
                                                           candidate.early_stopping, candidate.reduce_lr_on_plateau_params))):
                raise ValueError("Measured neural factories require inert model options and built-in training controls")
        providers.add(framework)
        if template is not None:
            providers.add(f"{framework}-template")

    def measured_transform_instance(value: Any) -> Any:
        if not isinstance(value, type):
            return value
        module = value.__module__
        owner = sys.modules.get(module)
        if owner is None or vars(owner).get(value.__name__) is not value:
            raise ValueError("A native workspace host experiment requires measured transform classes")
        if not module.startswith(("sklearn.", "n4m.")) and (
            not module.startswith("nirs4all.operators.transforms.")
            or _installed_path(owner.__file__, module) != _transform_source(module)
        ):
            raise ValueError("A native workspace host experiment requires measured transform classes")
        return cast(type[Any], value)()

    def branch_transform(spec: dict[str, Any]) -> Any:
        """Check the serialized checkpoint transform before resolving any parameters."""
        from importlib import import_module

        from nirs4all.pipeline.config.component_serialization import deserialize_component

        path, params = spec["class"], spec.get("params", {})
        refusal = "Native workspace requires a measured branch transformer with inert parameters"
        if (set(spec) - {"class", "params"} or type(path) is not str or not path.startswith(("sklearn.", "n4m."))
                or type(params) is not dict or not all(type(k) is str and inert(v) for k, v in params.items())):
            raise ValueError(refusal)
        module, _, name = path.rpartition(".")
        cls = getattr(import_module(module), name, None)
        if (not isinstance(cls, type) or not issubclass(cls, BaseEstimator) or not callable(getattr(cls, "transform", None))
                or not cls.__module__.startswith(("sklearn.", "n4m.")) or hasattr(cls, "predict")):
            raise ValueError(refusal)
        return deserialize_component(spec, strict_imports=True)

    def check_filter(predicate: Any) -> None:
        role = predicate
        if type(predicate) is NativeRoleFilter:
            if any(type(value) not in (str, type(None)) for value in (predicate.reason, predicate.tag_name)):
                raise ValueError("A native workspace host experiment requires measured filter metadata")
            role = predicate.role
        cls = type(role)
        if (not isinstance(role, NativeSampleFilter) or not cls.__module__.startswith("n4m.")
                or getattr(sys.modules.get(cls.__module__), cls.__name__, None) is not cls):
            raise ValueError("A native workspace host experiment requires measured Methods branch and tag filters")
        check_inert_config(role.get_params(deep=False), "Methods filter parameters")

    # The separation detector consults the tag parser, which can resolve
    # serialized filters. Admit concrete filter instances before invoking it.
    measured_tags: set[int] = set()
    for step in steps:
        if isinstance(step, dict) and "tag" in step:
            tag = step["tag"]
            if isinstance(tag, dict):
                if type(tag) is not dict or {"class", "function", "instance"} & tag.keys():
                    raise ValueError("A native workspace host experiment requires measured Methods tag filters")
                tag = list(tag.values())
            for predicate in tag if type(tag) is list else [tag]:
                check_filter(predicate)
            if set(step) != {"tag"} or _taggers_from_step(step) is None:
                raise ValueError("A native workspace host experiment requires a supported tag step")
            measured_tags.add(id(step))
            providers.add("sdk-tags")

    separation = _detect_separation_branch(normalized) or _detect_separation_preproc_concat(normalized)
    fusion = _detect_by_source_branch(normalized, n_sources) or _detect_duplication_branch(normalized)
    repetition = _detect_rep_fusion(normalized)
    source_repetition = _detect_rep_to_sources_by_source(normalized)
    if source_repetition is not None:
        repetition = source_repetition[0]
    for index, step in enumerate(steps):
        if step is None:
            continue
        terminal = index == len(steps) - 1
        if id(step) in measured_tags and not terminal:
            continue
        if isinstance(step, dict) and set(step) == {"merge_sources"} and not terminal:
            if _detect_source_concat_merge(normalized, n_sources) is None:
                raise ValueError("A native workspace requires a supported full source concatenation before a single model")
            continue
        if isinstance(step, dict) and set(step) == {"merge"} and (
            not terminal or separation is not None or source_repetition is not None or (fusion is not None and fusion[1] == "mean")
        ):
            continue
        if repetition is not None and step is repetition:
            if len(repetition) != 1:
                raise ValueError("A native workspace host experiment requires one repetition keyword per step")
            (config,) = repetition.values()
            if type(config) not in (str, bool, dict, type(None), RepetitionConfig):
                raise ValueError("A native workspace host experiment requires an inert repetition configuration")
            check_inert_config(config.to_dict() if type(config) is RepetitionConfig else config, "repetition configuration")
            RepetitionConfig.from_step_value(config)
            providers.add("sdk-repetition")
            continue
        separation_step = separation is not None and step is separation[0]
        if separation_step and separation is not None:
            criterion = step["branch"]
            if "by_filter" in criterion:
                check_filter(criterion["by_filter"])
            bodies = _branch_body_lists(separation[1])
            providers.add("sdk-separation")
        elif _is_by_source_branch_step(step):
            providers.add("sdk-multimodal")
            bodies = _branch_body_lists(step["branch"].get("steps"))
        else:
            bodies = _duplication_branch_bodies(step, minimum=1)
        if bodies is None:
            check_component(step, model=terminal)
        else:
            for body in bodies:
                for member in body:
                    if member is None:
                        continue
                    if type(member) is dict and "class" in member:
                        member = branch_transform(member)
                    check_component(member, model=isinstance(member, BaseEstimator) and (is_regressor(member) or is_classifier(member)),
                                    structural=separation_step)
    return providers


def installation(providers: Iterable[str] = ()) -> dict[str, Any]:
    """Describe the Python controller files Core must measure without invoking them."""
    import dag_ml._dag_ml as dag_native
    import n4m

    from nirs4all.api import result
    from nirs4all.pipeline.bundle import loader

    from . import general_archive, node_runner
    from .host_dependencies import _package_metadata, provider_files

    files = {
        "sdk-controller": node_runner.__file__, "sdk-result": result.__file__,
        "dag-ml": dag_native.__file__, "n4m": n4m.library_path(),
        "host-archive": general_archive.__file__, "host-workspace": __file__, "bundle-loader": loader.__file__,
    }
    extensions = set(providers)
    if "sdk-ranked-refits" in extensions:
        from . import ranked_refit

        files["sdk-ranked-refits"] = ranked_refit.__file__
        extensions.remove("sdk-ranked-refits")
    if "sdk-multimodal" in extensions:
        from nirs4all.operators.models import multimodal

        from . import multimodal_contracts

        files.update({"sdk-multimodal": multimodal.__file__, "sdk-multimodal-contracts": multimodal_contracts.__file__})
        extensions.remove("sdk-multimodal")
    if "frozen-transfer" in extensions:
        from nirs4all.api import general_transfer

        files["sdk-transfer"] = general_transfer.__file__
        extensions.remove("frozen-transfer")
    if "sdk-auto-transfer" in extensions:
        from nirs4all.analysis import presets, results, selector, transfer_metrics, transfer_utils
        from nirs4all.api import catalog
        from nirs4all.controllers.data import auto_transfer_preproc

        from . import auto_transfer, methods_operands
        from .host_dependencies import transform_provider

        files.update({
            "sdk-auto-transfer": auto_transfer.__file__, "sdk-transfer-controller": auto_transfer_preproc.__file__,
            "sdk-transfer-selector": selector.__file__, "sdk-transfer-presets": presets.__file__,
            "sdk-transfer-results": results.__file__, "sdk-transfer-utils": transfer_utils.__file__,
            "sdk-transfer-metrics": transfer_metrics.__file__, "sdk-transfer-catalog": catalog.__file__,
            "sdk-transfer-operands": methods_operands.__file__,
        })
        extensions.update(
            provider for transform in transfer_utils.get_base_preprocessings().values()
            if (provider := transform_provider(transform)) is not None
        )
        extensions.remove("sdk-auto-transfer")
    if extensions.intersection({"sdk-meta-model", "sdk-residual-model", "sdk-fit-on-all", "sdk-separation", "sdk-repetition"}):
        from . import run_paths

        files["sdk-composite-run-paths"] = run_paths.__file__
    if extensions.intersection({"sdk-separation", "sdk-tags"}):
        from nirs4all.operators.filters import native

        files["sdk-native-filter-wrapper"] = native.__file__
    if extensions.intersection({"sdk-separation", "sdk-repetition"}):
        from . import detect

        files["sdk-structural-detect"] = detect.__file__
    if "sdk-separation" in extensions:
        from . import filter_routing

        files["sdk-separation"] = filter_routing.__file__
        extensions.remove("sdk-separation")
    if "sdk-tags" in extensions:
        from nirs4all.controllers.data import tag

        from . import steps

        files.update({"sdk-tags": tag.__file__, "sdk-structural-steps": steps.__file__})
        extensions.remove("sdk-tags")
    if "sdk-repetition" in extensions:
        from nirs4all.operators.data import repetition

        files["sdk-repetition"] = repetition.__file__
        extensions.remove("sdk-repetition")
    if "sdk-meta-model" in extensions:
        from nirs4all.operators.models import meta

        files["sdk-meta-model"] = meta.__file__
        extensions.remove("sdk-meta-model")
    if "sdk-meta-selector" in extensions:
        from nirs4all.operators.models import selection

        files["sdk-meta-selector"] = selection.__file__
        extensions.remove("sdk-meta-selector")
    if "sdk-residual-model" in extensions:
        from nirs4all.operators.models import residual

        from . import residual_run

        files.update({"sdk-residual-model": residual.__file__, "sdk-residual-run": residual_run.__file__})
        extensions.remove("sdk-residual-model")
    if "sdk-fit-on-all" in extensions:
        from nirs4all.pipeline import dagml_bridge

        files["sdk-fit-on-all"] = dagml_bridge.__file__
        extensions.remove("sdk-fit-on-all")
    files.update(provider_files(extensions))
    for package in ("scikit-learn", "numpy", "scipy", "joblib"):
        files[package] = _package_metadata(package)
    return {
        "runtime": "python", "executable": str(Path(sys.executable).resolve(strict=True)),
        "components": [{"id": name, "path": str(Path(file).resolve(strict=True))} for name, file in files.items()],
    }


def _measurable(names: set[str]) -> bool:
    try:
        installation(names)
    except ValueError:
        return False
    return True


def host_providers(steps: Any, *, n_sources: int = 1, checked: Iterable[str] = ()) -> tuple[set[str], set[str]]:
    """Name what Core must measure for one recipe, and the modules it cannot measure.

    Components outside the closed profiles are the caller's own code or another
    build of an optional package. Their source files and wheels identify them.
    """
    from .host_dependencies import caller_providers

    profiles: set[str] = set()
    try:
        profiles = check_host_pipeline(steps, n_sources=n_sources)
        if profiles <= set(checked) or _measurable(profiles):
            return profiles, set()
    except ValueError:
        pass
    known = {name for name in profiles if _measurable({name})}
    # AutoGluon is a namespace package: its predictor lives in one submodule.
    packages = {"autogluon.tabular" if name == "autogluon" else name for name in profiles - known}
    providers, unmeasured = caller_providers(steps, packages)
    return providers | known, unmeasured


def measure_host_installation(path: Path, identity: dict[str, Any], providers: set[str]) -> None:
    """Pin installed controllers before any estimator is fitted."""
    from .host_dependencies import runtime_inventory, with_releases
    from .native_workspace_projection import RUN_ATTEMPT

    # All recipes of one run use the code loaded for the first one, also when its file changes between two recipes.
    first = (RUN_ATTEMPT.get() or {}).setdefault("measured", {})
    names = tuple(sorted(providers))
    if names not in first:
        files = with_releases(installation(names))
        first[names] = {"installation": files, "result": runtime_inventory(path, files)}
    identity.update(first[names], python_providers=list(names))


_SESSION_CLASSES = ("The saved model was trained in another script or session, or before a change of this one. Your classes of the present "
                    "one are used, and their code cannot be compared. Put them in a module to have it checked.")


def _match_installation(path: Path, run_id: str, providers: Iterable[str], pin: dict[str, Any]) -> str:
    """Compare the installed files with those that trained the model. Return the digest of the stored run.

    Other releases of the packages give a warning that names them. A component
    of the caller whose source changed would compute something else, so it is refused.
    """
    from nirs4all_core import native_workspace

    from .host_dependencies import is_caller_source, with_releases

    try:
        current = installation(providers)
    except ValueError:
        # Core names what is missing now. Loading the model fails later if it needs it.
        current = installation(name for name in providers if _measurable({name}))
    current = with_releases(current)
    checked = native_workspace(path, "verify_installations", read_only=True, run_id=run_id, installations=[current],
                               report_changes=True, **pin)["result"]
    files = {item["id"]: item["path"] for item in current["components"]}
    releases = [item["version"] for item in (current, *current["components"]) if "version" in item]
    installed = dict(release.rsplit(" ", 1) for release in releases)
    differences = {}
    for change in checked["changes"]:
        name, trained, now = change["id"], change["trained"], change["installed"]
        if is_caller_source(name) and trained is None:
            module = name.partition(":")[2]
            if module == "__main__":
                warnings.warn(_SESSION_CLASSES, UserWarning, stacklevel=2)
                continue
            if change["status"] == "missing":
                raise ValueError(f"The saved model uses your module {module!r}, which was not found. Add its folder to the Python path")
            raise ValueError(f"The saved model uses your module {module!r}, and its source file changed after the training: "
                             f"{files[name]}. Restore that version of the file, or train the model again")
        if name == "platform":
            differences[name] = f"{trained} -> {now}"
            continue
        name, _, version = (trained or now or name).rpartition(" ")
        if trained and name not in installed:
            differences[name] = f"{trained} -> not installed"
        elif trained and installed[name] != version:
            differences[name] = f"{trained} -> {installed[name]}"
        else:
            differences.setdefault(name or change["id"], f"{trained or now or change['id']} (other files)")
    if differences:
        warnings.warn("The saved model was trained with other package versions: " + ", ".join(differences.values())
                      + ". Its predictions can differ. Train it again to use the installed versions.", UserWarning, stacklevel=2)
    return str(checked["package_sha256"])


def _composite_replay(manifest: dict[str, Any]) -> dict[str, Any] | None:
    """Identify the single composite output declared by the producing run."""
    declared = [manifest[key] for key in ("stacking_replay", "residual_replay", "fusion_replay", "separation_replay") if key in manifest]
    if not declared:
        return None
    if len(declared) != 1 or not isinstance(declared[0], dict) or not declared[0].get("producer_node"):
        raise ValueError("Missing or ambiguous captured replay descriptor")
    replay = declared[0]
    if (("learner_producer_node" in replay) != ("residual_replay" in manifest)
            or ("input_layout" in replay) != ("fusion_replay" in manifest)
            or (replay.get("kind") == "by_metadata_concat") != ("separation_replay" in manifest)):
        raise ValueError("Inconsistent captured replay descriptor")
    return replay


def _named_outputs(path: Path, run_id: str, winner: str, lock: str, *, ranked: bool = False) -> list[dict[str, Any]]:
    """Derive every retained output from the original native captures before hydration."""
    from .attested_by_source import validate_source_archive_before_model
    from .general_archive import initial_refit_package
    from .host_container import open_n4a_source

    with open_n4a_source(path) as source:
        archive = source.require_host()
        manifest = archive.bundle_manifest or {}
        if ranked:
            from .ranked_refit import ranked_outputs

            if manifest.get("dagml_run_id") != run_id or manifest.get("dagml_selected_variant_id") != winner:
                raise ValueError("Python REFIT archive does not identify this ranked selection")
            return [{
                "output_binding_id": item["output_binding_id"], "artifact_id": item["artifact_id"],
                "variant_id": item["variant_id"], "producer_port": item["producer_port"],
                "controller_id": item["controller_id"], "controller_version": item["controller_version"],
                "requirement": {"node": item["producer_node"], "runtime": "python", "lock_sha256": lock},
            } for item in ranked_outputs(manifest)]
        topology = manifest.get("dagml_independent_output_topology") or {}
        if (manifest.get("source_type") != "dagml_native" or manifest.get("dagml_run_id") != run_id
                or manifest.get("dagml_native_export_shape") != "independent_by_source_multi"
                or topology.get("kind") != "independent_by_source" or "dagml_selected_source" in manifest):
            raise ValueError("Python REFIT archive does not identify this independent output set")
        initial = initial_refit_package(archive, manifest)
        capture = validate_source_archive_before_model(archive, manifest)

    outputs: list[dict[str, Any]] = []

    def bind(package: dict[str, Any], item: dict[str, Any], variant: str, binding: dict[str, Any], artifact: str, controller_id: str) -> None:
        version = package["effective_plan"]["controller_manifests"][controller_id]["controller_version"]
        outputs.append({
            "output_binding_id": item["output_binding_id"], "artifact_id": artifact,
            "variant_id": variant, "producer_port": binding["port_name"],
            "controller_id": controller_id, "controller_version": version,
            "requirement": {"node": binding["node_id"], "runtime": "python", "lock_sha256": lock},
        })

    if initial is not None:
        if initial["variant_id"] != winner:
            raise ValueError("Independent initial REFIT belongs to a different variant")
        records = {a["record"]["node_id"]: a["record"] for a in initial["artifacts"]}
        bindings = {b["node_id"]: b for b in initial["outputs"]}
        for item in topology["outputs"]:
            node = item["producer_node"]
            bind(initial, item, winner, bindings[node], item["dagml_artifact_id"], records[node]["controller_id"])
    else:
        if (not capture or capture["captures"][0]["outcome"]["selected_variant_id"] != winner
                or manifest["dagml_artifact_count"] != len(capture["sidecars"])):
            raise ValueError("Independent source capture does not identify this selection")
        sidecars = {item["artifact_id"]: item for item in capture["sidecars"]}
        for item in topology["ranked_outputs"]:
            member = capture["captures"][item["rank"] - 1]
            binding, = [b for b in member["package"]["output_bindings"] if b["binding_id"] == item["output_id"]]
            artifact = item["artifact_id"]
            bind(member["package"], item, member["outcome"]["selected_variant_id"], binding, artifact, sidecars[artifact]["controller_id"])
    return outputs


def _check_archive(path: Path, run_id: str, producer: str, variant: str, *, replay: dict[str, Any] | None = None) -> None:
    """Check the inert SDK manifest before accepting or loading the fitted state."""
    from nirs4all import inspect_n4a

    from .native_results import _fusion_member_ids, _residual_member_ids, _separation_members, _separation_routing
    from .node_runner import _artifact_id

    inventory = inspect_n4a(path, include_host_json=True)
    manifests = [d["json"] for d in inventory["documents"] if d["role"] == "bundle_manifest"]
    manifest = manifests[0] if len(manifests) == 1 else {}
    if manifest.get("source_type") != "dagml_native" or manifest.get("dagml_run_id") != run_id:
        raise ValueError("Python REFIT archive does not identify this run and artifact")
    if replay is not None and replay.get("producer_node") != producer:
        raise ValueError("Python REFIT archive does not identify the measured producer")
    if replay is not None and replay.get("kind") == "by_metadata_concat":
        partitions = _separation_members(replay, variant)
        if (manifest.get("dagml_native_export_shape") != "by_metadata_concat" or manifest.get("dagml_artifact_count") != len(partitions)
                or manifest.get("dagml_separation_replay") != replay
                or manifest.get("partitioner_routing") != _separation_routing(replay["metadata_key"], partitions)
                or any(key in manifest for key in ("dagml_stacking_replay", "dagml_residual_replay", "dagml_fusion_replay"))):
            raise ValueError("Python REFIT archive does not identify the captured metadata partitions")
        return
    if "dagml_separation_replay" in manifest:
        raise ValueError("Unexpected metadata partitions in the Python REFIT archive")
    if replay is not None and "input_layout" in replay:
        members = _fusion_member_ids(replay, variant)
        shape = "by_source_fusion_mean" if replay["input_layout"] == "by_source" else "branch_fusion_mean"
        if (manifest.get("dagml_native_export_shape") != shape or manifest.get("dagml_artifact_count") != len(members)
                or manifest.get("dagml_fusion_artifact_ids") != members or manifest.get("dagml_fusion_replay") != replay
                or "dagml_stacking_replay" in manifest or "dagml_residual_replay" in manifest):
            raise ValueError("Python REFIT archive does not identify the captured fusion dependencies")
        return
    if "dagml_fusion_replay" in manifest or "dagml_fusion_artifact_ids" in manifest:
        raise ValueError("Unexpected fusion dependencies in the Python REFIT archive")
    if replay is not None and "learner_producer_node" in replay:
        members = _residual_member_ids(replay, variant)
        shape = "residual_prediction_features" if len(members) > 2 else "residual_base_plus_learner"
        if (manifest.get("dagml_native_export_shape") != shape or manifest.get("dagml_artifact_count") != len(members)
                or manifest.get("dagml_residual_artifact_ids") != members or manifest.get("dagml_residual_replay") != replay
                or "dagml_stacking_replay" in manifest):
            raise ValueError("Python REFIT archive does not identify the captured residual dependencies")
        return
    artifact_id = _artifact_id(producer, variant)
    if "dagml_residual_replay" in manifest:
        raise ValueError("Unexpected residual dependencies in the Python REFIT archive")
    if replay is None:
        if (manifest.get("dagml_artifact_count") != 1 or manifest.get("dagml_artifact_id") != artifact_id
                or "dagml_stacking_replay" in manifest):
            raise ValueError("Python REFIT archive does not identify this run and artifact")
        return
    if replay.get("schema_version") == 2:
        stages = replay.get("stages")
        if not isinstance(stages, list) or len(stages) < 2:
            raise ValueError("Incomplete captured stacking dependencies")
        stage_ids = [stage["meta_artifact_id"] for stage in stages]
        if (manifest.get("dagml_native_export_shape") != "dependent_meta_prediction_chain"
                or manifest.get("dagml_artifact_count") != len(stages[0]["base_producers"]) + len(stages)
                or manifest.get("dagml_stacking_stage_artifact_ids") != stage_ids
                or stage_ids[-1] != artifact_id or manifest.get("dagml_stacking_replay") != replay):
            raise ValueError("Python REFIT archive does not identify the captured stacking dependencies")
        return
    bases = replay.get("base_producers")
    if (replay.get("schema_version") != 1 or not isinstance(bases, list) or not bases
            or manifest.get("dagml_native_export_shape") != "branch_stacking_predictions"
            or manifest.get("dagml_artifact_count") != len(bases) + 1
            or manifest.get("dagml_stacking_base_count") != len(bases)
            or manifest.get("dagml_stacking_meta_artifact_id") != artifact_id
            or replay.get("meta_artifact_id") != artifact_id
            or manifest.get("dagml_stacking_replay") != replay):
        raise ValueError("Python REFIT archive does not identify the captured stacking dependencies")


def _terminal(result: RunResult) -> tuple[str, str, dict[str, Any] | None]:
    """Bind the host serializer to the measured output, including prediction joins."""
    from nirs4all.api.result import _native_multi_stacking_artifacts, _native_stacking_artifacts

    from .native_results import _producer_node_from_artifact_id, _workspace_primary_refit

    artifacts = result._dagml_refit_artifacts
    primary = _workspace_primary_refit(result)
    if primary is not None:
        node = _producer_node_from_artifact_id(primary["artifact_id"])
        if not node:
            raise ValueError("Missing REFIT producer")
        return node, primary["controller_id"], None
    if not artifacts or result._dagml_results_dir is None:
        raise ValueError("Missing captured REFIT artifacts")
    manifest = json.loads((result._dagml_results_dir / "manifest.json").read_bytes())
    replay = _composite_replay(manifest)
    if replay is None:
        raise ValueError("Workspace publication requires one captured terminal model")
    if "learner_producer_node" in replay:
        return replay["producer_node"], "controller:nirs4all.residual", replay
    if "input_layout" in replay:
        return replay["producer_node"], "controller:nirs4all.fusion", replay
    if replay.get("kind") == "by_metadata_concat":
        return replay["producer_node"], "controller:nirs4all.by_metadata", replay
    members = [{**a, "producer_node": _producer_node_from_artifact_id(a["artifact_id"])} for a in artifacts]
    if replay.get("schema_version") == 2:
        chain = _native_multi_stacking_artifacts(manifest, members)
        if chain is not None:
            return replay["producer_node"], chain[1][-1]["controller_id"], replay
    elif replay.get("schema_version") == 1:
        stack = _native_stacking_artifacts(manifest, members)
        if stack is not None:
            return replay["producer_node"], stack[1]["controller_id"], replay
    raise ValueError("Incomplete or ambiguous captured stacking dependencies")


def _entry_identity(experiment: Path, refit: dict[str, Any] | None = None) -> dict[str, Any]:
    """Capture the same immutable experiment reference that Core verifies on import."""
    raw = (experiment / "experiment.json").read_bytes()
    return {"sha256": hashlib.sha256(raw).hexdigest(), "winner_variant_id": json.loads(raw)["winner_variant_id"], "host_refit": refit}


def publish_report(path: Path, measured: dict[str, Any], result: RunResult, header: dict[str, Any], *, inputs: bytes | None = None) -> None:
    """Keep the original score and prediction evidence without serializing Python state."""
    from .cancellation import check_cancellation
    from .native_results import write_workspace_experiment

    check_cancellation()
    with tempfile.TemporaryDirectory(prefix="n4a-report-") as directory:
        experiment = Path(directory) / "experiment"
        run_id = write_workspace_experiment(result, experiment, independent_units=header.pop("independent_units", None),
                                            held_out_label_names=header.pop("held_out_label_names", None),
                                            class_vocabulary=header.get("class_vocabulary"))
        entry = _entry_identity(experiment)
        fields, chains = run_companion(result, header, run_id, entry, parent=measured.get("parent_reference"))
        if inputs is not None:
            attach_inputs(fields, Path(directory), inputs)
        check_cancellation()
        receipt = publish_at_current_revision(path, "import_experiment", expected_workspace_id=measured["workspace_id"],
                                              check=_parent_is_open(path, measured), artifact=str(experiment), **fields)
    _attach_receipt(result, path, run_id, receipt, entry, chains)


def _parent_is_open(path: Path, measured: dict[str, Any]) -> Callable[[int], None] | None:
    parent = measured.get("parent_reference")
    return group_is_open(path, measured["workspace_id"], parent["record_id"]) if parent is not None else None


def publish(path: Path, measured: dict[str, Any], result: RunResult, header: dict[str, Any], *, inputs: bytes | None = None) -> None:
    """Commit a complete result if the project and its open run group still match."""
    from nirs4all_core import native_workspace

    from nirs4all import __version__

    from .cancellation import check_cancellation
    from .host_dependencies import warn_of_changed_files
    from .native_results import write_workspace_experiment

    check_cancellation()
    with tempfile.TemporaryDirectory(prefix="n4a-host-refit-") as directory:
        root = Path(directory)
        retained: list[Any] = []
        from .ranked_refit import CODEC as ranked_codec

        ranked = len(result._dagml_ranked_variants) > 1
        named = bool(result._dagml_source_training_captures) or result._dagml_initial_full_refit_package is not None
        archive = result._dagml_native_export_bundle(root / "model.n4a", "n4a", independent_outputs=named, retain=retained.append)
        # Partition models without a merge have separate scores, so no single
        # measured output describes the archive that routes between them.
        unjoined = any("separation_replay" in item for item in result.per_dataset.values()) and not any(
            report["producer_node"] == "merge:concat" for report in (result._dagml_score_set or {}).get("reports", []))
        if archive is None or unjoined:
            warnings.warn("The workspace keeps the scores and predictions of this run, but not its fitted model: "
                          "this pipeline has no single replayable REFIT."
                          + (" Use result.export() to keep the models of all partitions in one file." if unjoined and archive is not None else ""),
                          UserWarning, stacklevel=2)
            publish_report(path, measured, result, header, inputs=inputs)
            return
        if len(retained) != 1:
            raise ValueError("Workspace publication requires a replayable terminal REFIT")
        with archive.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        descriptor: dict[str, Any] = {"codec": ranked_codec if ranked else _CODEC, "sha256": digest}
        lock = measured["result"]["lock_sha256"]
        replay = None
        if named or ranked:
            if result._dagml_results_dir is None or result._dagml_selected_variant_id is None:
                raise ValueError("Missing selected native experiment for named outputs")
            outputs = _named_outputs(archive, result._dagml_results_dir.name, result._dagml_selected_variant_id, lock, ranked=ranked)
            if ranked and tuple(item["variant_id"] for item in outputs) != result._dagml_ranked_variants:
                raise ValueError("Captured REFITs do not match the ordered DAG selection")
            descriptor["outputs"] = outputs
        else:
            node, controller_id, replay = _terminal(result)
            descriptor.update(controller_id=controller_id, controller_version=__version__,
                              requirement={"node": node, "runtime": "python", "lock_sha256": lock})
        experiment = root / "experiment"
        run_id = write_workspace_experiment(result, experiment, descriptor, replay=replay, independent_units=header.pop("independent_units", None),
                                            held_out_label_names=header.pop("held_out_label_names", None),
                                            class_vocabulary=header.get("class_vocabulary"))
        entry = _entry_identity(experiment, descriptor)
        providers = measured["python_providers"]
        if providers:
            header["provenance"]["python_providers"] = providers
        if measured.get("python_unmeasured_modules"):
            header["provenance"]["python_unmeasured_modules"] = measured["python_unmeasured_modules"]
        fields, chains = run_companion(result, header, run_id, entry, parent=measured.get("parent_reference"))
        if inputs is not None:
            attach_inputs(fields, root, inputs)
        if not named and not ranked:
            _check_archive(archive, run_id, node, entry["winner_variant_id"], replay=replay)
        archive.rename(experiment / "host_state")
        warn_of_changed_files(path, measured)
        check_cancellation()
        receipt = publish_at_current_revision(
            path, "import_host_experiment", expected_workspace_id=measured["workspace_id"], workspace_id=measured["workspace_id"],
            check=_parent_is_open(path, measured), artifact=str(experiment), inventories=[measured["result"]], **fields,
        )
    _attach_receipt(result, path, run_id, receipt, entry, chains)
    # Native export read an independent copy of the captured artifacts. Neither
    # the caller's estimator nor the user-facing result buffers alias this model.
    output_chains = tuple((chain["chain_id"], chain["output_binding_id"]) for chain in chains if "output_binding_id" in chain)
    live = LiveRefit((os.getpid(), path.resolve(), run_id), receipt["workspace_id"], entry["sha256"], digest, retained[0], output_chains)
    result._live_workspace_refit = live
    _live[live.key] = live
    for chain_id, _ in output_chains:
        _live[live.key[0], live.key[1], chain_id] = live


@dataclass
class HostPublication:
    """A completed result that can wait for the other outputs of its recipe before the workspace stores it."""

    publish: Callable[..., None]
    path: Path
    measured: dict[str, Any]
    result: RunResult
    header: dict[str, Any]
    inputs: bytes | None
    context: Context  # It holds the cancellation callback of the training.

    def store(self, parent: dict[str, Any] | None = None) -> None:
        """Write the result, as a member of the open run group ``parent`` if one is given."""
        if parent is not None:
            self.measured["parent_reference"] = parent
            self.header["parent_run_id"] = parent["record_id"]
        from .host_finetune import finetune_results
        from .native_workspace_projection import RUN_ATTEMPT
        from .tuning_adapters import save_objective_tuning_result

        self.context.run(self.publish, self.path, self.measured, self.result, self.header, inputs=self.inputs)
        if (attempt := RUN_ATTEMPT.get()) is not None:
            attempt["stored"] = True
        if self.header["parent_run_id"] is not None:
            for metadata in self.result.per_dataset.values():
                metadata.update(native_run_id=metadata["run_id"], run_id=self.header["parent_run_id"])
        if searches := finetune_results(self.result._dagml_refit_artifacts):
            run_id = next(iter(self.result.per_dataset.values()))["run_id"]
            chains = {row["chain_id"] for row in self.result.predictions._buffer if row.get("chain_id")}
            chain_id = chains.pop() if len(chains) == 1 else None
            for search in searches:
                save_objective_tuning_result(self.path, search, name="finetune_params", metadata=search.trials[0].diagnostics,
                                             run_id=run_id, chain_id=chain_id, check_labels=False)


def _attach_receipt(
    result: RunResult, path: Path, run_id: str, receipt: dict[str, Any], entry: dict[str, Any], chains: list[dict[str, Any]],
) -> None:
    result._workspace_path = path
    for metadata in result.per_dataset.values():
        metadata.update(run_id=run_id, workspace_path=str(path), workspace_id=receipt["workspace_id"],
                        workspace_revision=receipt["revision"], workspace_schema=receipt["schema"])
    locator = {"workspace_id": receipt["workspace_id"], "run_id": run_id, "sha256": entry["sha256"]}
    by_id = {prediction["prediction_id"]: chain for chain in chains for prediction in chain["predictions"]}
    for row in result.predictions._buffer:
        if row["partition"] == "prediction" and row["id"] not in by_id:
            continue  # The unscored rows of several class targets are not stored.
        evidence = row["result_metadata"].get("aggregate_evidence")
        chain = by_id[evidence["source_prediction_id"] if evidence else row["id"]]
        row.update(workspace_path=str(path), chain_id=chain["chain_id"], pipeline_uid=chain["pipeline_id"],
                   model_classname=chain["model_class"], preprocessings=chain["preprocessings"])
        if row["fold_id"] in {"final", "final_agg"}:
            row["best_params"] = deepcopy(chain["best_params"])
        refit = entry.get("host_refit")
        row["result_metadata"]["workspace_run"] = ProducedRun(locator, os.getpid(), path.resolve(), refit["sha256"]) if refit else dict(locator)
        if "output_binding_id" in chain:
            row["result_metadata"]["dagml_projection"]["output_binding_id"] = chain["output_binding_id"]


def _is_retained_projection(entry: dict[str, Any], projection: dict[str, Any], output: str | None) -> bool:
    refit = entry.get("host_refit")
    # A CV row of the winner names the configuration of the REFIT.
    if not refit or projection.get("role") not in ("refit", "crossval") or projection.get("output_binding_id") != output:
        return False
    sources = projection.get("score_provenance") or {}
    if output is not None:
        refit, = [item for item in refit["outputs"] if item["output_binding_id"] == output]
    return projection.get("variant_id") == refit.get("variant_id", entry["winner_variant_id"]) and any(
        link.get("producer_node") == refit["requirement"]["node"]
        and (output is None or link.get("producer_port") == refit["producer_port"])
        for link in (sources.get(partition) or {} for partition in ("train", "test", "val"))
    )


def workspace_selection(source: Any) -> bool:
    """Identify a Core-backed SDK selection without granting permission to load it.

    Any row of a configuration names its final model. Fold models are not stored.
    """
    if not isinstance(source, dict):
        return False
    metadata = source.get("result_metadata")
    if not isinstance(metadata, dict) or "workspace_run" not in metadata:
        return False
    locator = metadata["workspace_run"]
    named = (metadata.get("dagml_projection") or {}).get("output_binding_id")
    if not isinstance(locator, dict) or not source.get("chain_id") or (not named and source["chain_id"] != locator.get("run_id")):
        raise ValueError("Selected prediction has no retained workspace REFIT")
    return True


def chain_locator(source: Any) -> bool:
    """Identify a mapping that only names a chain, as the keyword form does."""
    return isinstance(source, dict) and "chain_id" in source and set(source) <= {"chain_id", "workspace_path"}


@contextmanager
def verified_host_refit(
    path: Path, run_id: str, selection: dict[str, Any] | None = None, *, retrain: bool = False, live: LiveRefit | None = None,
    expected_workspace_id: str | None = None, expected_revision: int | None = None, output: str | None = None, same_session: bool = False,
) -> Iterator[tuple[Path, str, RetainedExperiment]]:
    """Check the stored bytes against a live publication or the installed runtime."""
    from nirs4all_core import native_workspace, open_experiment

    pin = project_pin(expected_workspace_id, expected_revision)
    chain_id = run_id
    binding = None
    if live is not None:
        if pin and pin["expected_workspace_id"] != live.workspace_id:
            raise ValueError("The live model belongs to a different project")
        pin["expected_workspace_id"] = live.workspace_id
        experiment_digest = live.experiment_sha256
        if run_id != live.key[2]:
            binding = dict(live.output_chains)[run_id]
            run_id = live.key[2]
    else:
        record = native_workspace(path, "read_record", read_only=True, profile=PROFILE, record_id=run_id, **pin)
        companion = record["result"]
        # Only the first read checks the revision that a caller requires. The next ones see the same project.
        pin = snapshot_pin(record["workspace_id"], record["revision"])
        if companion is None:
            from nirs4all.workspace.store import WorkspaceStore

            with WorkspaceStore.open_readonly(path) as store:
                store.check_identity(record["workspace_id"], expected_revision)
                pin = store.snapshot()
                chain = store.get_chain(chain_id)
            if chain is not None:
                binding = chain.get("output_binding_id")
                if not binding or "final" not in chain["fold_artifacts"]:
                    raise ValueError(f"Chain has no retained Python host REFIT: {chain_id}")
                run_id = chain["native_run_id"]
                companion = native_workspace(path, "read_record", read_only=True, profile=PROFILE, record_id=run_id, **pin)["result"]
        providers = []
        if companion is not None:
            providers = json.loads(companion["payload_json"])["provenance"].get("python_providers", [])
            if not isinstance(providers, list) or not all(isinstance(item, str) for item in providers):
                raise ValueError("Invalid Python controller list")
        experiment_digest = _match_installation(path, run_id, providers, pin)
        if not same_session and companion is not None and "__main__" in json.loads(companion["payload_json"])["provenance"].get("python_unmeasured_modules", []):
            warnings.warn(_SESSION_CLASSES, UserWarning, stacklevel=6)
    if binding is not None:
        if output is not None and output != binding:
            raise ValueError("Requested output differs from the selected workspace chain")
        output = binding
    with tempfile.TemporaryDirectory(prefix="n4a-host-replay-") as directory:
        root = Path(directory) / "experiment"
        receipt = native_workspace(path, "export_run", read_only=True, run_id=run_id, destination=str(root),
                                   experiment_sha256=experiment_digest, **pin)
        entry = receipt["result"]
        refit = entry.get("host_refit") or {}
        if receipt["workspace_id"] != pin["expected_workspace_id"] or entry["sha256"] != experiment_digest:
            raise ValueError("Workspace experiment changed after installation verification")
        if live is not None and refit.get("sha256") != live.archive_sha256:
            raise ValueError("Workspace archive does not match the live REFIT")
        named = refit.get("outputs")
        from .ranked_refit import CODEC as ranked_codec

        ranked = bool(named) and refit.get("codec") == ranked_codec
        if not ranked and refit.get("codec") != _CODEC:
            raise ValueError("Unsupported Python host REFIT codec")
        if named:
            if retrain:
                if ranked:
                    raise ValueError("Train the original campaign to refit a ranked output")
                raise ValueError("Train the original independent source recipe to refit a named output")
            if ranked and output is None:
                output = named[0]["output_binding_id"]
            if output is None:
                raise ValueError("This workspace run has multiple named outputs. Pass output= to predict.")
            if not any(item["output_binding_id"] == output for item in named):
                raise ValueError(f"Workspace run has no named output {output!r}")
        elif output is not None:
            raise ValueError("This workspace REFIT has no named outputs")
        locator = {"workspace_id": receipt["workspace_id"], "run_id": run_id, "sha256": entry["sha256"]}
        if selection is not None:
            metadata = selection["result_metadata"]
            if (metadata["workspace_run"] != locator or selection.get("chain_id") != chain_id
                    or (named and not binding) or not _is_retained_projection(entry, metadata.get("dagml_projection") or {}, output)):
                raise ValueError("Selected prediction does not identify this retained workspace REFIT and experiment digest")
        experiment = open_experiment(root)
        if experiment.view["manifest"]["host_refit"] != refit:
            raise ValueError("Workspace experiment host REFIT descriptor mismatch")
        archive = root / "host_state"
        manifest = experiment.view["manifest"]
        replay = _composite_replay(manifest)
        if "refit_lineage" in manifest:
            from .node_runner import _artifact_id

            expected = _artifact_id(refit["requirement"]["node"], entry["winner_variant_id"])
            if manifest["refit_lineage"]["artifact"]["id"] != expected:
                raise ValueError("Workspace REFIT lineage does not name the captured artifact")
        if retrain and (replay is not None or "refit_lineage" in manifest):
            raise ValueError("A captured composite REFIT supports prediction only. Train its original recipe for a new model.")
        if named:
            lock = named[0]["requirement"]["lock_sha256"]
            if replay is not None or named != _named_outputs(archive, run_id, entry["winner_variant_id"], lock, ranked=ranked):
                raise ValueError("Named workspace outputs disagree with the original training captures")
        else:
            _check_archive(archive, run_id, refit["requirement"]["node"], entry["winner_variant_id"], replay=replay)
        yield archive, "sha256:" + refit["sha256"], RetainedExperiment(output_binding_id=output, **locator)


def _chain_model_name(path: Path, chain_id: str, verb: str) -> str:
    """Read the name that the run gave to its model. A run with several outputs has no single name."""
    from nirs4all.workspace.store import WorkspaceStore

    from .rt import ChainNotFoundError

    try:
        store = WorkspaceStore.open_readonly(path)
    except FileNotFoundError:
        raise ChainNotFoundError(verb, path, chain_id) from None
    with store:
        chain = store.get_chain(chain_id)
        if chain is None and store.list_pipelines(run_id=chain_id).is_empty():
            raise ChainNotFoundError(verb, path, chain_id)
    return str(chain["model_name"]) if chain else ""


@contextmanager
def open_host_refit(
    path: Path, run_id: str, *, selection: dict[str, Any] | None = None, trust_host_state: bool = False,
    expected_workspace_id: str | None = None, expected_revision: int | None = None, output: str | None = None,
    for_prediction: bool = False, retrain: bool = False,
) -> Iterator[dict[str, Any]]:
    """Resolve one verified predictor to predict, to explain, or to take its recipe for a ``retrain``."""
    from .general_archive import _read_general_archive

    if type(trust_host_state) is not bool:
        raise ValueError("trust_host_state must be a boolean")
    live = None if trust_host_state else _live.get((os.getpid(), path.resolve(), run_id))
    produced = _produced_archive(selection, path)
    # First, because no permission helps for a model that does not exist. This reads the catalogue, not the model.
    model_name = _chain_model_name(path, run_id, "run" if retrain else "predict" if for_prediction else "explain")
    if not trust_host_state and live is None and produced is None:
        raise ValueError(f"Loading a stored model can run Python code. If you trust the workspace {path}, add trust_host_state=True to this call")
    with verified_host_refit(path, run_id, selection, live=live, output=output, retrain=retrain, expected_workspace_id=expected_workspace_id,
                             expected_revision=expected_revision, same_session=produced is not None) as (archive, fingerprint, experiment):
        if not trust_host_state and live is None and fingerprint != produced:
            raise ValueError("The stored model is not the one that this process wrote. Pass trust_host_state=True if you trust it")
        if experiment.output_binding_id is not None and not for_prediction:
            raise ValueError("A named workspace output supports prediction only")
        if selection is not None and not retrain and str(selection.get("fold_id")).removesuffix("_agg") != "final":
            warnings.warn(
                f"The selected row comes from cross-validation (fold_id={selection.get('fold_id')!r}). "
                "Fold models are not stored, so the final model of the same configuration answers.",
                UserWarning, stacklevel=5,
            )
        loaded = _read_general_archive(archive, expected_archive_fingerprint=fingerprint, live_model=live.model if live else None)
        loaded["workspace_source"] = experiment
        loaded["model_name"] = (selection or {}).get("model_name") or model_name
        loaded["source_provenance"] = {
            "source_type": "workspace", "chain_id": run_id, "workspace_id": experiment.workspace_id,
            "run_sha256": experiment.sha256, "artifact_fingerprint": fingerprint,
            "artifact_integrity_verified": loaded["artifact_integrity_verified"],
            "artifact_scope": "full_training_refit", "cv_artifacts_available": False,
        }
        yield loaded


def predict_host_refit(
    path: Path, run_id: str, data: Any, *, selection: dict[str, Any] | None = None, trust_host_state: bool = False,
    expected_workspace_id: str | None = None, expected_revision: int | None = None, output: str | None = None,
) -> tuple[PredictResult, RetainedExperiment]:
    """Replay the exact live model, or explicitly authorize loading the stored archive."""
    from .general_archive import predict_general_archive

    with open_host_refit(path, run_id, selection=selection, trust_host_state=trust_host_state, output=output, for_prediction=True,
                         expected_workspace_id=expected_workspace_id, expected_revision=expected_revision) as loaded:
        experiment = loaded["workspace_source"]
        prediction = predict_general_archive(loaded["source_path"], data, output=experiment.output_binding_id,
                                             expected_archive_fingerprint=loaded["archive_fingerprint"], loaded_archive=loaded)
        prediction.metadata.update(loaded["source_provenance"], workspace_path=str(path))
        return prediction, experiment
