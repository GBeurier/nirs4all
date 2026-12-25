"""Pipeline-step utilities for the dag-ml host backend.

Splitting the cross-validator out, parsing handled ``tag`` steps, applying sibling model
hyperparameters, flattening nested sub-pipelines, and expanding operator-level generators into
concrete pipelines — the step-shaping helpers the run paths share.
"""

from __future__ import annotations

import contextlib
import pydoc
import warnings
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any

from nirs4all.operators._removed_names import current_step
from nirs4all.pipeline.config._generator.keywords import GENERATION_KEYWORDS

from .errors import ONE_RECIPE_EACH, DagMlUnsupported

if TYPE_CHECKING:
    from nirs4all.pipeline.config.pipeline_config import PipelineConfigs


@dataclass(frozen=True)
class DagMlSplitStep:
    """Internal split step with group options and an X-only view for distances."""

    splitter: Any
    group_by: Any = None
    legacy_group: Any = None
    ignore_repetition: bool = False
    group_required: bool | None = None
    aggregation: str = "mean"
    y_aggregation: Any = None
    distance_prefix: tuple[Any, ...] = ()


@dataclass(frozen=True)
class FrozenDagMlSplitStep(DagMlSplitStep):
    """Request-local, identity-keyed folds shared by successive model runs."""

    sample_pool: tuple[int, ...] = ()
    folds: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...] = ()

    def materialized_folds(self, pool: list[int], excluded: set[int]) -> list[tuple[list[int], list[int]]]:
        """Replay captured folds on the same pool or an ordered exclusion subset."""
        kept = set(pool)
        if tuple(pool) != tuple(sample for sample in self.sample_pool if sample in kept):
            raise ValueError("A shared sequential-model FoldSet cannot be reused for a different sample pool")
        return [
            ([sample for sample in train if sample in kept and sample not in excluded],
             [sample for sample in validation if sample in kept])
            for train, validation in self.folds
        ]


@dataclass(frozen=True)
class FoldFileDagMlSplitStep(DagMlSplitStep):
    """A legacy fold file whose entries are dataset sample IDs, not row offsets."""

    fold_file: str = ""


@dataclass(frozen=True)
class AttachedFoldsDagMlSplitStep(FoldFileDagMlSplitStep):
    """The sample IDs that ``SpectroDataset.set_folds`` attached to the dataset, read like those of a fold file."""

    folds: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...] = ()


def _needs_wavelength_injection(operator: Any) -> bool:
    """Bind the host axis for strict physical transforms and native axis roles."""
    if getattr(operator, "_requires_wavelengths", False) is True:
        return True
    from n4m import roles

    return isinstance(operator, (roles.NativeTransformer, roles.NativeAugmenter)) and operator.input_requirements().get("axis") == "required"


def _is_fqn_importable(operator: Any) -> bool:
    """True when ``operator``'s class round-trips through the routing's FQN import (reconstructible class).

    The dag-ml runtime reconstructs every X-transform from its serialized ``module.QualName`` —
    :func:`~nirs4all.pipeline.dagml_bridge._step_to_dsl` emits the FQN and
    :func:`~nirs4all.pipeline.dagml.operator_routing._import_class` re-imports it at fit time. A
    locally-defined class (``__qualname__`` carries ``<locals>``) or one whose module is not importable
    cannot be re-imported, so routing would crash mid-run with an uncaught error. Mirror exactly what the
    runtime does (import the FQN, confirm it resolves to the SAME class) so a non-reconstructible operator
    is caught UP FRONT instead.
    """
    from nirs4all.pipeline.dagml.operator_routing import _import_class
    from nirs4all.pipeline.dagml_bridge import _qualname

    # Mirror ``_qualname``: a step may be a bare CLASS (e.g. ``StandardScaler``) or an INSTANCE; the
    # reconstructible class is the object itself when it is a class, else its type.
    cls = operator if isinstance(operator, type) else type(operator)
    if "<locals>" in cls.__qualname__:
        return False
    try:
        return _import_class(_qualname(operator)) is cls
    except (ImportError, AttributeError, ValueError, TypeError):
        return False


def _params_losslessly_serializable(operator: Any) -> bool:
    """True when ``operator``'s ``get_params()`` survive the routing's JSON round-trip with NO information loss.

    Use the same nested-component encoding as the runtime, without its repr
    fallback. Validate raw constructor leaves before component serialization,
    including those inside ColumnTransformer or Pipeline; a local function must
    not become an unresolved import that is discovered after training starts.
    A bare class carries no constructor parameters in the bridge.
    """
    import json

    if isinstance(operator, type):
        return True
    from .operator_parameters import encode_constructor_value

    try:
        params = operator.get_params(deep=False)
        pending = list(params.values())
        while pending:
            value = pending.pop()
            if isinstance(value, dict):
                pending.extend(value.values())
            elif isinstance(value, (list, tuple)):
                pending.extend(value)
            elif isinstance(value, type):
                json.dumps(encode_constructor_value(value), allow_nan=False)
            elif hasattr(value, "tolist") and type(value).__module__.startswith("numpy"):
                pending.append(value.tolist())
            elif callable(getattr(value, "get_params", None)):
                if not _is_fqn_importable(value):
                    return False
                pending.extend(value.get_params(deep=False).values())
            else:
                json.dumps(encode_constructor_value(value), allow_nan=False)
        json.dumps(encode_constructor_value(params), allow_nan=False)
    except (TypeError, ValueError, ImportError, AttributeError):
        return False
    return True


def _is_routable_transform(operator: Any) -> bool:
    """True when ``operator`` is a sklearn-contract transform the dag-ml X-chain can fit, apply, AND rebuild.

    The X-chain calls ``fit(X, y)`` then ``transform(X)`` on an instance the runtime RECONSTRUCTS from the
    serialized class + ``get_params()``. An operator is routable only when it satisfies all four:

    * has ``fit`` and ``transform`` (sklearn transform contract); and
    * exposes ``get_params`` (sklearn param contract — the routing serializes/re-applies params through it);
      a transform without it serializes empty params and the runtime would re-instantiate it with the bare
      constructor, silently dropping state — refuse it; and
    * its class is FQN-importable (:func:`_is_fqn_importable`) so the runtime can re-import it; and
    * its params are losslessly JSON-serializable (:func:`_params_losslessly_serializable`) so the runtime
      rebuilds it with the SAME values — a non-JSON param (a ``lambda``, a fitted object) would be passed
      as its ``repr`` string and crash in ``fit``.

    An operator missing any of these is handled only by a dedicated (non-sklearn) legacy controller the
    dag-ml path does not implement, or cannot be faithfully reconstructed, so it is unsupported.
    """
    return (
        callable(getattr(operator, "fit", None))
        and callable(getattr(operator, "transform", None))
        and callable(getattr(operator, "get_params", None))
        and _is_fqn_importable(operator)
        and _params_losslessly_serializable(operator)
    )


def _check_x_operator(operator: Any) -> None:
    """Raise a catchable :class:`DagMlUnsupported` for one X-side transform the runtime cannot run/rebuild.

    The single per-operator gate the top-level steps AND the nested ``concat_transform`` /
    ``feature_augmentation`` sub-transforms both pass through, so routability and
    reconstructibility checks are identical wherever a transform is rebuilt.
    """
    if operator is None:
        return
    from nirs4all.pipeline.config.component_serialization import _methods_descriptor
    from nirs4all.pipeline.dagml_bridge import _json_safe_params, _require_imported

    if _methods_descriptor(operator) is not None:
        return
    _require_imported(operator)
    if not _is_routable_transform(operator):
        if isinstance(operator, partial):
            raise DagMlUnsupported(f"functools.partial is not a step. Give the object that it creates, such as {getattr(operator.func, '__name__', 'Step')}(...).")
        if hasattr(operator, "get_params") and not isinstance(operator, type):
            try:
                _json_safe_params(operator)
            except NotImplementedError as error:
                raise DagMlUnsupported(str(error)) from None
        raise DagMlUnsupported(
            f"engine='dag-ml' cannot route {type(operator).__name__} — it is not a reconstructible "
            "sklearn-contract transform (needs fit/transform/get_params, an importable class, and "
            "JSON-serializable params) and requires a custom controller the dag-ml path does not "
            "implement."
        )


def _flatten_nested_operations(operations: Any) -> list[Any]:
    """Every transform instance inside a ``concat_transform``/``feature_augmentation`` ops spec, at ANY depth.

    Mirrors :func:`~nirs4all.operators.transforms.concat._build_operation` exactly: a ``list`` is a CHAIN
    whose members are each themselves an operation (recursed), so a transform nested inside a chain inside a
    chain (``[[A, [B]]]``) is reconstructed + fit by ``FeatureConcat`` just like a top-level one — and must
    be checked. ``None`` (the raw pass-through layer) lowers to sklearn ``"passthrough"`` and is skipped; a
    ``dict`` is a nested ``concat_transform`` (a 3D concat-of-concat) the bridge rejects on its own, so it is
    not a flat fittable transform here and is skipped.
    """
    flat: list[Any] = []
    for operation in operations:
        if isinstance(operation, list):
            flat.extend(_flatten_nested_operations(operation))
        elif operation is not None and not isinstance(operation, dict):
            flat.append(operation)
    return flat


def _nested_x_operators(step: dict[str, Any]) -> list[Any]:
    """The X-side transform instances NESTED inside a ``concat_transform`` / ``feature_augmentation`` step.

    ``FeatureConcat`` reconstructs and FITS each of these (the same serialize → import → ``cls(**params)``
    round-trip as a bare transform), so they need the SAME checks — but they ride inside a dict step the
    top-level loop skips. Recursively walks the supported list / chain (nested-list) forms here
    (:func:`_flatten_nested_operations`, matching :func:`~nirs4all.operators.transforms.concat._build_operation`):

    * ``{"concat_transform": [op, [chain...], ...]}`` or the ``{"concat_transform": {"operations": [...]}}``
      dict form; and
    * ``{"feature_augmentation": op}`` / ``{"feature_augmentation": [op, ...]}``.

    Unhandled shapes (a generator dict, a ``name``/``source_processing`` selector, an empty/None config)
    are left to the bridge's own fail-loud lowering; this only extracts the transform instances (at every
    nesting level) so a non-reconstructible op nested among them is caught up front.
    """
    if "concat_transform" in step:
        config = step["concat_transform"]
        operations = config.get("operations") if isinstance(config, dict) else config
    else:  # feature_augmentation
        operations = step["feature_augmentation"]
    if operations is None:
        return []
    if not isinstance(operations, list):
        operations = [operations]
    return _flatten_nested_operations(operations)


def _assert_supported_operators(steps: list[Any]) -> None:
    """Reject UP FRONT the transform-side operators the dag-ml X-chain cannot run (catchable fallback).

    Inspects the X-side transform operators (never the model — a structurally valid model that fails
    numerically at fit, e.g. ``PLSRegression`` with too many components, is a REAL bug that must propagate,
    not a coverage gap). For each it converts the recognizable unsupported shapes to
    :class:`DagMlUnsupported` so :func:`run.run`'s fallback redirects them to the legacy engine:

    * a NON-sklearn / non-reconstructible custom operator (:func:`_is_routable_transform` is false) — the
      dag-ml X-chain has no controller for it, or the runtime cannot rebuild it faithfully.

    Both the BARE transform steps AND the transforms NESTED inside ``concat_transform`` /
    ``feature_augmentation`` (which ``FeatureConcat`` reconstructs + fits, :func:`_nested_x_operators`) are
    checked, so an unsupported op anywhere — top-level or nested — raises a catchable error before any
    ``estimator.fit`` reaches the runtime. Applied to EVERY leaf/body lowerer (the simple/native/repetition
    paths AND each branch body, augmentation rest, and rep-fusion body).
    """
    for operator in steps:
        if isinstance(operator, dict):
            # A keyword dict the bridge handles structurally (model / y_processing / …) is validated by its
            # own lowering path; but concat_transform / feature_augmentation CARRY X-side transforms that
            # FeatureConcat fits — recurse into those.
            if "preprocessing" in operator:
                # The plain legacy alias ``{"preprocessing": transform}`` is
                # lowered as a normal X transform.  Policy-bearing variants
                # remain a bridge boundary and must not bypass this routability
                # check on their way to a native execution.
                if set(operator) <= {"preprocessing", "force_layout", "fit_on_all"} and operator.get("force_layout", "2d") == "2d":
                    _check_x_operator(operator["preprocessing"])
                continue
            if "concat_transform" in operator or "feature_augmentation" in operator:
                for nested in _nested_x_operators(operator):
                    _check_x_operator(nested)
            continue
        _check_x_operator(operator)


def _supported_body_steps(steps: list[Any]) -> list[Any]:
    """Drop ``None`` no-ops and assert the remaining X-side operators are supported — for any body/leaf.

    The single chokepoint every branch body / sub-pipeline / leaf lowerer routes its operator steps
    through, so the top-level guarantees hold uniformly: a ``None`` (identity no-op) is dropped everywhere
    legacy skips it (NOT lowered to a ``builtins.NoneType`` node), and a
    non-reconstructible transform anywhere raises a catchable :class:`DagMlUnsupported`. Returns the
    cleaned (``None``-free) step list the caller lowers.
    """
    cleaned = [step for step in steps if step is not None]
    _assert_supported_operators(cleaned)
    return cleaned


def _dict_split_step(step: Any) -> DagMlSplitStep | None:
    """Parse ``{"split": splitter, "group_by": ...}`` syntax for the dag-ml bridge."""
    if not isinstance(step, dict) or "split" not in step:
        return None
    splitter = step.get("split")
    if isinstance(splitter, str):
        from pathlib import Path

        from nirs4all.controllers.splitters.fold_file_loader import FoldFileParser

        if Path(splitter).suffix.lower() in FoldFileParser.SUPPORTED_EXTENSIONS:
            return FoldFileDagMlSplitStep(splitter=splitter, fold_file=splitter, group_by=step.get("group_by"), legacy_group=step.get("group"))
    if not _has_split_method(splitter):
        return None
    return DagMlSplitStep(
        splitter=splitter,
        group_by=step.get("group_by"),
        legacy_group=step.get("group"),
        ignore_repetition=bool(step.get("ignore_repetition", False)),
        group_required=step.get("group_required") if "group_required" in step else None,
        aggregation=str(step.get("aggregation", "mean")),
        y_aggregation=step.get("y_aggregation"),
    )


def _has_split_method(step: Any) -> bool:
    """Return True only for splitter-like objects, not string class paths."""
    if isinstance(step, (str, bytes, bytearray)):
        return False
    return callable(getattr(step, "split", None)) and not (callable(getattr(step, "fit", None)) and callable(getattr(step, "transform", None)))


def _is_split_step(step: Any) -> bool:
    """Whether ``step`` is a public or internal cross-validator step."""
    if isinstance(step, DagMlSplitStep):
        return True
    if _dict_split_step(step) is not None:
        return True
    return _has_split_method(step)


def _uses_split_features(splitter: Any) -> bool:
    """Built-in sklearn CV policies use counts, labels and groups. Subclasses may inspect X."""
    from sklearn import model_selection

    if splitter is None or isinstance(splitter, (FrozenDagMlSplitStep, FoldFileDagMlSplitStep)):
        return False
    operator = splitter.splitter if isinstance(splitter, DagMlSplitStep) else splitter
    return getattr(model_selection, type(operator).__name__, None) is not type(operator)


def _with_distance_prefix(splitter: Any, prefix: list[Any]) -> Any:
    """Keep the ordered X steps for distances and leave the full model pipeline intact."""
    from n4m import roles
    from n4m.model_selection.splitters import SPXY, KennardStone

    operator = splitter.splitter if isinstance(splitter, DagMlSplitStep) else splitter
    # Procedural Methods holdouts return one pair. Their role equivalents
    # yield pairs and accept the SDK's single-target vector for SPXY.
    role = {KennardStone: roles.KennardStone, SPXY: roles.SPXY}.get(type(operator))
    if role is not None:
        operator = role(**operator.get_params())
        splitter = replace(splitter, splitter=operator) if isinstance(splitter, DagMlSplitStep) else operator
    if not _uses_split_features(splitter):
        return splitter
    transforms = tuple(step for step in prefix if not (isinstance(step, dict) and ("y_processing" in step or "tag" in step)))
    if not transforms:
        return splitter
    if isinstance(splitter, DagMlSplitStep):
        return replace(splitter, distance_prefix=transforms)
    return DagMlSplitStep(splitter, distance_prefix=transforms)


def _split_pipeline(pipeline: list[Any]) -> tuple[list[Any], Any]:
    """Separate the cross-validator step (the object exposing ``.split``) from the operator steps.

    A ``None`` step is a no-op / identity (the legacy executor treats it as a pass-through — the
    common ``{"_or_": [None, Scaler()]}`` sweep idiom uses ``None`` for the "no preprocessing"
    variant). The dag-ml bridge would lower it to a ``builtins.NoneType`` node that the runtime
    cannot instantiate, so drop it here: a dropped identity transform yields a numerically identical
    pipeline, exactly the legacy no-op semantic.
    """
    splitter_step: Any | None = None
    splitter_original: Any | None = None
    prefix = []
    for step in pipeline:
        if isinstance(step, DagMlSplitStep):
            splitter_step = step
            splitter_original = step
            break
        parsed = _dict_split_step(step)
        if parsed is not None:
            splitter_step = parsed
            splitter_original = step
            break
        if _has_split_method(step):
            splitter_step = step
            splitter_original = step
            break
        if step is not None:
            prefix.append(step)
    steps = [step for step in pipeline if step is not splitter_original and step is not None]
    if splitter_step is not None and not isinstance(splitter_step, (FrozenDagMlSplitStep, FoldFileDagMlSplitStep)):
        splitter_step = _with_distance_prefix(splitter_step, prefix)
    return steps, splitter_step


def _one_transform_per_target_step(node: Any) -> Any:
    """Write ``{"y_processing": [A, B]}`` as two steps, in every step list of a recipe. They stay one choice of a generator."""
    if isinstance(node, dict):
        return {
            key: [steps[0] if len(steps) == 1 else steps for steps in (_one_transform_per_target_step([item]) for item in value)]
            if key in GENERATION_KEYWORDS and isinstance(value, list) else _one_transform_per_target_step(value)
            for key, value in node.items()
        }
    if not isinstance(node, list):
        return node
    steps = []
    for step in node:
        transforms = step.get("y_processing") if isinstance(step, dict) else None
        steps.extend([{**step, "y_processing": item} for item in transforms] if isinstance(transforms, list) and transforms else [_one_transform_per_target_step(step)])
    return steps


def _operator(step: Any) -> Any:
    """``step``, or the class that it names. Nothing is constructed: a network would draw its random weights."""
    name = step.get("class") if isinstance(step, dict) else step
    if not isinstance(name, str):
        return step
    name = (current_step(name, {}, archive=True) or {"class": name})["class"]  # an old name is read again, with its warning, with the recipe
    if name.startswith("n4m:"):
        from n4m.roles import method_class

        with contextlib.suppress(KeyError, ValueError):
            return method_class(name.removeprefix("n4m:"))
        return step
    return (pydoc.locate(name) if "." in name else None) or step


def _has_model(value: Any) -> bool:
    if isinstance(value, dict) and "class" not in value:
        return "model" in value or any(_has_model(item) for item in value.values())
    return any(_has_model(item) for item in value) if isinstance(value, list) else callable(getattr(_operator(value), "predict", None))


def settle_steps(pipeline: Any) -> Any:
    """Write one step per target transform, and leave out the steps after the last model, which no model reads.

    Raises:
        ValueError: ``y_processing`` or ``exclude`` follows the last model, which would learn the original target or every row.
    """
    if not isinstance(pipeline, list):
        return pipeline
    pipeline = _one_transform_per_target_step(pipeline)
    last = max((index for index, step in enumerate(pipeline) if _has_model(step)), default=len(pipeline))
    settled = pipeline[:last + 1]
    for step in pipeline[last + 1:]:
        operator = _operator(step)
        if isinstance(operator, dict):
            name = next((key for key in ("y_processing", "exclude", "tag", "preprocessing", "concat_transform", "feature_augmentation") if key in operator), None)
        else:
            name = getattr(operator, "__name__", type(operator).__name__) if callable(getattr(operator, "transform", None)) else None
        if name in ("y_processing", "exclude"):
            raise ValueError(f"{name} after the last model has no effect on that model. Place it before the model.")
        if name is None:
            settled.append(step)
        else:
            warnings.warn(f"{name} after the last model has no effect. Place it before the model.", UserWarning, stacklevel=2)
    return settled


def _taggers_from_step(step: Any) -> list[tuple[str, Any]] | None:
    """Parse a handled ``{"tag": SampleFilter}`` step, else return ``None`` for bridge fail-loud."""
    if not isinstance(step, dict) or "tag" not in step:
        return None

    from nirs4all.controllers.data.tag import TagController

    try:
        taggers = TagController()._parse_taggers(step.get("tag", {}))  # noqa: SLF001 - reuse production parsing/name rules
    except (TypeError, ValueError):
        return None
    return taggers or None


# Keys on a step dict that are NOT model hyperparameters (mirrors StepParser.RESERVED_KEYWORDS).
_RESERVED_STEP_KEYS = frozenset(
    {
        "allow_training_rows_in_artifact",
        "fit_inputs",
        "model",
        "model_input",
        "model_params",
        "params",
        "metadata",
        "steps",
        "name",
        "finetune_params",
        "train_params",
        "refit_params",
        "fit_on_all",
        "force_layout",
        "na_policy",
        "fill_value",
        "y_processing",
    }
)


def _apply_framework_factory_params(step: dict[str, Any], params: dict[str, Any]) -> dict[str, Any] | None:
    """Keep generated factory arguments with the model step until DAG lowering.

    A legacy neural factory has no sklearn ``set_params`` method. The bridge
    reconstructs it from its import path and passes ``model_params`` through
    ``ModelFactory.prepare_and_call`` at fit time.
    """
    from .framework_estimator import framework_model_params
    from .torch_estimator import torch_model_params

    spec = torch_model_params(step["model"])
    if spec is None:
        spec = framework_model_params(step["model"])
    if spec is None or "factory_path" not in spec:
        return None
    updated = {key: value for key, value in step.items() if key in _RESERVED_STEP_KEYS}
    updated["model_params"] = {**(step.get("model_params") or {}), **params}
    return updated


def _apply_model_params(steps: list[Any]) -> list[Any]:
    """Apply sibling hyperparameters to the model (e.g. `{"model": PLS(), "n_components": 9}`).

    Generators expand a param sweep into `{"model": M, "<param>": value}` steps; nirs4all applies the
    non-reserved siblings to the model via set_params. We do the same on a clone so concurrent
    variants do not share mutated state.
    """
    from sklearn.base import clone

    out: list[Any] = []
    for step in steps:
        if isinstance(step, dict) and "model" in step:
            from .autogluon_estimator import autogluon_step_estimator

            autogluon = autogluon_step_estimator(step)
            if autogluon is not None:
                out.append({**{key: value for key, value in step.items() if key in _RESERVED_STEP_KEYS and key not in {"params", "model_params"}}, "model": autogluon})
                continue
            params = {key: value for key, value in step.items() if key not in _RESERVED_STEP_KEYS}
            if params:
                factory_step = _apply_framework_factory_params(step, params)
                if factory_step is not None:
                    out.append(factory_step)
                    continue
                model = step["model"]
                # A class-model (e.g. ``PLSRegression`` rather than ``PLSRegression()``) must be
                # instantiated before clone — ``clone`` rejects a class. The expansion path normally
                # instantiates it (:func:`_expand_operator_generators`); this guards the remaining
                # bare-class shape rather than crashing on ``clone(<class>)``.
                if isinstance(model, type):
                    model = model()
                model = clone(model) if hasattr(model, "set_params") else model
                model.set_params(**params)
                step = {key: value for key, value in step.items() if key in _RESERVED_STEP_KEYS}
                step["model"] = model
        out.append(step)
    return out


def _flatten_steps(steps: list[Any]) -> list[Any]:
    """Flatten nested-list pipeline steps into a single top-level step list.

    Operator-level generators expand a stage into a SUB-PIPELINE of steps held inside a list
    (``_cartesian_`` builds ``[[A, B], splitter, model]`` and ``_or_``+``pick`` builds
    ``[[A, B], …]``). The legacy executor flattens such nested lists into consecutive steps; the
    dag-ml bridge lowers one step at a time and would otherwise lower the inner list to a
    ``builtins.list`` node (→ ``make_pipeline([], model)`` crash), so flatten here first.
    """
    out: list[Any] = []
    for step in steps:
        if isinstance(step, list):
            out.extend(_flatten_steps(step))
        else:
            out.append(step)
    return out


def _contains_serialized_component(value: Any) -> bool:
    """Whether a concrete pipeline still carries serialized operator refs."""
    if isinstance(value, str):
        return "." in value
    if isinstance(value, list):
        return any(_contains_serialized_component(item) for item in value)
    if isinstance(value, dict):
        if "class" in value:
            return True
        model = value.get("model")
        if isinstance(model, dict) and "class" in model:
            return True
        return any(_contains_serialized_component(item) for item in value.values())
    return False


def _expand_operator_generators(
    pipeline: list[Any] | PipelineConfigs, *, random_state: int | None = None,
) -> list[list[Any]]:
    """Materialize the same ordered configurations used for labels and selection."""
    from nirs4all.pipeline.config.component_serialization import deserialize_component
    from nirs4all.pipeline.config.pipeline_config import PipelineConfigs

    if isinstance(pipeline, PipelineConfigs):
        configs = pipeline
    elif PipelineConfigs._has_gen_keys(pipeline):
        configs = PipelineConfigs(pipeline, random_state=random_state)
    elif _contains_serialized_component(pipeline):
        return [_flatten_steps(deserialize_component(pipeline))]
    else:
        return [pipeline]
    from .public_normalization import normalize_model_steps

    variants = [_flatten_steps(deserialize_component(steps)) for steps in configs.steps]
    for steps in variants:  # RFECV() or a Pipeline that ends with KMeans() is a step when a choice puts it before the model
        for index, step in enumerate(steps):
            if (not isinstance(step, (dict, type)) and callable(getattr(step, "transform", None)) and callable(getattr(step, "predict", None))
                    and any("model" in later if isinstance(later, dict) else hasattr(later, "predict") for later in steps[index + 1:])):
                steps[index] = {"preprocessing": step}
    return [normalize_model_steps(steps) for steps in variants]


def _restore_networks(variants: list[list[Any]], pipeline: list[Any]) -> list[list[Any]]:
    """Give each variant the networks of the user: an expanded configuration holds only their class name."""
    from .torch_estimator import torch_model_params

    models = [step["model"] for step in pipeline if isinstance(step, dict) and "model" in step]
    for variant in variants:
        steps = [step for step in variant if isinstance(step, dict) and "model" in step]
        for index, step in enumerate(steps):
            if "template_blob" in (torch_model_params(step["model"]) or {}):
                if len(models) != len(steps) or isinstance(models[index], dict):
                    raise DagMlUnsupported(f"Networks do not run as choices. {ONE_RECIPE_EACH}")
                step["model"] = models[index]
    return variants


def _model_name(steps: list[Any]) -> str:
    """The legacy display model_name for the model step (matches ``ModelIdentifierGenerator``).

    Legacy ``extract_core_name`` prefers a user-provided ``name`` on the model step over the class
    name (``name`` > ``function`` > ``class``), so a ``{"name": "RF_Finetuned", "model": RF()}`` step
    surfaces as ``"RF_Finetuned"`` — not ``"RandomForestRegressor"``. We mirror that exact priority
    here so a NAMED model (finetune cases, any explicit ``name``) carries the same model_name on the
    dag-ml engine; an unnamed step falls back to the model class name, byte-identical to legacy. A
    step-level ``_grid_`` sweep over a BARE model CLASS (``{"_grid_": …, "model": PLSRegression}``)
    keeps the class on the step, so the class name is read from the class itself — ``type(<class>)`` is
    the metaclass (``ABCMeta``), which would mis-name the model.
    """
    for step in steps:
        if isinstance(step, dict) and "model" in step:
            name = step.get("name")
            if name:
                return str(name)
            model = step["model"]
            return model.__name__ if isinstance(model, type) else type(model).__name__
    return "model"


def _apply_plain_model_params(steps: list[Any]) -> list[Any]:
    """Apply only the PLAIN (non-generator) sibling hyperparameters to the model, keeping sweeps.

    The native path lowers param-level sweeps (``_range_``/``_log_range_`` siblings, a step-level
    ``_grid_``) to dag-ml ``generators``, so they must stay on the step dict; plain siblings (e.g.
    ``scale=False``) are set on a model clone, exactly like ``_apply_model_params`` but leaving the
    generator specs in place for the bridge to lower. A native step-level ``_grid_`` keyword is kept on
    the step (NOT a per-param sibling, so it is recognized by KEY, not :func:`is_param_generator_spec`).
    """
    from sklearn.base import clone

    from nirs4all.pipeline.dagml_bridge import is_param_generator_spec, step_has_native_grid

    out: list[Any] = []
    for step in steps:
        if isinstance(step, dict) and "model" in step:
            from .autogluon_estimator import autogluon_step_estimator

            autogluon = autogluon_step_estimator(step)
            if autogluon is not None:
                out.append({**{key: value for key, value in step.items() if key in _RESERVED_STEP_KEYS and key not in {"params", "model_params"}}, "model": autogluon})
                continue
            # The step's native `_grid_` key (if any) is kept on the step for the bridge to lower; a
            # per-param `_range_`/`_log_range_` sibling is kept too. Everything else non-reserved is a
            # plain hyperparameter set on the model clone.
            native_grid = step_has_native_grid(step)

            def _is_native_generator_sibling(key: str, value: Any, _native_grid: bool = native_grid) -> bool:
                return (key == "_grid_" and _native_grid) or is_param_generator_spec(value)

            plain = {key: value for key, value in step.items() if key not in _RESERVED_STEP_KEYS and not _is_native_generator_sibling(key, value)}
            if plain:
                factory_step = _apply_framework_factory_params(step, plain)
                if factory_step is not None:
                    for key, value in step.items():
                        if _is_native_generator_sibling(key, value):
                            factory_step[key] = value
                    out.append(factory_step)
                    continue
                model = step["model"]
                # A class-model (e.g. ``PLSRegression`` not ``PLSRegression()``) — common with a step-level
                # ``_grid_`` over a bare class — must be instantiated before ``clone`` (``clone`` rejects a
                # class), mirroring :func:`_apply_model_params`. Without this a bare-class model carrying a
                # plain sibling param (``{"_grid_": …, "model": PLSRegression, "scale": False}``) crashes.
                if isinstance(model, type):
                    model = model()
                model = clone(model) if hasattr(model, "set_params") else model
                model.set_params(**plain)
                kept = {key: value for key, value in step.items() if key in _RESERVED_STEP_KEYS or _is_native_generator_sibling(key, value)}
                kept["model"] = model
                step = kept
        out.append(step)
    return out
