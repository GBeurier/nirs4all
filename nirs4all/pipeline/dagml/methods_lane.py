"""Bind Methods and Python operators to their controllers in one DAG campaign."""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Callable, Mapping
from typing import Any, cast

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from .errors import DagMlUnsupported

NATIVE_METHODS_LANE = "native_methods"
HOST_CALLBACK_LANE = "host_callback"
MIXED_LANES = "mixed"


_METHOD_OPERATOR_PREFIX = "n4m:"
_METHOD_PARAM = "method_id"
# Step option and Core flag: the fitted state of kernel and local models holds training rows.
_ALLOW_TRAINING_ROWS = "allow_training_rows_in_artifact"
_OPERATOR_KEYS = frozenset({"class", "function", "ref", "type", "model", "preprocessing"})


def _role(step: Any) -> Any:
    from nirs4all.pipeline.config.component_serialization import _methods_descriptor, _selector_role

    operator = step.get("model", step.get("preprocessing")) if isinstance(step, dict) else step
    if isinstance(operator, type) and operator.__module__.startswith("n4m.roles"):
        operator = operator()
    if operator is None or _methods_descriptor(operator) is None:
        return None
    if isinstance(step, dict) and "model" in step and step.get("model_params"):
        operator = type(operator)(**{**operator.get_params(deep=False), **step["model_params"]})
    selector = _selector_role(operator)
    if selector is not None:
        params = dict(operator.method_params or {})
        if operator.n_components is not None and "n_components" in selector._param_types:
            params.setdefault("n_components", operator.n_components)
        return selector(**params)
    return operator


def native_params(estimator: Any) -> dict[str, Any]:
    """Typed native parameter values of an n4m role estimator.

    ``None`` leaves the native default, as the n4m Python binding does. A
    value without an exact native representation raises ``ValueError``.
    """

    params: dict[str, Any] = {}
    for name, kind in type(estimator)._param_types.items():
        value = getattr(estimator, name)
        if value is None:
            continue
        params[name] = _native_value(estimator._method_id, name, kind, value)
    return params


def _native_value(method_id: str, name: str, kind: str, value: Any) -> Any:
    def inexact() -> ValueError:
        return ValueError(f"n4m parameter {method_id}.{name}={value!r} has no exact native {kind} value")

    def integral(item: Any) -> int:
        if isinstance(item, bool) or not isinstance(item, (int, float, np.integer, np.floating)) or not float(item).is_integer():
            raise inexact()
        return int(item)

    def finite(item: Any) -> float:
        if isinstance(item, bool) or not isinstance(item, (int, float, np.integer, np.floating)) or not math.isfinite(float(item)):
            raise inexact()
        return float(item)

    if kind == "int":
        return integral(value)
    if kind == "double":
        return finite(value)
    if kind == "bool":
        if not isinstance(value, (bool, np.bool_)):
            raise inexact()
        return bool(value)
    if kind == "enum":
        return str(value)
    items = np.asarray(value).reshape(-1).tolist()
    if kind == "int_array":
        return [integral(item) for item in items]
    if kind == "double_array":
        return [finite(item) for item in items]
    raise inexact()


def lane_record(lane: str, reason: str | None = None) -> dict[str, Any]:
    """The provenance record of the lane one campaign ran on."""

    return {"lane": lane, **({"reason": reason} if reason is not None else {})}


def merge_lane_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """One record for a result assembled from several campaigns."""

    lanes = {record["lane"] for record in records}
    if len(lanes) == 1:
        reasons = {record.get("reason") for record in records}
        return lane_record(lanes.pop(), reasons.pop() if len(reasons) == 1 else None)
    return lane_record(MIXED_LANES)


def record_execution_lane(result: Any, record: Mapping[str, Any]) -> None:
    """Record the lane on every dataset entry of ``result``."""

    for metadata in result.per_dataset.values():
        metadata["execution_lane"] = record["lane"]
        if "reason" in record:
            metadata["execution_lane_reason"] = record["reason"]


def result_lane_record(result: Any) -> dict[str, Any]:
    """The lane record of a single-campaign-family result.

    DAG runs outside the lowered concrete and parameter-sweep paths execute
    their operators through the host callback, so an unrecorded entry is a
    host-callback run.
    """

    return merge_lane_records([lane_record(metadata.get("execution_lane", HOST_CALLBACK_LANE), metadata.get("execution_lane_reason")) for metadata in result.per_dataset.values()])


def _core_joins(dsl: dict[str, Any], chains: int) -> bool:
    """Core joins two or more chains of measured rows before fixed steps. Any other join stays one Python transformer."""
    fixed = not any(step.get("kind") == "generator" or {"_or_", "_cartesian_", "generators"} & set(step)
                    or set(step.get("metadata", {})) - {_ALLOW_TRAINING_ROWS} for step in dsl["pipeline"])
    policies = [binding.get("view_policy", {}) for binding in dsl.get("data_bindings", [])]
    augmented = any({"include_augmented_cv_train_predictions", "include_augmented_refit_predictions"} & set(policy) for policy in policies)
    return chains > 1 and fixed and not augmented


def runs_in_python(steps: list[Any], roles: list[Any], dsl: dict[str, Any], spectro: Any, *, separate_tables: bool = False) -> bool:
    """Whether the n4m steps of a recipe run as Python steps that call n4m, because Core does not take the recipe.

    Core reads one feature table of finite values. It has no binding for a raw source such as images, for separate tables (``separate_tables``: one for each
    fold or for each model), for the table of each source or feature channel, for missing values that a Python step such as an
    imputer fills, for a search that must fit a learned n4m step or a wavelength grid again, for more than one target
    transform, for a multimodal model, which reads its sources apart, or for a target transform, a search or training options on an n4m model.
    """
    from n4m.roles import NativeTransformer

    from nirs4all.operators.models.multimodal import MultimodalClassifier, MultimodalRegressor
    from nirs4all.pipeline.config.component_serialization import _methods_descriptor

    from .methods_operands import runs_as_python_step
    from .steps import _needs_wavelength_injection

    used = [role for role in roles if role is not None]
    if not used or any(isinstance(step, dict) and step.get("fit_inputs") for step in steps) or not all(map(runs_as_python_step, used)):
        return False
    controls = {key for step in _leaves(dsl.get("pipeline", [])) if isinstance(step, dict) for key in step.get("metadata", {})}
    learned = any((_methods_descriptor(role) or {}).get("state_format") != "width" for role in used)
    targets = sum("y_processing" in step for step in steps if isinstance(step, dict))
    model = any(role is not None and isinstance(step, dict) and "model" in step for step, role in zip(steps, roles, strict=True))
    fuses = any(isinstance(step, dict) and isinstance(step.get("model"), (MultimodalClassifier, MultimodalRegressor)) for step in steps)
    # A leading block transformer reads all sources together: Core gets their widths.
    joins_sources = isinstance(roles[0], NativeTransformer) and roles[0].input_requirements()["blocks"] != "none"
    return (separate_tables or fuses or targets > 1 or "nirs4all_upstream_processing_channels" in controls
            or spectro.n_sources > 1 and not joins_sources or not spectro._features.sources
            or "nirs4all_finetune_params" in controls and (learned or any(map(_needs_wavelength_injection, used)))
            or model and bool(targets or controls & {"nirs4all_train_params", "nirs4all_refit_params"})
            or not all(np.isfinite(source._storage.array).all() for source in spectro._features.sources))


def _bind_channels(steps: list[Any], dsl: dict[str, Any]) -> tuple[list[Any], dict[str, Any]]:
    """Expose the bridge's ordered channel chains as native branch nodes."""
    from sklearn.preprocessing import FunctionTransformer

    from nirs4all.operators.transforms.concat import FeatureConcat, _instantiate_operation
    from nirs4all.pipeline.dagml_bridge import _canonical_branch_step, _qualname, _step_to_dsl

    native = dict(dsl)
    bound: list[Any] = []
    canonical = []
    originals = iter(step for step in steps if isinstance(step, dict) and ("model" in step or "y_processing" in step))
    for index, declared in enumerate(native.pop("pipeline")):
        name = f"step{index}"
        if declared.get("class") != _qualname(FeatureConcat):
            node = _canonical_branch_step(declared, name)
            if "metadata" in declared:
                node["metadata"] = declared["metadata"]
            canonical.append(node)
            if "model" in declared or "y_processing" in declared:
                bound.append(next(originals))
            else:
                bound.append(_instantiate_operation({**node["operator"], "params": node["params"]}))
            continue
        branches = []
        for number, operation in enumerate(declared["params"]["operations"]):
            branch = f"{name}:branch{number}"
            body = []
            for part, spec in enumerate(_leaves([operation])):
                if spec is None:
                    spec = _step_to_dsl(FunctionTransformer())
                if "shared_fit_id" in spec:
                    raise ValueError("Methods feature joins require a shared selector fit across processing channels")
                body.append(_canonical_branch_step(spec, f"{branch}:step{part}"))
                bound.append(_instantiate_operation(spec))
            branches.append({"id": branch, "steps": body})
        canonical.append({"id": name, "kind": "concat_transform", "branches": branches})
    native["steps"] = canonical
    return bound, native


def bind_branches(steps: list[Any], dsl: dict[str, Any]) -> tuple[list[Any], dict[str, Any]]:
    """Expose each feature branch as a DAG chain instead of fitting a nested Methods role inside a host transformer."""
    from nirs4all.operators.transforms.concat import FeatureConcat
    from nirs4all.pipeline.dagml_bridge import _qualname

    from .run_paths import DuplicationBranchMergeTransformer
    from .steps import _nested_x_operators

    channels = [step for step in steps if isinstance(step, dict) and {"concat_transform", "feature_augmentation"}.intersection(step)]
    # Feature blocks need independent per-source processing before
    # concatenation. FeatureConcat owns the channel layout in this profile.
    if channels and any(binding["output_representation"] == "feature_block_set" for binding in dsl.get("data_bindings", [])):
        return steps, dsl
    if channels and (any(_role(step) is not None for step in steps) or any(
        _role(item) is not None for step in channels for item in _nested_x_operators(step)
    )):
        joins = [step["params"]["operations"] for step in dsl["pipeline"] if step.get("class") == _qualname(FeatureConcat)]
        return _bind_channels(steps, dsl) if _core_joins(dsl, min(map(len, joins), default=0)) else (steps, dsl)
    if not steps or not isinstance(steps[0], DuplicationBranchMergeTransformer):
        return steps, dsl
    chains = steps[0].authoring_steps
    flat = [item for chain in chains for item in chain]
    if not any(_role(item) is not None for item in [*flat, *steps[1:]]):
        return steps, dsl
    if steps[0].merge_mode != "features" or len(steps) != 2 or not all(chains) or not _core_joins(dsl, len(chains)):
        return steps, dsl
    branches = []
    for index, branch in enumerate(steps[0].branches):
        body = [{"id": f"branch{index}:step{i}", "operator": {"class": item["class"]}, "params": item["params"]} for i, item in enumerate(branch["steps"])]
        branches.append({"id": f"branch{index}", "steps": body})
    native = dict(dsl)
    _, model = native.pop("pipeline")
    native["steps"] = [
        {"id": "join", "kind": "concat_transform", "branches": branches},
        {"id": "model:main", "kind": "model", "operator": model["model"], "params": model["params"],
         **({"metadata": model["metadata"]} if "metadata" in model else {})},
    ]
    return [*flat, steps[1]], native


def _leaves(steps: list[Any]) -> list[Any]:
    """Visit concrete operators in the same order as the DAG generator declaration."""
    result = []
    for step in steps:
        if isinstance(step, dict) and "_or_" in step and isinstance(step["_or_"], list):
            result.extend(_leaves(step["_or_"]))
        elif isinstance(step, dict) and "_cartesian_" in step:
            result.extend(_leaves(step["_cartesian_"]))
        elif isinstance(step, dict) and step.get("kind") == "generator":
            # The canonical DAG form nests alternatives in stages and moves
            # downstream steps into one tail. Bind declarations, never survivors.
            for stage in step.get("stages", [step]):
                for branch in stage["branches"]:
                    result.extend(_leaves(branch["steps"]))
            result.extend(_leaves(step.get("tail", [])))
        elif isinstance(step, list):
            result.extend(_leaves(step))
        else:
            result.append(step)
    return result


def run_cv_refit_lane(
    *,
    steps: list[Any],
    dsl: dict[str, Any],
    envelope: dict[str, Any],
    spectro: Any,
    identity: Any,
    excluded: set[int] | None,
    selection_metric: str,
    refit: bool,
    refit_top_k: int,
    run_callback: Callable[[], dict[str, Any]],
    training_sample_ids: list[str] | None = None,
    separate_tables: bool = False,
) -> dict[str, Any]:
    """Bind each operator once. Host-only campaigns keep the DAG host registry."""
    from n4m.roles import NativeSelector, NativeTransformer

    from .steps import _needs_wavelength_injection, _nested_x_operators

    # FeatureConcat owns the channel layout and any mask shared between
    # channels. Each channel binds its own grid and training view to Core.
    local_search = any(isinstance(step, dict) and step.get("finetune_params") for step in steps)
    multi_source = spectro.n_sources > 1
    channels = [step for step in steps if isinstance(step, dict) and (
        "feature_augmentation" in step or (multi_source and "concat_transform" in step)
    )]
    if channels:
        declared = [_role(step) for step in steps]
        declared.extend(_role(item) for channel in channels for item in _nested_x_operators(channel))
        if (any(role is not None and (multi_source or local_search or isinstance(role, NativeSelector) or _needs_wavelength_injection(role)) for role in declared)
                and all(role is None or isinstance(role, (NativeSelector, NativeTransformer)) for role in declared)
                and not any(isinstance(step, dict) and step.get("fit_inputs") for step in steps)):
            outcome = run_callback()
            outcome["execution_lane"] = lane_record(MIXED_LANES)
            return outcome
    steps, dsl = bind_branches(steps, dsl)
    steps = _leaves(steps)
    roles = [_role(step) for step in steps]
    declarations = [step.get("fit_inputs", {}) if isinstance(step, dict) else {} for step in steps]
    if any(values and role is None for values, role in zip(declarations, roles, strict=True)):
        raise ValueError("fit_inputs requires a Methods node")
    if runs_in_python(steps, roles, dsl, spectro, separate_tables=separate_tables):
        outcome = run_callback()
        outcome["execution_lane"] = lane_record(MIXED_LANES)
        return outcome
    if all(role is None for role in roles):
        outcome = run_callback()
        outcome["execution_lane"] = lane_record(HOST_CALLBACK_LANE)
        return outcome
    if separate_tables:
        raise DagMlUnsupported("Core Methods requires a binding for the distinct per-fold host feature tables")
    from .progress import execution_progress

    observer = execution_progress()
    if observer is not None:
        activity = "selected refit" if training_sample_ids is not None else "cross-validation and refit"
        observer.emit(f"{spectro.name}: Native Methods {activity} in progress")
    outcome = _run_native_methods(
        steps=roles,
        operators=steps,
        declarations=declarations,
        dsl=dsl,
        envelope=envelope,
        spectro=spectro,
        identity=identity,
        selection_metric=selection_metric,
        refit=refit,
        refit_top_k=refit_top_k, training_sample_ids=training_sample_ids,
    )
    if observer is not None:
        observer.emit(f"{spectro.name}: Native Methods computation completed; publishing predictions")
    return outcome


def _run_native_methods(
    *,
    declarations: list[dict[str, Any]],
    steps: list[Any],
    operators: list[Any],
    dsl: dict[str, Any],
    envelope: dict[str, Any],
    spectro: Any,
    identity: Any,
    selection_metric: str,
    refit: bool,
    refit_top_k: int,
    training_sample_ids: list[str] | None = None,
) -> dict[str, Any]:
    import importlib

    from nirs4all.api.general_transfer import bind_transfer_operators
    from nirs4all.pipeline.dagml_bridge import controller_manifests

    from .methods_runtime import resolve_methods_library_path
    from .resolver import MaterializationResolver
    from .resources import current_execution_resources

    hosts = controller_manifests(dsl) if any(role is None for role in steps) else []
    if "steps" in dsl:
        hosts = [m for m in hosts if m["controller_id"] != "controller:nirs4all.feature_join"]
    from .methods_operands import dataset_operands

    if spectro.n_sources == 1 and not spectro._features.sources:
        raise DagMlUnsupported("An n4m filter, or an n4m model that keeps its training rows, reads a table of numbers, and this source has images, series or words. Use another filter or model")
    resolver = MaterializationResolver(spectro, identity)
    sample_ids = list(dict.fromkeys(record["observation_id"] for record in envelope["coordinator_relations"]["records"]))
    x = np.asarray(resolver.resolve_features(sample_ids)["values"], dtype=np.float64)
    target_block = resolver.resolve_targets(resolver.target_sample_ids(sample_ids))
    y = np.asarray(target_block["values"], dtype=np.float64).reshape(len(sample_ids), -1)
    # The same target names the host model controller emits.
    names = target_block.get("target_names", [f"y{index}" for index in range(y.shape[1])] if y.shape[1] > 1 else ["y"])

    from .raw_training_lowerer import _array_content_fingerprint

    native_envelope = {
        **envelope,
        "data_content_fingerprint": _array_content_fingerprint("X", x),
        "target_content_fingerprint": _array_content_fingerprint("y", y),
    }
    operands, bindings = dataset_operands(spectro, identity, sample_ids, x.shape[1], steps, declarations)
    joined = envelope["plan"]["output_representation"] == "feature_block_set" and "blocks" in bindings[0]
    if joined:
        native_envelope["plan"] = {**envelope["plan"], "output_representation": "tabular_numeric"}
    native_dsl, graph, heads = _native_dsl(dsl, steps, native_envelope, hosts, bindings)
    if joined:
        for binding in native_dsl["data_bindings"]:
            binding["source_ids"] = []
            binding["metadata"] = {}
    if training_sample_ids is not None:
        native_dsl.pop("split_invocation", None)
    test_ids = resolver.partition_wire_ids("test")
    if test_ids:
        from .in_process_runner import attach_test_cohort

        if not native_envelope.get("predict_cohort"):
            attach_test_cohort(spectro, graph, native_envelope)
        for binding in native_dsl["data_bindings"]:
            binding.setdefault("view_policy", {})["include_refit_test_view"] = True
        test_x = np.asarray(resolver.resolve_features(test_ids, include_augmented=False)["values"], dtype=np.float64)
        test_y = np.asarray(resolver.resolve_targets(test_ids)["values"], dtype=np.float64).reshape(len(test_ids), -1)
        sample_ids.extend(test_ids)
        x = np.concatenate((x, test_x))
        y = np.concatenate((y, test_y))
    for name, values in (("features", x), ("targets", y)):
        if missing := int((~np.isfinite(values)).any(axis=1).sum()):
            raise ValueError(
                f"The {name} of {missing} of {len(values)} rows hold missing or infinite values, and this recipe runs in n4m, which takes finite values only. "
                "Fill or remove them before the run, for example with na_policy in DatasetConfigs."
            )
    # The heads share X and y as bytes.
    raw = {"operands": operands, "sample_ids": sample_ids, "x": [], "y": None, "target_names": list(names)}
    rows = json.dumps(raw)
    inputs = "{" + ", ".join(f'{json.dumps(f"{head}.x")}: {rows}' for head in heads) + "}"
    import dag_ml

    methods = importlib.import_module("nirs4all_core.methods")
    from .mixed import HostOperators, matrix_bytes
    from .node_runner import collect_cv_searches

    host = HostOperators(graph, resolver, (native_dsl.get("split_invocation") or {}).get("fold_set")) if hosts else None
    if host:
        bind_transfer_operators(host.nodes, operators)
    failure: BaseException | None = None

    def call_host(*args: Any) -> Any:
        nonlocal failure
        try:
            return cast(HostOperators, host)(*args)
        except BaseException as exc:
            failure = exc
            raise

    try:
        payload_json, payloads = methods.run_cv_refit_methods_in_process(
            json.dumps(native_dsl),
            json.dumps(native_envelope),
            inputs,
            resolve_methods_library_path(),
            selection_metric,
            json.dumps(current_execution_resources().to_contract()),
            refit,
            refit_top_k,
            json.dumps(hosts) if hosts else None,
            call_host if host is not None else None,
            matrices=(matrix_bytes(x), matrix_bytes(y)),
            **({"training_sample_ids": training_sample_ids} if training_sample_ids is not None else {}),
        )
    except Exception as exc:
        # The native bridge keeps only the text of an error of a Python step.
        if failure is None:
            raise
        if not isinstance(failure, Exception):  # The user stopped the run.
            raise failure from None
        if isinstance(failure, dag_ml.OperatorFailure):
            if str(failure.__cause__) not in str(exc):  # The comparison went on after it. Something else failed.
                raise
            raise exc from failure.__cause__
        raise exc from failure
    payload = json.loads(payload_json)
    node_results = payload.get("node_results", [])
    return {
        "returncode": 0,
        "stdout": "",
        "results": node_results,
        "model_ids": [node["id"] for node in graph["nodes"] if node["kind"] == "model"],
        "scores": payload.get("scores"),
        "node_timings": payload.get("node_timings", []),
        "residual_gates": payload.get("residual_gates", []),
        "variant_catalog": payload.get("variant_catalog", []),
        "selected_refit_variant_ids": payload.get("selected_refit_variant_ids", []),
        "cv_searches": collect_cv_searches(host.store) if host and not refit else [],
        "execution_lane": lane_record(MIXED_LANES if host and host.calls else NATIVE_METHODS_LANE),
        "refit_artifacts": _host_refit_artifacts(node_results, payloads, graph, resolver, host),
    }


def _native_dsl(dsl: dict[str, Any], steps: list[Any], envelope: dict[str, Any], hosts: list[dict[str, Any]], bindings: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    """Lower the host DSL's steps to ``n4m:<method_id>`` nodes bound at the chain head.

    Returns the native DSL, its compiled graph and the chain head node id.
    """

    import importlib

    import dag_ml
    from n4m import roles

    from nirs4all.pipeline.config.component_serialization import _methods_descriptor

    from .cli_runner import data_bindings_for_nodes

    native = copy.deepcopy(dsl)
    if "steps" in native:
        pipeline: list[Any] = []
        for node in native["steps"]:
            if node["kind"] == "concat_transform":
                pipeline.extend(item for branch in node["branches"] for item in branch["steps"])
            else:
                pipeline.append(node)
    else:
        pipeline = _leaves(native["pipeline"])
    if len(pipeline) != len(steps):
        raise ValueError("native Methods lowering requires one DSL step per pipeline step")
    for position, estimator in enumerate(steps):
        declared = pipeline[position]
        controls = declared.get("metadata", {}) if isinstance(declared, dict) else {}
        if "nirs4all_finetune_params" in controls:
            # The search fits the steps before the model again in each inner fold:
            # Python steps, and fixed, row-wise Methods steps whose entire fitted state is the input width.
            prefix = [_methods_descriptor(role) for role in steps[:position] if role is not None]
            if (estimator is not None or position != len(steps) - 1 or "steps" in native
                    or any(not item or item["state_format"] != "width" or item["roles"] != ["transformer"] for item in prefix)):
                raise ValueError("Adaptive tuning with Methods nodes requires a native nested training profile")
        if estimator is None:
            continue
        if "nirs4all_train_params" in controls or "nirs4all_refit_params" in controls:
            raise ValueError("Methods controllers do not accept Python training controls")
        # The operator is a `ref` so the manifest-derived `n4m:<method_id>`
        # selectors resolve it; every other declared key is preserved.
        lowered = {key: value for key, value in (declared.items() if isinstance(declared, dict) else ()) if key not in _OPERATOR_KEYS}
        reference = f"{_METHOD_OPERATOR_PREFIX}{estimator._method_id}"
        if "operator" in declared:
            lowered["operator"] = reference if declared.get("kind") == "model" else {"ref": reference}
        elif isinstance(declared, dict) and "model" in declared:
            lowered["model"] = reference
        elif isinstance(declared, dict) and "preprocessing" in declared:
            lowered["preprocessing"] = {"ref": reference}
        else:
            lowered["ref"] = reference
        lowered["params"] = {_METHOD_PARAM: estimator._method_id, **native_params(estimator)}
        allowed = controls.pop(_ALLOW_TRAINING_ROWS, False)
        if not controls:
            lowered.pop("metadata", None)
        descriptor = _methods_descriptor(estimator)
        assert descriptor is not None
        if "retains_training_rows" in descriptor["capabilities"]:
            if not allowed:
                raise ValueError(
                    f"{estimator._method_id} keeps its training rows in the fitted model and in every exported archive. "
                    f"Add `{_ALLOW_TRAINING_ROWS}: true` to the model step if these rows may be shared"
                )
            lowered["params"]["unsafe_flags"] = [_ALLOW_TRAINING_ROWS]
        if bindings[position]:
            lowered["params"]["fit_inputs_v1"] = bindings[position]
        declared.clear()
        declared.update(lowered)
    # A y_transform is a floating declaration owned by the host model
    # callback. Preserve it in the model recipe, never bind it to an X port.
    body = native["steps"] if "steps" in native else native["pipeline"]
    targets = [step for step in body if "y_processing" in step or step.get("kind") == "y_transform"]
    if targets:
        models = [step for step in body if "model" in step or step.get("kind") == "model"]
        if len(targets) != 1 or not models or any(
            str(step.get("model", step.get("operator"))).startswith(_METHOD_OPERATOR_PREFIX) for step in models
        ):
            raise ValueError("a Methods graph requires a supported target transformation contract")
        target = targets[0]
        body.remove(target)
        for model in models:
            model.setdefault("metadata", {})["nirs4all_target_transform"] = {
                "kind": "y_transform", "id": "target", "operator": target.get("y_processing", target.get("operator")),
            }
    native.pop("data_bindings", None)
    methods = importlib.import_module("nirs4all_core.methods")
    manifests = dag_ml.derive_controller_manifests(methods.n4m_host_controller_specs(roles.manifest())).to_dict()
    graph = dag_ml.compile_pipeline_dsl_artifact_with_controllers(native, [*manifests, *hosts]).graph.to_dict()
    # Training-only operators have no state to apply to prediction rows.
    filters = {f"n4m:{role._method_id}" for role in steps if isinstance(role, roles.NativeSampleFilter)}
    for node in graph["nodes"]:
        if isinstance(node["operator"], dict) and node["operator"].get("ref") in filters:
            node["training_only"] = True
    if any(node["kind"] == "y_transform" for node in graph["nodes"]):
        raise ValueError("a Methods graph requires a supported target transformation contract")
    heads = _head_node_ids(graph)
    native["data_bindings"] = data_bindings_for_nodes(heads, envelope)
    # The recipe binds each model to its rows: a model before an augmentation reads no copies. Core binds the first node of its chain.
    sources = {edge["target"]["node_id"]: edge["source"]["node_id"] for edge in graph.get("edges", [])}
    rows = {binding["node_id"]: binding for binding in native["data_bindings"]}
    for binding, node in zip(dsl.get("data_bindings", []), [node["id"] for node in graph["nodes"] if node["kind"] == "model"], strict=False):
        while node in sources:
            node = sources[node]
        policy = binding.get("view_policy", {})
        if "include_augmented_train" in policy or policy.get("include_augmented_cv_train_predictions"):
            rows[node]["view_policy"] = {"include_augmented_train": True, **policy}
    return native, graph, heads


def _head_node_ids(graph: Mapping[str, Any]) -> list[str]:
    targets = {edge["target"]["node_id"] for edge in graph.get("edges", [])}
    heads = [node["id"] for node in graph["nodes"] if node["id"] not in targets]
    return heads


class _Float64FeatureEdge(TransformerMixin, BaseEstimator):
    """Reproduce the mixed campaign's dense Core feature-edge dtype."""

    def fit(self, X: Any, y: Any = None) -> _Float64FeatureEdge:
        return self

    def transform(self, X: Any) -> np.ndarray:
        return np.asarray(X, dtype=np.float64)

    def __sklearn_is_fitted__(self) -> bool:
        return True


def _x_chain(
    graph: Mapping[str, Any], node_id: str, variant: str, states: Mapping[tuple[str, str], Any],
    *, host_transforms: Mapping[tuple[str, str], Any] | None,
) -> list[Any]:
    """Recover fitted transforms in declared edge and input-port order."""
    from sklearn.pipeline import FeatureUnion, make_pipeline

    nodes = {node["id"]: node for node in graph["nodes"]}
    edges = {(edge["target"]["node_id"], edge["target"]["port_name"]): edge["source"]["node_id"] for edge in graph.get("edges", [])}

    def chain(current: str) -> list[Any]:
        node = nodes[current]
        if node["kind"] == "feature_join":
            branches = [(port["name"], make_pipeline(*chain(edges[current, port["name"]]))) for port in node["ports"]["inputs"]]
            return [FeatureUnion(branches)]
        source = edges.get((current, "x"))
        # Core receives float64 at the input and widens every host transform's
        # output before the next node. Methods outputs are already float64.
        prefix = chain(source) if source is not None else []
        if source is None and host_transforms is not None:
            prefix.append(_Float64FeatureEdge())
        if current == node_id or node.get("training_only"):
            return prefix
        prefix.append(states[current, variant])
        if host_transforms is not None and (current, variant) in host_transforms:
            prefix.append(_Float64FeatureEdge())
        return prefix

    return chain(node_id)


def _host_refit_artifacts(
    node_results: list[dict[str, Any]],
    payloads: Mapping[str, bytes],
    graph: Mapping[str, Any],
    resolver: Any,
    host: Any,
) -> list[dict[str, Any]]:
    """Rebuild each REFIT model as the host lane's captured ``Pipeline``.

    The fitted estimators are restored from their N4ME states; the entries
    keep the host artifact contract (``artifact_id`` naming, joblib backend,
    target decoder) so persistence, export and replay are unchanged.
    """

    from n4m.roles import NativeEstimator
    from sklearn.pipeline import make_pipeline

    from .node_runner import _artifact_id
    from .target_capture import captured_target_transform

    host_transforms = host.transforms if host and host.calls else None
    states: dict[tuple[str, str], Any] = dict(host_transforms or {})
    models: list[tuple[str, str, str]] = []
    for frame in node_results:
        lineage = frame.get("lineage") or {}
        if lineage.get("phase") != "REFIT":
            continue
        variant = lineage.get("variant_id") or "base"
        for artifact in frame.get("artifacts", []):
            if artifact["id"] not in payloads:
                continue
            states[(frame["node_id"], variant)] = NativeEstimator.from_n4me(payloads[artifact["id"]])
            if frame.get("predictions"):
                models.append((frame["node_id"], variant, artifact["controller_id"]))
    captured = []
    for node_id, variant, controller_id in models:
        chain = _x_chain(graph, node_id, variant, states, host_transforms=host_transforms)
        model = states[(node_id, variant)]
        estimator = make_pipeline(*chain, model) if chain else model
        captured.append(
            {
                "artifact_id": _artifact_id(node_id, variant),
                "estimator": estimator,
                "y_transform": captured_target_transform(None, resolver.target_decoder(), estimator),
                "kind": "sklearn_estimator",
                "controller_id": controller_id,
                "backend": "joblib",
            }
        )
    if host:
        for node_id, variant, bundle in host.refits:
            chain = _x_chain(graph, node_id, variant, states, host_transforms=host_transforms)
            if chain:
                model = bundle["estimator"]
                bundle["estimator"] = make_pipeline(*chain, model)
                # As on the host lane, the final estimator holds the record of its search and of its training controls.
                for name in ("_nirs4all_host_hpo", "_nirs4all_host_hpo_history", "_nirs4all_training_controls"):
                    if hasattr(model, name):
                        setattr(bundle["estimator"], name, getattr(model, name))
            captured.append(bundle)
    return captured


__all__ = [
    "HOST_CALLBACK_LANE",
    "MIXED_LANES",
    "NATIVE_METHODS_LANE",
    "lane_record",
    "merge_lane_records",
    "native_params",
    "record_execution_lane",
    "result_lane_record",
    "run_cv_refit_lane",
]
