import contextlib
import importlib
import inspect
import json
import math
import sys
import warnings
from enum import Enum
from functools import cache, partial
from numbers import Integral, Real
from typing import Annotated, Any, Union, get_args, get_origin, get_type_hints

import numpy as np

from .portable_method_specs import PORTABLE_METHOD_SPECS, PORTABLE_ROLE_ALIASES


class _Scope(Enum):
    """Interpret strings by pipeline position, without changing object syntax."""

    PIPELINE = "pipeline"
    ARGUMENT = "argument"
    LITERAL = "literal"
    # Mappings keyed by user-chosen names; each value is pipeline content.
    NAMED = "named"
    # Named duplication branches: BranchController reads every key that does
    # not start with "_" as a branch name.
    BRANCHES = "branches"


_DESCRIPTIVE_KEYS = frozenset({"name", "description", "metadata", "_metadata_", "_tags_", "fit_inputs"})
_ARGUMENT_KEYS = frozenset({"params", "args", "_grid_", "_zip_"})
_COMPONENT_KEYS = ("class", "function", "instance")
_SEPARATION_KEYS = frozenset({"by_tag", "by_metadata", "by_filter", "by_source"})
# Mirror of ``_generator.keywords.GENERATION_KEYWORDS``: this module must stay
# loadable without the generator package.
_GENERATOR_KEYS = frozenset({"_or_", "_range_", "_log_range_", "_grid_", "_zip_", "_chain_", "_sample_", "_cartesian_"})


def has_nested_generator_keywords(node: Any, _visited: set | None = None) -> bool:
    """Check parameter trees without importing the execution or generator packages."""
    if not isinstance(node, (dict, list)):
        return False
    if _visited is None:
        _visited = set()
    if id(node) in _visited:
        return False
    _visited.add(id(node))
    if isinstance(node, dict):
        if not _GENERATOR_KEYS.isdisjoint(node):
            return True
        node = node.values()
    return any(has_nested_generator_keywords(value, _visited) for value in node)


def _declares_component(mapping: dict) -> bool:
    """Whether ``mapping`` is a string ``class``, ``function`` or ``instance`` declaration."""
    return any(isinstance(mapping.get(k), str) for k in _COMPONENT_KEYS)


def _named_scope(owner: dict, key: Any) -> _Scope | None:
    """Scope of ``owner[key]`` when its keys are user-chosen names, else ``None``.

    The pipeline grammar keys three mappings by names: the bodies of a named
    duplication ``branch``, the per-branch ``steps`` and ``values`` of a
    separation branch (source names, partition values, group names), and a
    named ``tag`` mapping. A component declaration or a generator node in the
    same position keeps its own fields.
    """
    value = owner[key]
    if not isinstance(value, dict) or _declares_component(value) or not _GENERATOR_KEYS.isdisjoint(value):
        return None
    if key == "branch":
        return _Scope.BRANCHES if _SEPARATION_KEYS.isdisjoint(value) else None
    if key == "tag" or (key in ("steps", "values") and not _SEPARATION_KEYS.isdisjoint(owner)):
        return _Scope.NAMED
    return None


def _child_scope(owner: dict, key: Any, scope: _Scope) -> _Scope:
    """Keep descriptive strings literal, but preserve nested callable arguments.

    A user-chosen name is never a descriptive, argument or component field:
    its value keeps the pipeline scope whatever the name spells.
    """
    if scope is _Scope.LITERAL:
        return _Scope.LITERAL
    if scope is _Scope.BRANCHES and isinstance(key, str) and key.startswith("_"):
        scope = _Scope.PIPELINE
    if scope in (_Scope.NAMED, _Scope.BRANCHES):
        return _Scope.PIPELINE
    if scope is _Scope.PIPELINE:
        named = _named_scope(owner, key)
        if named is not None:
            return named
    is_envelope = scope is _Scope.PIPELINE or _declares_component(owner)
    if key in _DESCRIPTIVE_KEYS and is_envelope:
        return _Scope.LITERAL
    if scope is _Scope.ARGUMENT or key in _ARGUMENT_KEYS or (isinstance(key, str) and key.endswith("_params")):
        return _Scope.ARGUMENT
    return _Scope.PIPELINE


# Shared n4m recipe identifiers. The Methods Python package intentionally keeps
# classes in role subpackages rather than exporting them at the top level.
# Resolve only these explicit portable names; arbitrary dotted paths retain
# the existing import/strict-import behavior.
build_aliases: dict[str, str] = {
    "n4m.KennardStone": "n4m.model_selection.splitters.KennardStone",
    "n4m.SNV": "n4m.transform.scatter.SNV",
    "n4m.SavitzkyGolay": "n4m.transform.smoothing.SavitzkyGolay",
    "n4m.LSNV": "n4m.transform.scatter.LSNV",
    "n4m.RNV": "n4m.transform.scatter.RNV",
    "n4m.AreaNormalization": "n4m.transform.scatter.AreaNormalization",
    "n4m.Detrend": "n4m.transform.baseline.Detrend",
    "n4m.MSC": "n4m.transform.scatter.MSC",
    "n4m.EMSC": "n4m.transform.scatter.EMSC",
    "n4m.PLS": "pls4all.sklearn.PLSRegression",
    "n4m.PLSRegression": "pls4all.sklearn.PLSRegression",
    "n4m.SparsePLSDA": "pls4all.sklearn.SparsePLSDAClassifier",
    "n4m.Ridge": "pls4all.sklearn.Ridge",
    "n4m.RobustPLS": "n4m.estimators.regression.robust.RobustPLS",
    "n4m.CPPLS": "pls4all.sklearn.CPPLSRegression",
    "n4m.ECR": "pls4all.sklearn.ECRegression",
    "n4m.ContinuumRegression": "n4m.estimators.regression.latent.ContinuumRegression",
    "n4m.MIRPLS": "pls4all.sklearn.MIRPLSRegression",
    "n4m.FusedSparsePLS": "pls4all.sklearn.FusedSparsePLSRegression",
    "n4m.BaggingPLS": "pls4all.sklearn.BaggingPLSRegression",
    "n4m.BoostingPLS": "pls4all.sklearn.BoostingPLSRegression",
    "n4m.RandomSubspacePLS": "pls4all.sklearn.RandomSubspacePLSRegression",
    "n4m.NPLS": "pls4all.sklearn.NPLSRegression",
    "n4m.MBPLS": "pls4all.sklearn.MBPLSRegression",
}
build_aliases.update({name: spec.class_path for name, spec in PORTABLE_METHOD_SPECS.items()})

# Generic n4m role token: any n4m.roles estimator or procedure serializes as
# "n4m:<catalog method id>", resolved in every binding through the native
# manifest (Python ``method_class``, R ``n4m_constructor``, JS ``methodClass``).
N4M_ROLE_PREFIX = "n4m:"


@cache
def _role_descriptors() -> dict[type, dict[str, Any]]:
    from n4m.roles import manifest, method_class

    return {method_class(entry["method_id"]): entry for entry in manifest()["methods"]}


def _n4m_role_method_id(obj: Any) -> str | None:
    """Resolve native roles lazily through the public Methods catalog."""
    if type(obj).__module__.startswith("n4m.roles"):
        return _role_descriptors().get(type(obj), {}).get("method_id")
    return None


def _selector_role(operator: Any) -> Any:
    """Check catalog membership without interpreting generic selector parameters."""
    if not type(operator).__module__.startswith("n4m.feature_selection"):
        return None
    from n4m.feature_selection import Selector
    from n4m.roles import NativeSelector, method_class

    if not isinstance(operator, Selector):
        return None
    try:
        cls = method_class(operator.method)
    except ValueError as exc:
        raise ValueError(f"unknown operator {operator.method!r} in n4m.Selector") from exc
    if not issubclass(cls, NativeSelector):
        raise ValueError(f"{operator.method!r} is not a Methods selector")
    return cls


def _methods_descriptor(operator: Any) -> dict[str, Any] | None:
    """Return the public role descriptor for direct and generic operators."""
    role = _selector_role(operator)
    if role is None and not type(operator).__module__.startswith("n4m.roles"):
        return None
    return _role_descriptors().get(role or type(operator))


def _resolve_selector_instance(operator: Any) -> Any:
    # Methods' public Selector.fit owns component dispatch and validation.
    _selector_role(operator)
    return operator


def _n4m_role_class(method_id: str) -> Any:
    from n4m.roles import method_class

    return method_class(method_id)


_SAVGOL_ID = N4M_ROLE_PREFIX + "preprocessing.derivatives.savitzky_golay"
_SAVGOL_PARAMS = ("window_length", "polyorder", "mode")


def _portable_role(name: str, params: dict[str, Any]) -> str | None:
    if name == _SAVGOL_ID and (missing := [key for key in _SAVGOL_PARAMS if key not in params]):
        warnings.warn(f"{name} has no {', '.join(missing)}: the defaults of n4m are used (window_length=5, polyorder=2, mode='mirror'). "
                      "nirs4all.operators.transforms.SavitzkyGolay had 11, 3 and 'interp'. Write the three values.", UserWarning, stacklevel=2)
    if name in {"n4m.VSN", "n4m.vsn"}:
        if "eps" in params:
            return "preprocessing.scatter.correlation_weighted_snv"
        if "compat" not in params:
            raise ValueError("Ambiguous VSN alias; declare compat for Rabatel VSN or use an exact Methods ID")
        return "preprocessing.scatter.vsn"
    if name.startswith(N4M_ROLE_PREFIX):
        return name[len(N4M_ROLE_PREFIX):]
    return PORTABLE_ROLE_ALIASES.get(name)


# Shared recipe defaults follow R's n4m dispatch, not host-specific estimator
# defaults. In particular R disables X scaling.
portable_model_defaults: dict[str, dict[str, Any]] = {
    "n4m.PLS": {"scale_y": True},
    "n4m.PLSRegression": {"scale_y": True},
    "n4m.RobustPLS": {"scale_x": False},
    "n4m.MBPLS": {"scale_x": False, "scale_y": False},
}
portable_model_defaults.update({name: spec.defaults for name, spec in PORTABLE_METHOD_SPECS.items()})

def _is_meta_estimator(obj) -> bool:
    """Check if object is a stacking/voting meta-estimator.

    Args:
        obj: Object to check.

    Returns:
        True if object is a meta-estimator (has estimators and final_estimator).
    """
    try:
        from sklearn.ensemble import StackingClassifier, StackingRegressor, VotingClassifier, VotingRegressor
        meta_types = (StackingRegressor, StackingClassifier,
                      VotingRegressor, VotingClassifier)
        return isinstance(obj, meta_types)
    except ImportError:
        return False

def _is_meta_estimator_class(cls) -> bool:
    """Check if class is a meta-estimator type.

    Args:
        cls: Class to check.

    Returns:
        True if class is a meta-estimator type.
    """
    try:
        from sklearn.ensemble import StackingClassifier, StackingRegressor, VotingClassifier, VotingRegressor
        return cls in (StackingRegressor, StackingClassifier,
                       VotingRegressor, VotingClassifier)
    except ImportError:
        return False

def _serialize_meta_estimator(obj) -> dict:
    """Serialize a stacking/voting meta-estimator with nested estimators.

    Handles StackingRegressor, StackingClassifier, VotingRegressor, VotingClassifier
    by recursively serializing their base estimators and final_estimator.

    Args:
        obj: Meta-estimator instance to serialize.

    Returns:
        Dictionary with class path, estimators, final_estimator, and other params.
    """
    result: dict[str, Any] = {
        "class": f"{obj.__class__.__module__}.{obj.__class__.__qualname__}",
        "params": {}
    }

    # Serialize each base estimator as (name, serialized_estimator) pairs
    if hasattr(obj, 'estimators') and obj.estimators is not None:
        result["params"]["estimators"] = [
            [name, _serialize(est, _Scope.ARGUMENT)]
            for name, est in obj.estimators
        ]

    # Serialize final_estimator (for stacking models)
    if hasattr(obj, 'final_estimator') and obj.final_estimator is not None:
        result["params"]["final_estimator"] = _serialize(obj.final_estimator, _Scope.ARGUMENT)

    # Add other changed params (cv, n_jobs, passthrough, etc.)
    other_params = _changed_kwargs(obj)
    for key in ['estimators', 'final_estimator']:
        other_params.pop(key, None)  # Already handled above
    if other_params:
        result["params"].update(_serialize(other_params, _Scope.ARGUMENT))

    return result

def _deserialize_meta_estimator(cls, params: dict) -> Any:
    """Reconstruct a meta-estimator with nested estimators.

    Args:
        cls: Meta-estimator class (StackingRegressor, etc.).
        params: Serialized parameters including estimators and final_estimator.

    Returns:
        Instantiated meta-estimator with deserialized nested estimators.
    """
    deserialized_params = {}
    nested_params = {}

    # Handle estimators list of [name, estimator_config] tuples
    if "estimators" in params:
        deserialized_params["estimators"] = [
            (name, _deserialize(est_config, None, False, _Scope.ARGUMENT))
            for name, est_config in params["estimators"]
        ]

    # Handle final_estimator
    if "final_estimator" in params:
        deserialized_params["final_estimator"] = _deserialize(
            params["final_estimator"], None, False, _Scope.ARGUMENT
        )

    # Deserialize other params, separating top-level and nested params
    for key, value in params.items():
        if key not in ["estimators", "final_estimator"]:
            if '__' in key:
                # Nested parameter (e.g., final_estimator__alpha)
                nested_params[key] = _deserialize(value, None, False, _Scope.ARGUMENT)
            else:
                # Top-level parameter
                deserialized_params[key] = _deserialize(value, None, False, _Scope.ARGUMENT)

    # Create instance with top-level params
    instance = cls(**deserialized_params)

    # Apply nested params using set_params
    if nested_params:
        instance.set_params(**nested_params)

    return instance

def _preserve_finetune_ranges(value: Any, parameters: bool = False) -> Any:
    """Retain tuple search ranges before generic JSON tuple conversion.

    A dictionary with ``type``, ``choices`` or ``values`` describes one search and stays as it is.
    With ``parameters``, its keys are names of parameters instead.
    """
    if isinstance(value, tuple) and len(value) == 2 and all(isinstance(v, Real) and not isinstance(v, bool) for v in value):
        kind = int if all(isinstance(v, Integral) for v in value) else float
        return {"type": kind.__name__, "min": kind(value[0]), "max": kind(value[1])}
    if isinstance(value, dict) and (parameters or value.keys().isdisjoint({"type", "choices", "values"})):
        return {k: _preserve_finetune_ranges(v, k in ("model_params", "train_params")) for k, v in value.items()}
    # Lists retain their categorical semantics, including tuple-valued choices.
    return value


def serialize_component(obj: Any) -> Any:
    """
    Return something that json.dumps can handle.

    Normalizes all syntaxes to canonical form for hash-based uniqueness.
    All instances serialize to their internal module paths with only non-default parameters.
    Descriptive pipeline strings remain literal; constructor arguments retain
    reference normalization. Live objects still normalize in either position.
    """
    return _serialize(obj, _Scope.PIPELINE)


def _serialize(obj: Any, scope: _Scope) -> Any:
    """Normalize a component while retaining its pipeline/argument context."""

    # An argument keeps its IntEnum or StrEnum. A word of a step is the text that this enum holds.
    is_enum = scope is _Scope.ARGUMENT and isinstance(obj, Enum)
    if obj is None or isinstance(obj, (bool, int, float)) and not is_enum:
        return obj

    if isinstance(obj, str) and not is_enum:
        if scope is _Scope.LITERAL:
            return obj
        # Normalize string module paths to internal module paths for hash consistency
        # e.g., "sklearn.preprocessing.StandardScaler" → "sklearn.preprocessing._data.StandardScaler"
        if "." in obj and all(part.isidentifier() for part in obj.split(".")) and not obj.endswith(('.pkl', '.h5', '.keras', '.joblib', '.pt', '.pth')):
            try:
                # Try to import and get canonical internal module path
                mod_name, _, cls_name = obj.rpartition(".")
                mod = importlib.import_module(mod_name)
                cls = getattr(mod, cls_name)
                # Return canonical form (internal module path)
                return f"{cls.__module__}.{cls.__qualname__}"
            except (ImportError, AttributeError):
                # If import fails, pass through as-is (e.g., controller names, invalid paths)
                pass
        return obj

    # Handle Enum instances - serialize as class path + value
    if isinstance(obj, Enum):
        return {
            "enum": f"{obj.__class__.__module__}.{obj.__class__.__qualname__}",
            "value": obj.value
        }

    if isinstance(obj, dict):
        return {
            k: _serialize(_preserve_finetune_ranges(v, parameters=True) if k == "finetune_params" else v, _child_scope(obj, k, scope))
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_serialize(x, scope) for x in obj]
    if isinstance(obj, tuple):
        # Convert tuples to lists for YAML/JSON compatibility
        # Hyperparameter range specifications like ('int', min, max) become ['int', min, max]
        return [_serialize(x, scope) for x in obj]

    if inspect.isclass(obj):
        return f"{obj.__module__}.{obj.__qualname__}"

    if type(obj).__name__ == "ufunc" and getattr(np, obj.__name__, None) is obj:  # np.log1p
        return {"function": f"numpy.{obj.__name__}"}

    if isinstance(obj, partial):
        serialized = _serialize(obj.func, scope)
        if not isinstance(serialized, dict) or "function" not in serialized:
            raise TypeError("Partial components must wrap an importable function")
        if obj.args:
            serialized["args"] = _serialize(obj.args, _Scope.ARGUMENT)
        if obj.keywords:
            serialized["params"] = _serialize(obj.keywords, _Scope.ARGUMENT)
        return serialized

    # Special handling for stacking/ensemble meta-estimators
    # Must be checked BEFORE generic instance serialization
    if _is_meta_estimator(obj):
        return _serialize_meta_estimator(obj)

    # Preserve numeric ndarray constructor parameters, even when their default
    # is None (SparseCoder.dictionary has no type from which to infer an array).
    # Use the existing constructor syntax, readable by older library versions.
    if hasattr(obj, '__array__') or (hasattr(obj, 'tolist') and hasattr(obj, 'shape')):
        try:
            if isinstance(obj, np.ndarray) and obj.dtype.kind in "biuf":
                return {"class": "numpy.array", "params": {"object": obj.tolist(), "dtype": str(obj.dtype)}}
            return obj.tolist()
        except (AttributeError, TypeError):
            pass

    if _selector_role(obj) is not None:
        return {"class": "n4m.Selector", "params": _serialize(obj.get_params(deep=False), _Scope.ARGUMENT)}
    params = _changed_kwargs(obj)
    if scope is _Scope.ARGUMENT or hasattr(obj, "fit"):  # A run makes this object again from the text. A splitter alone in a recipe is used as it is.
        refuse_lost_values(obj, params)

    method_id = _n4m_role_method_id(obj)
    if method_id is not None:
        token = N4M_ROLE_PREFIX + method_id
        if token == _SAVGOL_ID:  # a recipe names the three values: the readers do not share one default
            params = {**{key: getattr(obj, key) for key in _SAVGOL_PARAMS}, **params}
        return {"class": token, "params": _serialize(params, _Scope.ARGUMENT)} if params else token

    is_function = inspect.isfunction(obj) or inspect.isbuiltin(obj)
    if (not is_function and not params and callable(obj)
            and not any(hasattr(obj, name) for name in ("get_params", "fit", "transform", "predict"))
            and inspect.isfunction(inspect.unwrap(obj))):
        # Function decorators may expose a callable proxy rather than a Python
        # function (e.g. an array-function dispatcher). Preserve a function
        # reference only when its public module resolves this exact wrapper.
        with contextlib.suppress(ImportError, AttributeError):
            is_function = getattr(importlib.import_module(obj.__module__), obj.__name__) is obj
    if is_function:
        func_serialized = {
            "function": f"{obj.__module__}.{obj.__name__}"
        }
        if params:
            func_serialized["params"] = _serialize(params, _Scope.ARGUMENT)

        # Store framework as string (not runtime instance) for JSON serialization
        if hasattr(obj, 'framework'):
            func_serialized["framework"] = obj.framework

        return func_serialized

    def_serialized: Any = f"{obj.__class__.__module__}.{obj.__class__.__qualname__}"

    if params:
        def_serialized = {
            "class": def_serialized,
            "params": _serialize(params, _Scope.ARGUMENT),
        }

    return def_serialized

def deserialize_component(blob: Any, infer_type: Any = None, *, strict_imports: bool = False) -> Any:
    """Turn serialized components into objects.

    ``strict_imports`` preserves import failures for executable step references.
    The default remains permissive for ordinary dotted string parameter values.
    Descriptive pipeline strings are not references, including in bare mappings.
    Branch, source, partition and tag names are names, never descriptive fields.
    """
    return _deserialize(blob, infer_type, strict_imports, _Scope.PIPELINE)


def rebuildable(value: Any) -> Any:
    """Serialize a member of an Enum, a function or an object, or return None when the text does not give it again."""
    with contextlib.suppress(TypeError, ValueError, ImportError, AttributeError):
        blob = _serialize(value, _Scope.ARGUMENT)
        again = _deserialize(blob, None, True, _Scope.PIPELINE)
        if again is value or type(again) is type(value) and not inspect.isroutine(value) and repr(vars(again)) == repr(vars(value)):
            return blob
    return None


def _read_old_name(path: str, params: dict[str, Any]) -> Any:
    return importlib.import_module("nirs4all.operators._removed_names").current_step(path, params) if path.startswith("nirs4all.operators.") else None


def _deserialize(blob: Any, infer_type: Any, strict_imports: bool, scope: _Scope) -> Any:
    """Resolve executable components without interpreting descriptive strings."""
    # --- trivial cases ------------------------------------------------------ #
    if blob is None or isinstance(blob, (bool, int, float)):
        return blob

    if isinstance(blob, str):
        if scope is _Scope.LITERAL or infer_type is str or "/" in blob or "\\" in blob:
            return blob
        if now := _read_old_name(blob, {}):
            return _deserialize(now, None, strict_imports, scope)
        if method_id := _portable_role(blob, {}):
            return _n4m_role_class(method_id)()
        portable_name = blob
        if blob in build_aliases:
            blob = build_aliases[blob]
        try:
            # try to import the module and get the class or function
            # Safety check for empty or invalid strings
            if not blob or "." not in blob:
                return blob

            mod_name, _, cls_or_func_name = blob.rpartition(".")

            # Safety check for empty module name
            if not mod_name:
                return blob

            mod = importlib.import_module(mod_name)
            cls_or_func = getattr(mod, cls_or_func_name)

            # Functions used as score/transform callbacks are references, not factories.
            if inspect.isfunction(cls_or_func) or inspect.isbuiltin(cls_or_func):
                return cls_or_func

            # Try to instantiate without parameters
            spec = PORTABLE_METHOD_SPECS.get(portable_name)
            if spec is not None and spec.required:
                raise ValueError(f"portable {portable_name} requires explicit {', '.join(sorted(spec.required))}")
            try:
                return cls_or_func(**portable_model_defaults.get(portable_name, {}))
            except TypeError as e:
                # If instantiation fails due to missing required parameters,
                # check if there are required parameters without defaults
                if inspect.isclass(cls_or_func):
                    sig = inspect.signature(cls_or_func.__init__)
                    required_params = [
                        name for name, param in sig.parameters.items()
                        if name != "self" and param.default is inspect._empty
                    ]
                    if required_params:
                        raise TypeError(
                            f"Cannot deserialize {blob} from string representation: "
                            f"class requires parameters {required_params} but none were provided. "
                            f"This usually means the serialization failed to capture required parameters. "
                            f"Original error: {e}"
                        ) from e
                raise
        except (ImportError, AttributeError) as exc:
            if strict_imports:
                raise ValueError(
                    f"Could not deserialize component '{blob}' in Python '{sys.executable}': "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
            return blob

    if isinstance(blob, list):
        if infer_type is not None and isinstance(infer_type, type):
            if issubclass(infer_type, tuple):
                return tuple(_deserialize(x, None, False, scope) for x in blob)
            # Handle numpy array deserialization
            try:
                import numpy as np
                is_numpy_type = (infer_type is np.ndarray or
                                 (hasattr(infer_type, '__module__') and
                                  infer_type.__module__ == 'numpy' and
                                  infer_type.__name__ == 'ndarray'))
                if is_numpy_type:
                    return np.array(blob)
            except ImportError:
                pass
        return [_deserialize(x, None, False, scope) for x in blob]

    if isinstance(blob, dict):
        if scope in (_Scope.LITERAL, _Scope.NAMED, _Scope.BRANCHES):
            # Literal text and user-chosen names never declare an enum or a component.
            return {k: _deserialize(v, None, False, _child_scope(blob, k, scope)) for k, v in blob.items()}
        # Handle Enum deserialization
        if "enum" in blob and "value" in blob:
            enum_path = blob["enum"]
            mod_name, _, enum_name = enum_path.rpartition(".")
            try:
                mod = importlib.import_module(mod_name)
                enum_cls = getattr(mod, enum_name)
                return enum_cls(blob["value"])
            except (ImportError, AttributeError, ValueError) as e:
                print(f"Failed to deserialize enum {enum_path}: {e}")
                return blob

        if any(key in blob for key in ("class", "function", "instance")):
            key = "class" if "class" in blob else "function" if "function" in blob else "instance"

            if key == "class" and inspect.isclass(blob[key]):
                raise ValueError(f"'class' takes text, such as 'sklearn.decomposition.PCA'. Write the path of {blob[key].__name__}, or give the object {blob[key].__name__}(...) in place of the dictionary.")

            # Safety check for empty or None values
            if not blob[key] or not isinstance(blob[key], str):
                print(f"Invalid {key} value in blob: {blob[key]}")
                return blob

            # A class with unresolved choices is a template. Constructing it
            # here would hide the generator inside a live estimator.
            if has_nested_generator_keywords(blob.get("params")) or not _GENERATOR_KEYS.isdisjoint(blob):
                return blob
            portable_name = blob[key]
            assert isinstance(portable_name, str)
            if now := _read_old_name(portable_name, blob.get("params") or {}):
                return _deserialize(now, None, strict_imports, scope)
            if key == "class":
                raw_params = blob.get("params", {})
                if portable_name == "n4m.Selector":
                    from n4m.feature_selection import Selector

                    return _resolve_selector_instance(Selector(**raw_params))
                if method_id := _portable_role(portable_name, raw_params):
                    return (role := _n4m_role_class(method_id))(**{k: _deserialize(v, _resolve_type(role, k), False, _Scope.ARGUMENT) for k, v in raw_params.items()})
                if portable_name == "n4m.ContinuumRegression" and "root_stop" in raw_params:
                    if raw_params["root_stop"] != "roundoff":
                        return _n4m_role_class("models.regularized.continuum_regression")(
                            **_deserialize(raw_params, None, False, _Scope.ARGUMENT)
                        )
                    blob = {**blob, "params": {name: value for name, value in raw_params.items() if name != "root_stop"}}
            resolved_name = build_aliases.get(portable_name, portable_name)
            mod_name, _, cls_or_func_name = resolved_name.rpartition(".")

            # Safety check for empty module name
            if not mod_name:
                print(f"Empty module name for {key}: {blob[key]}")
                return blob

            try:
                mod = importlib.import_module(mod_name)
                cls_or_func = getattr(mod, cls_or_func_name)
            except (ImportError, AttributeError) as exc:
                if strict_imports:
                    raise ValueError(
                        f"Could not deserialize component '{blob[key]}' in Python '{sys.executable}': "
                        f"{type(exc).__name__}: {exc}"
                    ) from exc
                print(f"Failed to import {blob[key]}: {type(exc).__name__}: {exc}")
                return blob

            # Special handling for meta-estimators (stacking/voting)
            # Must deserialize nested estimators properly
            if key == "class" and _is_meta_estimator_class(cls_or_func) and "params" in blob:
                return _deserialize_meta_estimator(cls_or_func, blob["params"])

            params = {}
            if "params" in blob:
                for k, v in blob["params"].items():
                    params[k] = _deserialize(v, _resolve_type(cls_or_func, k), False, _Scope.ARGUMENT)

            for default_name, default_value in portable_model_defaults.get(portable_name, {}).items():
                params.setdefault(default_name, default_value)

            spec = PORTABLE_METHOD_SPECS.get(portable_name)
            if spec is not None:
                missing = spec.required - params.keys()
                if missing:
                    raise ValueError(f"portable {portable_name} requires explicit {', '.join(sorted(missing))}")
                if spec.validate is not None:
                    spec.validate(params)

            if portable_name in {"n4m.BaggingPLS", "n4m.RandomSubspacePLS"} and "seed" in params:
                seed = params["seed"]
                if type(seed) is not int or not 0 <= seed <= 2**31 - 1:
                    raise ValueError("portable n4m seed must be an integer in [0, 2^31-1]")
            if portable_name == "n4m.BoostingPLS" and "learning_rate" in params:
                learning_rate = params["learning_rate"]
                if type(learning_rate) not in (int, float) or not 0 < learning_rate <= 1:
                    raise ValueError("portable boosting learning_rate must be in (0, 1]")
            if portable_name == "n4m.NPLS":
                for mode_name in ("mode_j", "mode_k"):
                    mode = params.get(mode_name)
                    if type(mode) is not int or not 1 <= mode <= 2**31 - 1:
                        raise ValueError(f"portable n4m {mode_name} must be a positive integer")
            if portable_name == "n4m.MBPLS":
                blocks = params.get("block_sizes")
                if (not isinstance(blocks, (list, tuple)) or len(blocks) < 2
                        or any(type(size) is not int or not 1 <= size <= 2**31 - 1
                               for size in blocks)):
                    raise ValueError("portable n4m block_sizes must contain at least two positive integers")
            try:
                # Special handling for model factory functions with @framework decorator
                # These need dataset-dependent parameters (like input_shape) so we return
                # them as dict for controllers to instantiate
                if key == "function" and hasattr(cls_or_func, 'framework'):
                    # Return dict for controller instantiation (no runtime instance)
                    return {
                        "type": "function",
                        "func": cls_or_func,
                        "framework": cls_or_func.framework,
                        "params": params
                    }

                if key == "function":
                    args = _deserialize(blob.get("args", []), None, False, _Scope.ARGUMENT)
                    return partial(cls_or_func, *args, **params) if args or params else cls_or_func

                if key == "class" or key == "instance":
                    return _resolve_selector_instance(cls_or_func(**params))

                # Fallback for other cases
                if len(params) == 0:
                    return cls_or_func
                else:
                    return {
                        key: cls_or_func,
                        "params": params
                    }

            except TypeError as exc:
                if portable_name in build_aliases:
                    raise ValueError(
                        f"Invalid parameters for portable component '{portable_name}': {exc}"
                    ) from exc
                # Never drop parameters and fall back to defaults: a model
                # silently trained with other hyperparameters is a wrong result.
                raise ValueError(_invalid_parameters_message(cls_or_func, params, exc)) from exc

        if scope is _Scope.PIPELINE and "split" in blob:
            from .step_options import join_splitter_params

            blob = join_splitter_params(blob)
        return {k: _deserialize(v, None, False, _child_scope(blob, k, scope)) for k, v in blob.items()}

    # should not reach here
    return blob

def unknown_parameters_message(component: Any, names: Any, *, injected: frozenset[str] = frozenset()) -> str | None:
    """Describe constructor parameters ``component`` does not accept, or ``None``.

    A component that takes ``**kwargs`` accepts every name. ``injected`` names
    are runtime hints a builder may ignore (e.g. ``input_shape``).
    """
    signature = inspect.signature(component)
    if any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in signature.parameters.values()):
        return None
    keyword_kinds = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    valid = sorted(n for n, parameter in signature.parameters.items() if n != "self" and parameter.kind in keyword_kinds)
    unknown = sorted(set(names) - set(valid) - injected)
    if not unknown:
        return None
    name = f"{getattr(component, '__module__', '')}.{getattr(component, '__qualname__', component)}"
    return f"{name} does not accept parameter(s) {unknown}; valid parameters: {valid}"


def _invalid_parameters_message(component: Any, params: dict[str, Any], error: TypeError) -> str:
    """Name the rejected parameters and the ones the component accepts."""
    message = unknown_parameters_message(component, params)
    if message is not None:
        return message
    keyword_kinds = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    valid = sorted(n for n, parameter in inspect.signature(component).parameters.items() if n != "self" and parameter.kind in keyword_kinds)
    name = f"{getattr(component, '__module__', '')}.{getattr(component, '__qualname__', component)}"
    return f"{name} rejected parameters {sorted(params)}: {error}; valid parameters: {valid}"


def _counts_or_fraction(obj: Any, name: str) -> bool:
    """Whether scikit-learn reads a whole number and a decimal of this parameter differently."""
    from sklearn.utils._param_validation import RealNotInt

    declared = getattr(obj, "_parameter_constraints", None)
    options = declared.get(name, ()) if isinstance(declared, dict) else ()
    return any(getattr(option, "type", None) is RealNotInt for option in (options if isinstance(options, list) else ()))


def _has_no_text(value: Any) -> bool:
    """Whether a recipe, which holds only the name of the class, gives another value: an empty set for ``{3}``."""
    if isinstance(value, (dict, list, tuple)):
        return any(map(_has_no_text, value.values() if isinstance(value, dict) else value))
    if inspect.isroutine(value):  # A lambda, a method or a function inside a function has no name to import.
        return getattr(sys.modules.get(value.__module__), value.__name__, None) is not value
    if isinstance(value, (str, int, float)) or hasattr(value, "__dict__") or callable(value) or isinstance(value, (np.ndarray, np.generic)):
        return type(value).__name__ == "ufunc" and getattr(np, value.__name__, None) is not value
    with contextlib.suppress(Exception):
        return not (all(hasattr(value, name) for name in [*inspect.signature(type(value).__init__).parameters][1:]) or type(value)() == value)
    return True


def refuse_lost_values(owner: Any, params: dict[str, Any]) -> None:
    """Refuse an argument that the text of a recipe cannot hold, such as ``np.random.RandomState(4)``."""
    for name, value in params.items():
        if _has_no_text(value):
            raise lost_value(type(owner).__name__, name, value)


def lost_value(owner: str, name: str, value: Any) -> NotImplementedError:
    """Return the refusal of a value that the text of a recipe cannot hold."""
    write = f"a whole number, such as {name}=4" if isinstance(value, (np.random.RandomState, np.random.Generator)) else "a number, a text, a list or a function of your own module"
    return NotImplementedError(f"{owner} cannot keep {name}={value!r:.80}: a run makes this object again from the text of the recipe, "
                               f"and this value has no text form. Write {write}.")


def refuse_catboost_settings(obj: Any, params: dict[str, Any]) -> None:
    """Refuse ``catboost.CatBoost({...})``: each copy, by scikit-learn or from a recipe, would have the default settings."""
    catboost = sys.modules.get("catboost")
    if params and catboost is not None and type(obj).__init__ is catboost.CatBoost.__init__:
        raise TypeError(f"{type(obj).__name__} takes its settings as one dictionary, so scikit-learn cannot copy it. Give them as arguments to a class that "
                        "it can copy: CatBoostRegressor(**settings) or CatBoostClassifier(**settings).")


def constructor_params(obj: Any) -> dict[str, Any]:
    """Return the arguments of an estimator, also those that its constructor passes to a parent class through ``**kwargs``.

    Raises:
        NotImplementedError: If the class keeps an argument under another name, which nothing can read again.
    """
    own = inspect.signature(type(obj).__init__).parameters
    try:
        params = dict(obj.get_params(deep=False))
    except AttributeError as error:
        if error.name not in own or f"_{error.name}" in vars(obj):
            raise
        raise NotImplementedError(f"{type(obj).__name__} does not keep its argument {error.name!r}, so a run cannot make this object again, and scikit-learn "
                                  f"cannot clone it. Write self.{error.name} = {error.name} in its __init__.") from None
    names: list[str] = []
    for cls in type(obj).__mro__:
        declared = inspect.signature(cls.__init__).parameters.values()
        names += [param.name for param in declared if param.kind not in (param.VAR_KEYWORD, param.VAR_POSITIONAL) and param.name not in {"self", *params}]
        rest = next((param.name for param in declared if param.kind is param.VAR_KEYWORD), None)
        if rest is None:
            break
        if rest in own and isinstance(kept := vars(obj).get(rest), dict):  # self.kwargs = kwargs
            params = {**kept, **params}
    if names := [name for name in names if name not in params and hasattr(obj, name)]:
        plain = type(obj)(**params)
        params |= {name: getattr(obj, name) for name in names if repr(getattr(obj, name)) != repr(getattr(plain, name, None))}
    return params


def _changed_kwargs(obj):
    """Return {param: value} for every __init__ param whose current
    value differs from its default."""
    sig = inspect.signature(obj.__class__.__init__)
    out = {}

    # Check if object is a Flax module to skip internal fields like 'parent'
    is_flax_module = False
    try:
        import flax.linen as nn
        if isinstance(obj, nn.Module):
            is_flax_module = True
    except ImportError:
        pass

    # Get params dict if available (standard sklearn API)
    obj_params = {}
    if hasattr(obj, 'get_params'):
        try:
            obj_params = constructor_params(obj)
        except NotImplementedError:
            raise
        except Exception:  # noqa: BLE001, S110 -- Another library can give another meaning to get_params.
            pass

    declared = dict(sig.parameters)
    refuse_catboost_settings(obj, obj_params)
    if obj_params and any(param.kind is param.VAR_KEYWORD for param in declared.values()):
        # XGBoost and LightGBM take most of their parameters through **kwargs. Only get_params names them.
        plain: dict[str, Any] = {}
        with contextlib.suppress(Exception):
            plain = type(obj)().get_params(deep=False)
        declared = {name: param for name, param in declared.items() if param.kind is not param.VAR_KEYWORD}
        for name in [name for name in obj_params if name not in declared]:
            declared[name] = inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=plain.get(name))

    for name, param in declared.items():
        if name == "self":
            continue

        if is_flax_module and name == 'parent':
            continue

        default = param.default if param.default is not inspect._empty else None

        try:
            current = getattr(obj, name)
        except AttributeError:
            # Try to get from get_params() if available
            if name in obj_params:
                current = obj_params[name]
            elif f"_{name}" in getattr(obj, "__dict__", {}):
                # Callable helpers such as sklearn scorers store constructor
                # parameters in private backing fields instead of get_params().
                current = obj.__dict__[f"_{name}"]
            else:
                # fall back to what's in cvargs if it exists
                current = getattr(obj, "__dict__", {}).get("cvargs", {}).get(name, default)

        # A NaN sentinel (e.g. MissingIndicator.missing_values) compares
        # unequal to itself. Omitting the unchanged default also keeps its
        # recipe valid in strict JSON.
        if isinstance(default, float) and math.isnan(default) and isinstance(current, Real) and current != current:
            continue

        # Handle comparison with numpy arrays and other array-like objects
        try:
            is_different = current != default
            # For numpy arrays and similar, convert boolean array to single boolean
            if hasattr(is_different, '__iter__') and not isinstance(is_different, str):
                # any(is_different) means at least one element differs
                is_different = any(is_different) if hasattr(is_different, '__len__') else True
        except (ValueError, TypeError):
            # If comparison fails (e.g., array vs None), consider them different
            is_different = True

        # For a random forest `max_features=1` is one column, and the equal default 1.0 is all of them. An empty array is not None.
        if not is_different and type(current) is not type(default) and (default is None or _counts_or_fraction(obj, name)):
            is_different = True

        if is_different:
            if isinstance(current, tuple):
                current = list(current)
            # out[name] = (current, current_type)
            out[name] = current
    return out

def _resolve_type(obj_or_cls: Any, name: str) -> type | Any | None:
    """Resolve the type of a parameter in a class or function
    based on its signature or type hints.
    If the parameter is not found, return None.
    If the parameter has a default value, return its type.
    If the parameter has no default value, return the type of the
    attribute with the same name in the class or instance
    If the parameter is not found in the signature or type hints,
    return None.
    """
    if obj_or_cls is None:
        return None

    cls = obj_or_cls if inspect.isclass(obj_or_cls) else obj_or_cls.__class__
    sig = inspect.signature(cls.__init__)

    if name in sig.parameters:
        if sig.parameters[name].default is inspect._empty:
            if sig.parameters[name].annotation is not inspect._empty:
                # print(f"Using annotation for {name}: {sig.parameters[name].annotation}")
                ann = sig.parameters[name].annotation
                while get_origin(ann) is Annotated:
                    ann = get_args(ann)[0]
                origin = get_origin(ann)

                if origin is not None:
                    return origin
                else:
                    return ann
            else:
                if hasattr(obj_or_cls, name):
                    return type(getattr(obj_or_cls, name))
                else:
                    return None
        else:
            if sig.parameters[name].default is None:
                # Optional path parameters remain strings; they are not
                # executable component references merely because they import.
                try:
                    annotation = get_type_hints(cls.__init__, include_extras=True).get(name)
                except (NameError, TypeError):
                    annotation = None
                while get_origin(annotation) is Annotated:
                    annotation = get_args(annotation)[0]
                if annotation is str or set(get_args(annotation)) == {str, type(None)}:
                    return str
            return type(sig.parameters[name].default)

    try:
        class_hints = get_type_hints(cls, include_extras=True)
    except NameError:  # the classes of `n4m.roles` name `ClassVar` without importing it
        return None
    if name in class_hints:
        return class_hints[name]

    init_hints = get_type_hints(cls.__init__, include_extras=True)
    init_hints.pop('return', None)
    if name in init_hints:
        return init_hints[name]

    if not inspect.isclass(obj_or_cls) and hasattr(obj_or_cls, name):
        return type(getattr(obj_or_cls, name))

    return None
