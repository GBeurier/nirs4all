"""A recipe of Python objects, written in the recipe language of DAG-ML."""

from __future__ import annotations

import inspect
import math
import warnings
from collections.abc import Callable, Mapping
from enum import Enum
from importlib import import_module
from typing import Any

#: The keys whose operators transform the spectra.
_TRANSFORMS = ("preprocessing", "processing", "transform", "feature_augmentation", "concat_transform")


def write_recipe(value: Any, reference: Callable[..., Any], *, _steps: bool = True, _transforms: bool = False) -> Any:
    """Write a recipe as JSON values.

    A class or an object of the package `n4m` becomes its `n4m:` name with the parameters
    that differ from the defaults. `reference` names each other class, object and function;
    it gets `role="transformer"` for a model that the recipe uses to transform the spectra.
    Core gives each operator without a key the step of its role. A model that also transforms
    is a transformer in `preprocessing`, and as a choice beside one that cannot predict.
    An operator with a method `recipe_steps` stands for several steps, and writes them itself.
    """
    if isinstance(value, Mapping):
        written = {}
        for key, item in value.items():
            if key == "renderer" and callable(item):
                written[key] = reference(item, role="chart_renderer")
                continue
            if key in ("_or_", "_chain_") and isinstance(item, list):
                item = [[op] if _writer(op) else op for op in _of_one_kind(item)]
            if key in ("finetune_params", "tuning") and isinstance(item, Mapping):
                item = {name: _as_written(v) if name in ("model_params", "space", "train_params") else v for name, v in item.items()}
            written[key] = write_recipe(item, reference, _steps=_steps, _transforms=key in _TRANSFORMS)
        return written
    if isinstance(value, (list, tuple)):
        if _steps:
            value = _expanded(value)
            _warn_of_two_models(value)
        return [write_recipe(step, reference, _steps=_steps, _transforms=_transforms) for step in value]
    if isinstance(value, str) and value.startswith("n4m.") and value.count(".") > 1:  # Core knows the short names, such as `n4m.PLS`.
        return n4m_reference(_imported(value))
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, Enum):
        return enum_text(value)
    if isinstance(value, float) and not math.isfinite(value):  # JSON has no such number.
        return {"float": str(value)}
    if value is None or isinstance(value, (str, int, float)):
        return value
    if _is_n4m(value):
        return n4m_reference(value)
    if hasattr(value, "test_fold") and is_splitter(value) and not isinstance(value, type):  # `PredefinedSplit` holds its folds.
        return {"folds": [{"train": train.tolist(), "val": held_out.tolist()} for train, held_out in value.split()]}
    return reference(value, role="transformer") if _transforms and _is_both(value) else reference(value)


def _of_one_kind(choices: list[Any]) -> list[Any]:
    """The choices of one step. Beside a transformer, a model that also transforms, such as `RFE`, is a transformer."""
    if not any(hasattr(choice, "transform") and not hasattr(choice, "predict") for choice in choices):
        return choices
    return [{"preprocessing": choice} if _is_both(choice) else choice for choice in choices]


def _is_both(operator: Any) -> bool:
    return hasattr(operator, "transform") and hasattr(operator, "predict")


def _warn_of_two_models(steps: list[Any]) -> None:
    """Say that `RFE()` or `KMeans()` before a model is a second model, and not a step of the first one."""
    for index, step in enumerate(steps):
        if not _is_model(step):
            continue
        last = step.steps[-1][1] if type(step).__name__ == "Pipeline" and hasattr(step, "steps") else step
        kinds = {base.__name__ for base in type(last).__mro__}
        if not kinds & {"ClusterMixin", "SelectorMixin"}:
            continue
        later = [other for item in steps[index + 1:] for other in (item["_or_"] if isinstance(item, Mapping) and isinstance(item.get("_or_"), list) else [item])]
        if any("model" in other if isinstance(other, Mapping) else hasattr(other, "predict") for other in later):
            name = type(step).__name__
            warnings.warn(
                f"{name} has `predict`, so it runs as a model of its own. The next model gets the data without this step. To prepare the "
                f"data of the next model, write {{'preprocessing': {name}(...)}}. To compare two models, write {{'model': {name}(...)}}.",
                UserWarning, stacklevel=2,
            )
            return


def _writer(step: Any) -> Any:
    """The operator of a step that stands for several steps, or None."""
    operator = step.get("model", step.get("residual")) if isinstance(step, Mapping) else step
    return operator if hasattr(operator, "recipe_steps") and not isinstance(operator, type) else None


def _expanded(value: Any, before: list[Any] | None = None) -> list[Any]:
    """The steps, each operator that stands for several steps replaced by them."""
    steps = list(before or ())
    for step in value:
        choices = _written_choices(step)
        if choices is not None:
            steps = _with_choices(steps, *choices)
        elif (operator := _writer(step)) is not None:
            steps = operator.recipe_steps(steps, step if isinstance(step, Mapping) else {})
        else:
            steps.append(step)
    return steps


def _written_choices(step: Any) -> tuple[Mapping[str, Any], list[Any]] | None:
    """The generator `_or_` of a step or of its `model`, and its choices as steps, when one of them stands for several steps."""
    options = step.get("model", step) if isinstance(step, Mapping) else None
    choices = options.get("_or_") if isinstance(options, Mapping) else None
    if not isinstance(choices, list):
        return None
    if options is not step:
        choices = [{**step, "model": choice} for choice in choices]
    return (options, choices) if any(map(_writer, choices)) else None


def _with_choices(steps: list[Any], generator: Mapping[str, Any], choices: list[Any]) -> list[Any]:
    """The steps, then one choice between what each of these steps stands for. A merge of predictions goes with the model that reads it."""
    written = [[*steps, *choice] if isinstance(choice, list) else _expanded([choice], steps) for choice in choices]
    shared = 0
    while shared < len(steps) and all(len(one) > shared and one[shared] is steps[shared] for one in written):
        shared += 1
    from ._native import reads_predictions

    if shared and isinstance(steps[shared - 1], Mapping) and reads_predictions(steps[shared - 1].get("merge")):
        shared -= 1
    return [*steps[:shared], {**generator, "_or_": [one[shared:] for one in written]}]


def n4m_reference(value: Any) -> Any:
    """The `n4m:` name of a class, or of an object with its parameters."""
    from ._native import UnsupportedRecipe

    cls = value if isinstance(value, type) else type(value)
    method = getattr(cls, "_method_id", None)
    if cls is not value and cls.__name__ == "Selector" and "." in value.method:  # It holds the id of its method.
        method, params = value._arguments(0)
        return {"class": f"n4m:{method}", "params": params} if params else f"n4m:{method}"
    if not method:
        raise UnsupportedRecipe(f"`{cls.__qualname__}` of n4m has no name in a recipe. Use the class of `n4m.roles` with the same method.")
    if cls is value:
        return f"n4m:{method}"
    params, defaults = (write_recipe(item.get_params(deep=False), n4m_reference) for item in (value, cls()))
    params = {name: item for name, item in params.items() if item != defaults[name]}
    return {"class": f"n4m:{method}", "params": params} if params else f"n4m:{method}"


def _as_written(value: Any) -> Any:
    if isinstance(value, Mapping) and all(isinstance(key, str) for key in value):
        return {key: _as_written(item) for key, item in value.items()}
    if isinstance(value, Mapping):
        return {"dict": [[key, _as_written(item)] for key, item in value.items()]}
    if isinstance(value, tuple):
        return {"tuple": [_as_written(item) for item in value]}
    return [_as_written(item) for item in value] if isinstance(value, list) else value


def enum_text(value: Enum) -> dict[str, str]:
    """The name of a member of an enumeration, or a TypeError when no import finds it."""
    text = f"{type(value).__module__}:{type(value).__qualname__}.{value.name}"
    try:
        if enum_member(text) is value:
            return {"enum": text}
    except (ImportError, AttributeError):
        pass
    raise TypeError(f"`{value}` has no name that another session can import: define `{type(value).__qualname__}` at the top of a module")


def enum_member(text: str) -> Any:
    """The member that `enum_text` names."""
    module, _, path = text.partition(":")
    found: Any = import_module(module)
    for name in path.split("."):
        found = getattr(found, name)
    return found


def _is_n4m(value: Any) -> bool:
    return (value if isinstance(value, type) else type(value)).__module__.startswith("n4m.")


def _is_model(operator: Any) -> bool:
    return hasattr(operator, "predict") and (_is_n4m(operator) or hasattr(operator, "fit"))


def is_splitter(operator: Any) -> bool:
    """Whether an object or a class makes folds. A method `split` written in Python is enough; a text has one too."""
    split = getattr(operator if isinstance(operator, type) else type(operator), "split", None)
    alone = inspect.isfunction(split) and not (hasattr(operator, "transform") or hasattr(operator, "predict"))
    return hasattr(operator, "split") and (hasattr(operator, "get_n_splits") or alone)


def _imported(name: str) -> Any:
    """The class of `n4m.roles.RidgePLS`, or of its short name `n4m.RidgePLS`."""
    module, _, attribute = name.rpartition(".")
    try:
        return getattr(import_module("n4m.roles" if module == "n4m" else module), attribute)
    except (ImportError, AttributeError) as error:
        raise ValueError(f"The recipe names `{name}`, which n4m does not have.") from error
