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
            if key == "loss":
                written[key] = _write_loss(item, reference)
                continue
            if key == "custom_callbacks":
                written[key] = _write_callbacks(item, reference)
                continue
            if key == "fit" and isinstance(item, Mapping) and "callbacks" in item:
                item = {**item, "callbacks": _write_callbacks(item["callbacks"], reference)}
            if key in ("_or_", "_chain_") and isinstance(item, list):
                item = [[op] if _writer(op) else op for op in _of_one_kind(item)]
            if key in ("selection", "refit", "finetune_params", "tuning"):
                item = _with_metrics(item, reference)
            if key in ("finetune_params", "tuning") and isinstance(item, Mapping):
                item = {name: _as_written(v) if name in ("model_params", "space", "train_params") else v for name, v in item.items()}
            written[key] = write_recipe(item, reference, _steps=_steps, _transforms=key in _TRANSFORMS)
        return written
    if isinstance(value, (list, tuple)):
        if _steps:
            value = _expanded(value)
            _warn_of_two_models(value)
        return [write_recipe(step, reference, _steps=_steps, _transforms=_transforms) for step in value]
    if isinstance(value, str) and value.startswith("n4m."):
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


def _write_loss(value: Any, reference: Callable[..., Any]) -> Any:
    """The loss of a network, or the losses that a search compares. A function or an object is not a step: the host keeps it."""
    if isinstance(value, Mapping):
        return {key: _write_loss(item, reference) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_write_loss(item, reference) for item in value]
    return reference(value, role="loss") if callable(value) else value


def _write_callbacks(value: Any, reference: Callable[..., Any]) -> list[Any]:
    """The callbacks of a network, which are no steps either."""
    return [one if isinstance(one, str) else reference(one, role="callback") for one in (value if isinstance(value, (list, tuple)) else [value])]


def _with_metrics(value: Any, reference: Callable[..., Any]) -> Any:
    """What ranks models, with the name of a metric of the user. It is no step either."""
    if isinstance(value, (list, tuple)):
        return [_with_metrics(item, reference) for item in value]
    if not isinstance(value, Mapping) or not callable(value.get("metric")) and not hasattr(value.get("metric"), "score"):
        return value
    return {**value, "metric": reference(value["metric"], role="metric")}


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


_WRAPPERS = ("step", "preprocessing")


def _writer(step: Any) -> Any:
    """The operator of a step that stands for several steps, or None."""
    operator = next((step[key] for key in ("model", "residual", *_WRAPPERS) if key in step), None) if isinstance(step, Mapping) else step
    return operator if hasattr(operator, "recipe_steps") and not isinstance(operator, type) else None


def _expanded(value: Any, before: list[Any] | None = None) -> list[Any]:
    """The steps, each operator that stands for several steps replaced by them."""
    steps = list(before or ())
    for step in value:
        generator = step.get("model", step) if isinstance(step, Mapping) else None
        choices = generator.get("_or_") if isinstance(generator, Mapping) else None
        if isinstance(choices, list) and generator is not step:
            choices = [{**step, "model": choice} for choice in choices]
        if isinstance(choices, list) and any(map(_writer, choices)):
            from ._native import choice_steps

            written = [[*steps, *choice] if isinstance(choice, list) else _expanded([choice], steps) for choice in choices]
            steps, alternatives = choice_steps(steps, written)
            steps.append({**generator, "_or_": alternatives})
        elif (operator := _writer(step)) is not None:
            steps = operator.recipe_steps(steps, {key: part for key, part in step.items() if key not in _WRAPPERS} if isinstance(step, Mapping) else {})
        else:
            steps.append(step)
    return steps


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
    """The space of a search. `(int, 1, 4)` and `("int", 1, 4)` are the same range."""
    if isinstance(value, (list, tuple)) and len(value) > 2 and (value[0] is int or value[0] is float):
        value = type(value)([value[0].__name__, *value[1:]])
    if isinstance(value, Mapping) and (value.get("type") is int or value.get("type") is float):
        value = {**value, "type": value["type"].__name__}
    if isinstance(value, Mapping) and all(isinstance(key, str) for key in value):
        return {key: _as_written(item) for key, item in value.items()}
    if isinstance(value, Mapping):
        return {"dict": [[key, _as_written(item)] for key, item in value.items()]}
    if isinstance(value, tuple):
        return {"tuple": [_as_written(item) for item in value]}
    return [_as_written(item) for item in value] if isinstance(value, list) else value


def as_read(value: Any) -> Any:
    """A copy of a parameter as Python wrote it: a tuple, infinity and a number that is not one have their own words in JSON."""
    if isinstance(value, list):
        return [as_read(item) for item in value]
    if isinstance(value, dict):
        if value.keys() == {"float"} and value["float"] in ("nan", "inf", "-inf"):
            return float(value["float"])
        if value.keys() == {"tuple"} and isinstance(value["tuple"], list):
            return tuple(as_read(value["tuple"]))
        return {key: as_read(item) for key, item in value.items()}
    return value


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
    """The class of `n4m.roles.RidgePLS`."""
    module, _, attribute = name.rpartition(".")
    try:
        return getattr(import_module(module), attribute)
    except (ImportError, AttributeError) as error:
        raise ValueError(f"The recipe names `{name}`, which n4m does not have.") from error
