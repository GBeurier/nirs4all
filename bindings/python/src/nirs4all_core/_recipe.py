"""A recipe of Python objects, written in the recipe language of DAG-ML."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

#: The keys that hold steps. The other lists hold operators of one step, as `concat_transform`.
_STEP_LISTS = ("dsl", "pipeline", "steps", "branch", "_or_", "_chain_")
#: The keys whose operators transform the spectra.
_TRANSFORMS = ("preprocessing", "processing", "transform", "feature_augmentation", "concat_transform")


def write_recipe(value: Any, reference: Callable[..., Any], *, _steps: bool = True, _transforms: bool = False) -> Any:
    """Write a recipe as JSON values.

    A class or an object of the package `n4m` becomes its `n4m:` name with the parameters
    that differ from the defaults. `reference` names each other class, object and function;
    it gets `role="transformer"` for a model that the recipe uses to transform the spectra.
    A step that is an object of `n4m` with `predict` is a model, also when it can transform.
    An operator with a method `recipe_steps` stands for several steps, and writes them itself.
    """
    if isinstance(value, Mapping):
        # Each choice of a generator is a list of steps.
        value = {key: [[item] if _writer(item) else item for item in _of_one_kind(items)] if key in ("_or_", "_chain_") and isinstance(items, list) else items for key, items in value.items()}
        written = {}
        for key, item in value.items():
            if key in ("branch", "steps") and isinstance(item, Mapping):  # The steps of each name.
                written[key] = {name: write_recipe(steps, reference, _steps=_steps) for name, steps in item.items()}
            else:
                item = _search(item) if key in ("finetune_params", "tuning") else item
                written[key] = write_recipe(item, reference, _steps=_steps and key in _STEP_LISTS, _transforms=key in _TRANSFORMS)
        return written
    if isinstance(value, (list, tuple)):
        items = []
        for old in _expanded(value) if _steps else value:
            item = write_recipe(old, reference, _steps=_steps, _transforms=_transforms)
            key = "split" if _is_splitter(old) else "model" if _steps and _is_n4m(old) and hasattr(old, "predict") else None
            items.append({key: item} if key else item)
        return items
    if isinstance(value, str) and value.startswith("n4m."):
        return n4m_reference(_imported(value))
    if hasattr(value, "tolist"):
        return value.tolist()
    if value is None or isinstance(value, (str, int, float)):
        return value
    if _is_n4m(value):
        return n4m_reference(value)
    return reference(value, role="transformer") if _transforms and _is_both(value) else reference(value)


def _of_one_kind(choices: list[Any]) -> list[Any]:
    """The choices of one step. Beside a transformer, a model that also transforms, such as `RFE`, is a transformer."""
    if not any(hasattr(choice, "transform") and not hasattr(choice, "predict") for choice in choices):
        return choices
    return [{"preprocessing": choice} if _is_both(choice) else choice for choice in choices]


def _is_both(operator: Any) -> bool:
    return hasattr(operator, "transform") and hasattr(operator, "predict")


def _writer(step: Any) -> Any:
    """The operator of a step that stands for several steps, or None."""
    operator = step.get("model", step.get("residual")) if isinstance(step, Mapping) else step
    return operator if hasattr(operator, "recipe_steps") and not isinstance(operator, type) else None


def _expanded(value: Any) -> list[Any]:
    """The steps, each operator that stands for several steps replaced by them."""
    steps: list[Any] = []
    for step in value:
        if (operator := _writer(step)) is not None:
            steps = operator.recipe_steps(steps, step if isinstance(step, Mapping) else {})
        elif steps and isinstance(steps[-1], Mapping) and "merge" in steps[-1] and hasattr(step, "fit") and hasattr(step, "predict"):
            # The name of a class does not say that it is a model, and a merge can ask for one.
            steps = [*steps, {"model": step}]
        else:
            steps = [*steps, step]
    return steps


def n4m_reference(value: Any) -> Any:
    """The `n4m:` name of a class, or of an object with its parameters."""
    from ._native import UnsupportedRecipe

    cls = value if isinstance(value, type) else type(value)
    method = getattr(cls, "_method_id", None)
    if not method:
        raise UnsupportedRecipe(f"`{cls.__qualname__}` of n4m has no name in a recipe. Use the class of `n4m.roles` with the same method.")
    if cls is value:
        return f"n4m:{method}"
    params, defaults = (write_recipe(item.get_params(deep=False), n4m_reference) for item in (value, cls()))
    params = {name: item for name, item in params.items() if item != defaults[name]}
    return {"class": f"n4m:{method}", "params": params} if params else f"n4m:{method}"


def _search(options: Any) -> Any:
    """The options of a search, with its ranges written as objects."""
    if not isinstance(options, Mapping):
        return options
    return {key: _ranges(item) if key in ("model_params", "train_params", "space") else item for key, item in options.items()}


def _ranges(values: Any) -> Any:
    """A tuple of two numbers is a range, and JSON has lists only."""
    if isinstance(values, Mapping):
        return {key: _ranges(item) for key, item in values.items()}
    if isinstance(values, tuple) and len(values) == 2 and all(type(item) in (int, float) for item in values):
        return {"type": "int" if all(type(item) is int for item in values) else "float", "low": values[0], "high": values[1]}
    return values


def _is_n4m(value: Any) -> bool:
    return (value if isinstance(value, type) else type(value)).__module__.startswith("n4m.")


def _is_splitter(operator: Any) -> bool:
    return hasattr(operator, "split") and hasattr(operator, "get_n_splits")


def _imported(name: str) -> Any:
    from importlib import import_module

    module, _, attribute = name.rpartition(".")
    try:
        return getattr(import_module(module), attribute)
    except (ImportError, AttributeError) as error:
        raise ValueError(f"The recipe names `{name}`, which n4m does not have.") from error
