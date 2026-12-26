"""A recipe of Python objects, written in the recipe language of DAG-ML."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any


def write_recipe(value: Any, reference: Callable[[Any], Any]) -> Any:
    """Write a recipe as JSON values.

    A class or an object of the package `n4m` becomes its `n4m:` name with the parameters
    that differ from the defaults. `reference` names each other class, object and function.
    """
    if isinstance(value, Mapping):
        return {key: write_recipe(_search(item) if key in ("finetune_params", "tuning") else item, reference) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        items = [write_recipe(item, reference) for item in value]
        return [{"split": item} if _is_splitter(old) else item for old, item in zip(value, items, strict=True)]
    if isinstance(value, str) and value.startswith("n4m."):
        return n4m_reference(_imported(value))
    if hasattr(value, "tolist"):
        return value.tolist()
    if value is None or isinstance(value, (str, int, float)):
        return value
    if (value if isinstance(value, type) else type(value)).__module__.startswith("n4m."):
        return n4m_reference(value)
    return reference(value)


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


def _is_splitter(operator: Any) -> bool:
    return hasattr(operator, "split") and hasattr(operator, "get_n_splits")


def _imported(name: str) -> Any:
    from importlib import import_module

    module, _, attribute = name.rpartition(".")
    try:
        return getattr(import_module(module), attribute)
    except (ImportError, AttributeError) as error:
        raise ValueError(f"The recipe names `{name}`, which n4m does not have.") from error
