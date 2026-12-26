"""Host of a Core run for scikit-learn, and for the classes with its interface.

Core keeps the folds, the selection and the scores. It calls this object for each fit,
transform and prediction of an operator that Methods does not have.

A fitted object travels as a pickle, and loading a pickle runs code: Core never opens one,
and this host does so only when a call predicts with a stored model. Open no file from a
source that you do not trust.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import pickle
import random
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from functools import cache
from importlib import import_module, metadata
from itertools import count
from typing import Any
from uuid import uuid4

_ROLES = ("transformer", "regressor", "classifier", "splitter")


class SklearnHost:
    """Runs the operators ``python:<module>.<class>`` of one session."""

    language = "python"

    def __init__(self) -> None:
        self._objects: dict[str, Any] = {}
        self._fitted: dict[int, Any] = {}
        self._handles = count(1)

    def recipe(self, value: Any) -> Any:
        """Write the classes and the objects of a recipe as references. Core refuses those that have no role.

        An operator with a method ``recipe_steps`` stands for several steps, and writes them itself.
        """
        if isinstance(value, Mapping):
            # Each choice of a generator is a list of steps.
            value = {key: [item if _writes_steps(item) is None else _steps([item]) for item in items] if key in ("_or_", "_chain_") and isinstance(items, list) else items for key, items in value.items()}
            return {key: self.recipe(_search(item) if key in ("finetune_params", "tuning") else item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [{"split": self.recipe(item)} if _role(item) == "splitter" else self.recipe(item) for item in _steps(value)]
        if hasattr(value, "tolist"):
            return value.tolist()
        cls = value if isinstance(value, type) else type(value)
        if method := _methods_id(cls):
            if cls is value:
                return f"n4m:{method}"
            defaults, params = _defaults(cls), value.get_params(deep=False)
            return {"class": f"n4m:{method}", "params": {key: self.recipe(item) for key, item in params.items() if item is not defaults[key]}}
        if cls is value:
            return f"python:{self._name(value)}"
        if value is None or isinstance(value, (str, int, float)):
            return value
        try:
            return self._operator(value)
        except TypeError:
            name = f"object.{_digest(value)}.{self._name(type(value), _role(value))}"
        self._objects[name] = value
        return {"class": f"python:{name}"}

    def _name(self, cls: type, role: str | None = None) -> str:
        """Module and class. The role comes before them when the object has another one than its class."""
        name, public = f"{cls.__module__}.{cls.__qualname__}", f"{cls.__module__.split('._')[0]}.{cls.__qualname__}"
        name = public if self._find(public) is cls else name
        return name if role in (None, _role(cls)) else f"as_{role}.{name}"

    def _operator(self, value: Any) -> dict[str, Any]:
        """An object as its class and the parameters that differ from the defaults, or a TypeError."""
        cls = type(value)
        defaults, params = _defaults(cls), value.get_params(deep=False) if hasattr(value, "get_params") else getattr(value, "__dict__", {})
        if self._find(self._name(cls)) is not cls or not defaults.keys() <= params.keys():
            raise TypeError(f"{cls.__qualname__} has no text")
        params = {key: self._text(params[key]) for key, default in defaults.items() if params[key] is not default}
        return {"class": f"python:{self._name(cls, _role(value))}", "params": params}

    def _text(self, value: Any) -> Any:
        """A parameter as JSON, which `_read` reads back with the same types, or a TypeError."""
        if isinstance(value, dict) and not {"class", "tuple"} & value.keys():
            value = {key: self._text(item) for key, item in value.items()}
        elif type(value) in (list, tuple):
            items = [self._text(item) for item in value]
            value = {"tuple": items} if isinstance(value, tuple) else items
        elif hasattr(value, "get_params") and not isinstance(value, type):
            return self._operator(value)
        if not _is_json(value):
            raise TypeError(f"{type(value).__qualname__} has no text")
        return value

    def __call__(self, fields: str, x: Any, y: Any, state: bytes | None) -> tuple[str, bytes | None]:
        """Answer one frame of Core."""
        import numpy as np

        call = json.loads(fields)
        action, name, rows, fitted = call["action"], call["operator"], call["rows"], self._fitted.get(call["handle"])
        if action == "open_study":
            from ._optuna_host import OptunaStudy

            handle = next(self._handles)
            self._fitted[handle] = OptunaStudy(call["params"])
            return json.dumps({"handle": handle}), None
        if action in ("ask_trial", "report_trial", "tell_trial"):
            return json.dumps({"result": getattr(fitted, action.removesuffix("_trial"))(**call["params"])}), None
        if action == "describe":
            return json.dumps({"operator": self._describe(name)}), None
        if action == "release":
            self._fitted.pop(call["handle"], None)
            return "{}", None
        if action == "export":
            return "{}", pickle.dumps(fitted)
        if action == "load":
            return self._keep(pickle.loads(state or b""), [])
        x = np.frombuffer(x, dtype="=f8").reshape(rows["x"])
        y = None if y is None else np.frombuffer(y, dtype="=f8").reshape(rows["y"])
        y = y[:, 0] if y is not None and y.shape[1] == 1 else y
        seed, seeded = call["task"]["seed"], []
        with _global_generators(seed, seeded):
            if action == "split":
                groups = [] if rows["groups"] is None else [rows["groups"]]
                splits = _seeded(self._make(name, call["params"]), seed, seeded).split(x, y, *groups)
                folds = [{"train": np.asarray(train).tolist(), "validation": np.asarray(test).tolist()} for train, test in splits]
            elif action == "fit":
                fitted = _seeded(self._make(name, call["params"]), seed, seeded)
                y = y.astype(int) if _role(fitted) == "classifier" else y
                weight = {} if rows["sample_weight"] is None else {"sample_weight": np.asarray(rows["sample_weight"])}
                fitted.fit(x, *([] if y is None else [y]), **weight)
            elif action == "mask":
                block = np.asarray(fitted.get_mask(x, *([] if y is None else [y])), dtype=bool)
            elif action == "predict_proba" and not hasattr(fitted, action):
                return "{}", None
            else:
                block = getattr(fitted, action)(x)
        if action in ("split", "fit"):
            return self._keep(fitted, seeded) if action == "fit" else (json.dumps({"folds": folds, "seeded": seeded}), None)
        block = np.asarray(block.toarray() if hasattr(block, "toarray") else block, dtype="<f8")
        block = block.reshape(len(block), -1)
        return json.dumps({"shape": block.shape, "seeded": seeded}), block.tobytes()

    def _keep(self, fitted: Any, seeded: list[str]) -> tuple[str, None]:
        handle = next(self._handles)
        self._fitted[handle] = fitted
        classes = [int(label) for label in fitted.classes_] if _role(fitted) == "classifier" else None
        return json.dumps({"handle": handle, "classes": classes, "seeded": seeded}), None

    def _find(self, name: str) -> Any:
        """The object or the class of a reference, or None."""
        if name in self._objects:
            return self._objects[name]
        module, _, attribute = (name.partition(".")[2] if name.startswith("as_") else name).rpartition(".")
        if not module:
            return None
        try:
            found = getattr(import_module(module), attribute, None)
        except (ImportError, TypeError, ValueError):
            return None
        return found if isinstance(found, type) else None

    def _describe(self, name: str) -> dict[str, Any] | None:
        # An object of another session is known by its class, which is enough to load its fitted state.
        gone = name.startswith("object.") and name not in self._objects
        found = self._find(name.split(".", 2)[2] if gone else name)
        said = next((role for role in _ROLES if f"as_{role}." in name), None)
        role = said or _role(found)
        if found is None or role is None:
            return None
        cls = found if isinstance(found, type) else type(found)
        bases = {base.__name__ for base in cls.__mro__}
        capabilities = ["column_aligned"] if "OneToOneFeatureMixin" in bases else []
        capabilities += [name for name in ("inverse_transform", "predict_proba") if hasattr(found, name)]
        if role == "splitter":
            inputs = {"y": "optional", "groups": "required" if "GroupsConsumerMixin" in bases else "none"}
            # Those of scikit-learn only count the rows, so they can come after a transform.
            inputs |= {"x": "none"} if cls.__module__.startswith("sklearn.model_selection") else {}
        else:
            reads = inspect.signature(cls.fit).parameters
            inputs = {name: "optional" for name in ("y", "sample_weight") if name in reads}
            inputs |= {"y": "required"} if role in ("regressor", "classifier") else {}
        # An object has the parameters of the objects inside it, as `ridge__alpha` in a Pipeline.
        inside = hasattr(found, "get_params") and not isinstance(found, type)
        params = found.get_params() if inside else _defaults(cls)
        params = [{"name": key, "type": "any", "default": item if _is_json(item) else None} for key, item in params.items()]
        # The recipe says if a transformer changes the rows or makes copies of them.
        roles = [role, "augmenter"] if role == "transformer" else [role]
        return {"roles": roles, "capabilities": capabilities, "inputs": inputs, "params": params, "library": _library_of(cls)}

    def _make(self, name: str, params: Mapping[str, Any]) -> Any:
        """A new unfitted operator. A number keeps its type: ``max_samples=1.0`` is all rows, and 1 is one row."""
        if name.startswith("object.") and name not in self._objects:
            raise RuntimeError(f"`{name}` was made in another session and its recipe has no text for it: pass the recipe again to `run_pipeline`")
        found = self._find(name)
        values = {key: self._read(item) for key, item in params.items()}
        if isinstance(found, type):
            own = _defaults(found)
            made = found(**{key: item for key, item in values.items() if key in own or "__" not in key})
            values = {key: item for key, item in values.items() if key not in own and "__" in key}
        else:
            from sklearn.base import clone

            made = clone(found, safe=False)
        for key, item in values.items():
            # `cfg__depth` is a parameter of the object `cfg`, or an entry of this dictionary.
            outer, _, inner = key.partition("__")
            held = made.get_params(deep=False).get(outer) if inner else None
            if isinstance(held, dict):
                held = place = copy.deepcopy(held)
                *path, last = inner.split("__")
                for part in path:
                    place = place.setdefault(part, {})
                key, place[last], item = outer, item, held
            made.set_params(**{key: item})
        return made

    def _read(self, item: Any) -> Any:
        """A parameter that `_text` wrote."""
        if isinstance(item, list):
            return [self._read(value) for value in item]
        if not isinstance(item, dict):
            return item
        if isinstance(item.get("class"), str):
            return self._make(item["class"].removeprefix("python:"), item.get("params") or {})
        if item.keys() == {"tuple"}:
            return tuple(self._read(item["tuple"]))
        return {key: self._read(value) for key, value in item.items()}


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


def _digest(value: Any) -> str:
    """Two objects that differ never have one name, in this session or in another."""
    try:
        return hashlib.sha256(pickle.dumps(value)).hexdigest()[:12]
    except (pickle.PicklingError, AttributeError, TypeError):
        return uuid4().hex[:12]


@cache
def _packages() -> Mapping[str, list[str]]:
    return metadata.packages_distributions()


def _library_of(cls: type) -> str | None:
    """Name and version of the distribution of a class. The code of the user has none."""
    names = _packages().get(cls.__module__.partition(".")[0])
    return f"{names[0]} {metadata.version(names[0])}" if names else None


def _writes_steps(step: Any) -> Any:
    """The operator of a step that stands for several steps, or None."""
    operator = step.get("model", step.get("residual")) if isinstance(step, Mapping) else step
    return operator if hasattr(operator, "recipe_steps") and not isinstance(operator, type) else None


def _steps(value: Any) -> list[Any]:
    steps: list[Any] = []
    for step in value:
        operator = _writes_steps(step)
        if operator is not None:
            steps = operator.recipe_steps(steps, step if isinstance(step, Mapping) else {})
        elif steps and isinstance(steps[-1], Mapping) and "merge" in steps[-1] and _role(step) in ("classifier", "regressor"):
            # The name of a class does not say that it is a model, and a merge can ask for one.
            steps = [*steps, {"model": step}]
        else:
            steps = [*steps, step]
    return steps


def _role(operator: Any) -> str | None:
    if hasattr(operator, "split") and hasattr(operator, "get_n_splits"):
        return "splitter"
    if hasattr(operator, "get_mask"):
        return "sample_filter"
    if not hasattr(operator, "fit") or not (hasattr(operator, "predict") or hasattr(operator, "transform")):
        return None
    if not hasattr(operator, "predict"):
        return "transformer"
    from sklearn.base import is_classifier

    cls = operator if isinstance(operator, type) else type(operator)
    known = any(base.__name__ == "ClassifierMixin" for base in cls.__mro__)
    return "classifier" if known or (cls is not operator and is_classifier(operator)) else "regressor"


def _methods_id(cls: type) -> str | None:
    """The operator of a class of `n4m.roles`. Core runs it without this host."""
    return getattr(cls, "_method_id", None) if cls.__module__.partition(".")[0] == "n4m" else None


def _defaults(cls: type) -> dict[str, Any]:
    named = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    found = [item for item in inspect.signature(cls).parameters.values() if item.kind in named]
    return {item.name: None if item.default is item.empty else item.default for item in found}


def _is_json(value: Any) -> bool:
    try:
        return bool(json.loads(json.dumps(value)) == value)
    except (TypeError, ValueError):
        return False


def _seeded(operator: Any, seed: int, seeded: list[str]) -> Any:
    """Give the seed of the step to each seed parameter that the user left empty, nested ones too."""
    fits = hasattr(operator, "get_params")
    params = operator.get_params() if fits else vars(operator)
    empty = {key: seed for key, item in params.items() if item is None and key.rpartition("__")[2] in ("random_state", "seed")}
    if empty and (fits or getattr(operator, "shuffle", True)):
        operator.set_params(**empty) if fits else vars(operator).update(empty)
        seeded += empty
    return operator


@contextmanager
def _global_generators(seed: int, seeded: list[str]) -> Iterator[None]:
    """Seed the generators that an operator without a seed parameter draws from, then put them back."""
    import numpy as np

    numpy, torch = np.random, sys.modules.get("torch")
    generators = {
        "global NumPy generator": (numpy.get_state, numpy.set_state, numpy.seed, numpy.random),
        "global Python generator": (random.getstate, random.setstate, random.seed, random.random),
    }
    if torch is not None:
        generators["global PyTorch generator"] = (torch.get_rng_state, torch.set_rng_state, torch.manual_seed, lambda: float(torch.rand(1)))
    before, first = {}, {}
    for name, (read, _, start, draw) in generators.items():
        before[name] = read()
        start(seed)
        first[name] = draw()
        start(seed)
    try:
        yield
    finally:
        for name, (_, write, _, draw) in generators.items():
            if draw() != first[name]:
                seeded.append(name)
            write(before[name])
