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
import math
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

from ._recipe import write_recipe

_ROLES = ("transformer", "regressor", "classifier", "splitter")


class SklearnHost:
    """Runs the operators ``python:<module>.<class>`` of one session.

    The host of another library is a subclass that describes its operators in ``_describe``
    and makes an unfitted one in ``_make``, with the methods of scikit-learn. Whole numbers
    in ``y`` are classes: an operator with the two roles learns what the task gives.
    """

    language = "python"

    def __init__(self) -> None:
        self._objects: dict[str, Any] = {}
        self._fitted: dict[int, Any] = {}
        self._handles = count(1)

    def recipe(self, value: Any) -> Any:
        """Write the classes and the objects of a recipe as references. Core refuses those that have no role."""
        return write_recipe(value, self.reference)

    def owns(self, operator: Any) -> bool:
        """Whether this host runs the class or the object `operator`."""
        return _role(operator) is not None

    def reference(self, value: Any) -> Any:
        """The name of a class, or of an object with its parameters."""
        if isinstance(value, type):
            return f"python:{self._name(value)}"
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
        if isinstance(value, dict) and not {"class", "tuple", "dict", "float"} & value.keys():
            if not all(isinstance(key, str) for key in value):  # JSON would write the class 0 as "0".
                value = {"dict": [[self._text(key), self._text(item)] for key, item in value.items()]}
            else:
                value = {key: self._text(item) for key, item in value.items()}
        elif isinstance(value, float) and not math.isfinite(value):  # JSON has no infinity.
            value = {"float": str(float(value))}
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
        classifies = call["task"]["role"] == "classifier"
        if action == "load":
            return self._keep(pickle.loads(state or b""), [], classifies)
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
                y = y.astype(int) if classifies else y
                weight = {} if rows["sample_weight"] is None else {"sample_weight": np.asarray(rows["sample_weight"])}
                known = {}
                if getattr(fitted, "_requires_wavelengths", False) and (nm := _wavelengths(rows["axis"])) is not None:
                    known["wavelengths"] = fitted._wavelengths = nm  # `transform` reads them from the object, also in a later session.
                fitted.fit(x, *([] if y is None else [y]), **weight, **known)
            elif action == "mask":
                known = {column: np.asarray(cells) for column, cells in rows["metadata"].items()}
                known = {"metadata": known} if "metadata" in inspect.signature(fitted.get_mask).parameters else {}
                block = np.asarray(fitted.get_mask(x, *([] if y is None else [y]), **known), dtype=bool)
            elif action == "predict_proba" and not hasattr(fitted, action):
                return "{}", None
            else:
                block = getattr(fitted, action)(x)
        if action in ("split", "fit"):
            return self._keep(fitted, seeded, classifies) if action == "fit" else (json.dumps({"folds": folds, "seeded": seeded}), None)
        block = np.asarray(block.toarray() if hasattr(block, "toarray") else block, dtype="<f8")
        block = block.reshape(len(block), -1)
        return json.dumps({"shape": block.shape, "seeded": seeded}), block.tobytes()

    def _keep(self, fitted: Any, seeded: list[str], classifies: bool) -> tuple[str, None]:
        import numpy as np

        handle = next(self._handles)
        self._fitted[handle] = fitted
        # A classifier of several targets has a list of classes for each one.
        known = getattr(fitted, "classes_", None) if classifies else None
        several = known is None or any(np.ndim(label) for label in known)
        classes = None if several else [int(label) for label in known]
        return json.dumps({"handle": handle, "classes": classes, "seeded": seeded}), None

    def _find(self, name: str) -> Any:
        """The object or the class of a reference, or None."""
        name = _bare(name)
        if name in self._objects:
            return self._objects[name]
        module, _, attribute = name.rpartition(".")
        if not module:
            return None
        try:
            found = getattr(import_module(module), attribute, None)
        except (ImportError, TypeError, ValueError):
            return None
        return found if isinstance(found, type) else None

    def _describe(self, name: str) -> dict[str, Any] | None:
        # An object of another session is known by its class, which is enough to load its fitted state.
        gone = _bare(name).startswith("object.") and _bare(name) not in self._objects
        found = self._find(_bare(name).split(".", 2)[2] if gone else name)
        said = next((role for role in _ROLES if f"as_{role}." in name), None)
        role = said or _role(found)
        if found is None or role is None:
            return None
        cls = found if isinstance(found, type) else type(found)
        bases = {base.__name__ for base in cls.__mro__}
        capabilities = ["column_aligned"] if "OneToOneFeatureMixin" in bases else []
        capabilities += ["open_params"] if "_BaseComposition" in bases else []
        capabilities += [name for name in ("inverse_transform", "predict_proba") if hasattr(found, name)]
        if role == "splitter":
            inputs = {"y": "optional", "groups": "required" if "GroupsConsumerMixin" in bases else "none"}
            # Those of scikit-learn only count the rows, so they can come after a transform.
            inputs |= {"x": "none"} if cls.__module__.startswith("sklearn.model_selection") else {}
        else:
            reads = inspect.signature(cls.fit).parameters
            inputs = {name: "optional" for name in ("y", "sample_weight") if name in reads}
            inputs |= {"y": "required"} if role in ("regressor", "classifier", "model") else {}
            if role == "sample_filter" and (y := inspect.signature(cls.get_mask).parameters.get("y")):
                inputs["y"] = "required" if y.default is y.empty else "optional"
        # An object has the parameters of the objects inside it, as `ridge__alpha` in a Pipeline.
        inside = hasattr(found, "get_params") and not isinstance(found, type)
        params = found.get_params() if inside else _defaults(cls)
        params = [{"name": key, "type": "any", "default": item if _is_json(item) else None} for key, item in params.items()]
        # The recipe says if a transformer changes the rows or makes copies of them.
        roles = {"transformer": [role, "augmenter"], "model": ["regressor", "classifier"]}.get(role, [role])
        return {"roles": roles, "capabilities": capabilities, "inputs": inputs, "params": params, "library": _library_of(cls)}

    def _make(self, name: str, params: Mapping[str, Any]) -> Any:
        """A new unfitted operator. A number keeps its type: ``max_samples=1.0`` is all rows, and 1 is one row."""
        if _bare(name).startswith("object.") and _bare(name) not in self._objects:
            raise RuntimeError(f"`{name}` was made in another session and its recipe has no text for it: pass the recipe again to `run_pipeline`")
        found = self._find(name)
        values = {key: self._read(item) for key, item in params.items()}
        if isinstance(found, type):
            own = _defaults(found)
            # A file has no tuples: `[0, 1]` for a parameter such as `feature_range=(0, 1)` is one.
            values = {key: tuple(item) if isinstance(item, list) and isinstance(own.get(key), tuple) else item for key, item in values.items()}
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
        if item.keys() == {"float"} and isinstance(item["float"], str):
            return float(item["float"])
        if item.keys() == {"dict"} and isinstance(item["dict"], list):
            return {self._read(key): self._read(value) for key, value in item["dict"]}
        return {key: self._read(value) for key, value in item.items()}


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


def _bare(name: str) -> str:
    """The name without the role that the recipe gives to the operator."""
    return name.partition(".")[2] if name.startswith("as_") else name


def _role(operator: Any) -> str | None:
    """The role of an operator. A model that does not say whether it learns numbers or classes is a `model`."""
    if hasattr(operator, "split") and hasattr(operator, "get_n_splits"):
        return "splitter"
    if hasattr(operator, "get_mask"):
        return "sample_filter"
    if not hasattr(operator, "fit") or not (hasattr(operator, "predict") or hasattr(operator, "transform")):
        return None
    if not hasattr(operator, "predict"):
        return "transformer"
    from sklearn.base import is_classifier, is_regressor

    cls = operator if isinstance(operator, type) else type(operator)
    for role, declares in (("classifier", is_classifier), ("regressor", is_regressor)):
        known = any(base.__name__ == f"{role.capitalize()}Mixin" for base in cls.__mro__) or getattr(cls, "_estimator_type", None) == role
        if known or (cls is not operator and declares(operator)):
            return role
    return "model"


def _wavelengths(axis: tuple[str, list[float]] | None) -> Any:
    """The positions of the columns in nm, when the spectra have an axis."""
    import numpy as np

    if axis is None:
        return None
    unit, values = axis
    positions = np.asarray(values, dtype=float)
    return {"nm": lambda: positions, "um": lambda: positions * 1e3, "cm-1": lambda: 1e7 / positions}.get(unit, lambda: None)()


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
