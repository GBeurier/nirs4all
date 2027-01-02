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
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from enum import Enum
from functools import cache
from importlib import import_module, metadata
from itertools import count
from numbers import Integral
from typing import Any
from uuid import uuid4

from . import _metrics
from ._host_worker import HostWorker
from ._recipe import enum_member, enum_text, is_splitter, write_recipe

# The numbers of a sparse table with its zeros, 1 GiB. A sparse table of spectra can need more memory than the machine has.
_MOST_CELLS = 2**27
_ROLES = ("transformer", "regressor", "classifier", "splitter")
# Each column of their answer is a sum of columns, with a constant. `SelectorMixin` keeps columns.
_AFFINE_TRANSFORMS = {"StandardScaler", "MinMaxScaler", "MaxAbsScaler", "RobustScaler", "PCA", "TruncatedSVD", "SelectorMixin"}
# The calls that can name an argument on the rows.
_ROW_CALLS = ("fit", "transform", "predict", "predict_proba")
# Their fit scores the estimator inside them, and scikit-learn gives such a prediction no argument on its rows.
_SCORE_INSIDE = {"BaseSearchCV", "RFECV", "RANSACRegressor"}


class SklearnHost:
    """Runs the operators ``python:<module>.<class>`` of one session.

    The host of another library is a subclass that describes its operators in ``_describe``
    and makes an unfitted one in ``_make``, with the methods of scikit-learn. Whole numbers
    in ``y`` are classes: an operator with the two roles learns what the task gives.

    A source with an image, a series or words comes to its step in this form, as an array of
    any rank or a table of objects. An operator with the attribute ``reads_sources`` takes
    every source: ``X`` is then a dictionary of the blocks by name, and ``source_masks`` says
    which samples each source has when some lack one. When this attribute is a tuple of names, the
    model needs these sources only.
    """

    language = "python"

    def __init__(self) -> None:
        self._objects: dict[str, Any] = {}
        self._fitted: dict[int, Any] = {}
        self._handles = count(1)

    def __getstate__(self) -> dict[str, Any]:
        """The host without its fitted objects, for a worker process."""
        return {key: value for key, value in self.__dict__.items() if key not in ("_fitted", "_handles")}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state, _fitted={}, _handles=count(1))

    def worker(self) -> HostWorker:
        """This host in its own process, for one worker of ``n_jobs``."""
        return HostWorker(self)

    def recipe(self, value: Any) -> Any:
        """Write the classes and the objects of a recipe as references. Core refuses those that have no role."""
        return write_recipe(value, self.reference)

    def owns(self, operator: Any) -> bool:
        """Whether this host runs the class or the object `operator`."""
        return _role(operator) is not None

    def reference(self, value: Any, role: str | None = None) -> Any:
        """The name of a class, or of an object with its parameters.

        `role` is the one that the recipe asks for, as `transformer` for an `RFE` in a `preprocessing` step.
        """
        if role in ("chart_renderer", "metric"):
            own = _definition(value)
            name = f"{own.__module__}.{own.__qualname__}"
            if self._find(name, any_object=True) is not value:
                # The bytes of a function can differ each time, and a recipe can name its metric twice.
                known = (own for own, kept in self._objects.items() if kept is value and own.endswith(f".{name}"))
                name = next(known, None) or f"object.{_digest(value)}.{name}"
                self._objects[name] = value
            return f"python:{name}" if role == "chart_renderer" else {"class": f"python:{name}", "name": _metrics.name_of(value)}
        if isinstance(value, type):
            return f"python:{self._name(value, role)}"
        try:
            return self._operator(value, role)
        except TypeError:
            name = f"object.{_digest(value)}.{self._name(type(value), role or _role(value))}"
        self._objects[name] = value
        return {"class": f"python:{name}"}

    def _name(self, cls: type, role: str | None = None) -> str:
        """Module and class. The role comes before them when the object has another one than its class."""
        name, public = f"{cls.__module__}.{cls.__qualname__}", f"{cls.__module__.split('._')[0]}.{cls.__qualname__}"
        name = public if self._find(public) is cls else name
        return name if role in (None, _role(cls)) else f"as_{role}.{name}"

    def _operator(self, value: Any, role: str | None = None) -> dict[str, Any]:
        """An object as its class and the parameters that differ from the defaults, or a TypeError."""
        cls, estimator = type(value), hasattr(value, "get_params")
        if _keeps_its_fit(value):
            raise TypeError(f"{cls.__qualname__} holds a trained object")
        defaults, params = _defaults(cls), _params(value) if estimator else getattr(value, "__dict__", {})
        if self._find(self._name(cls)) is not cls or not defaults.keys() <= params.keys():
            raise TypeError(f"{cls.__qualname__} has no text")
        # A class such as those of LightGBM takes more parameters than it names, through `**kwargs`.
        if estimator and not params.keys() <= defaults.keys():
            with suppress(TypeError):  # A class with a required argument
                defaults = {**_params(cls()), **defaults}
        names = params if estimator else defaults
        params = {key: self._text(params[key]) for key in names if key not in defaults or params[key] is not defaults[key]}
        name = self._name(cls, role or _role(value))
        if _lost(self._make(name, params), value):
            raise TypeError(f"the parameters of {cls.__qualname__} do not hold all its settings")
        return {"class": f"python:{name}", "params": params}

    def _text(self, value: Any) -> Any:
        """A parameter as JSON, which `_read` reads back with the same types, or a TypeError."""
        if isinstance(value, Enum):
            return enum_text(value)
        if isinstance(value, dict) and not {"class", "tuple", "dict", "float", "enum"} & value.keys():
            # JSON would write the class 0 as "0", and a recipe sorts its keys.
            if not all(isinstance(key, str) for key in value) or list(value) != sorted(value):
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
        if action == "render":
            draw = self._find(name, any_object=True)
            if not callable(draw):
                raise ValueError(f"Python has no renderer named `{name}`")
            picture = draw(call["params"]["chart"])
            if hasattr(picture, "savefig"):
                from io import BytesIO

                kind, stream = call["params"]["format"], BytesIO()
                picture.savefig(stream, format=kind)
                return json.dumps({"result": kind}), stream.getvalue()
            content = picture["content"]
            return json.dumps({"result": picture["format"]}), content.encode() if isinstance(content, str) else bytes(content)
        if call["task"]["role"] == "metric":
            metric = self._find(name, any_object=True)
            if action == "describe":
                known = None if metric is None else {"roles": [], "library": _library_of(_definition(metric))}
                return json.dumps({"operator": known}), None
            return json.dumps({"result": _metrics.value_of(_metrics.made(metric, call["params"]), rows, x, y)}), None
        if action == "open_study":
            from ._optuna_host import OptunaStudy

            handle = next(self._handles)
            self._fitted[handle] = OptunaStudy(call["params"])
            return json.dumps({"handle": handle}), None
        if action in ("ask_trial", "report_trial", "tell_trial"):
            return json.dumps({"result": getattr(fitted, action.removesuffix("_trial"))(**call["params"])}), None
        if action == "describe":
            made = None
            if call["task"]["role"] is not None:  # The operator of a step, before any fit.
                # Core keeps the trained operator of another session.
                made = None if self._is_gone(name) and hasattr(self._class_of(name), "for_rows") else self._make(name, call["params"])
                if hasattr(made, "_parameter_constraints"):
                    made._validate_params()
            described = self._describe(name, made)
            if made is not None:
                described = described and {**described, "inner_folds": _inner_folds(made), "sources": _named_sources(made), "columns": _columns(made)}
                if getattr(made, "reads_metadata_only", False):
                    described = {**described, "inputs": {"x": "none", "y": "none", "metadata": "required"}}
            return json.dumps({"operator": described}), None
        if action == "release":
            self._fitted.pop(call["handle"], None)
            return "{}", None
        if action == "export":
            return "{}", pickle.dumps(fitted)
        classifies = call["task"]["role"] == "classifier"
        if action == "load":
            return json.dumps(self._keep(pickle.loads(state or b""), [], classifies)), None
        x = np.frombuffer(x, dtype="=f8").reshape(rows["x"])
        x, masks = _sources(x, rows.get("sources") or [], getattr(self._find(name) if fitted is None else fitted, "reads_sources", False))
        y = None if y is None else np.frombuffer(y, dtype="=f8").reshape(rows["y"])
        y = y[:, 0] if y is not None and y.shape[1] == 1 else y
        seed, seeded, block = call["task"]["seed"], [], None
        views = {"views": rows["views"]} if rows.get("views") else {}  # For an operator with `reads_views`.
        with _global_generators(seed, seeded):
            if action == "split":
                groups = [] if rows["groups"] is None else [rows["groups"]]
                splitter = _seeded(self._make(name, call["params"]), seed, seeded)
                splits = splitter.split(x, y, *groups)
                folds = [{"train": np.asarray(train).tolist(), "validation": np.asarray(test).tolist()} for train, test in splits]
                if any(base.__name__ == "_RepeatedSplits" for base in type(splitter).__mro__):  # `RepeatedKFold` and `RepeatedStratifiedKFold`.
                    count = len(folds) // splitter.n_repeats
                    folds = [{**fold, "repetition": index // count} for index, fold in enumerate(folds)]
            elif action == "fit" and hasattr(found := self._find(name) if state is None else pickle.loads(state), "for_rows"):
                # It was trained before the run. `found` is its class when the recipe names its file.
                fitted = self._make(name, call["params"]) if state is None else found
                return json.dumps(self._keep(fitted.for_rows(x, y.astype(int) if classifies else None, rows.get("class_names"), **views), [], classifies)), None
            elif action == "fit":
                fitted = _seeded(self._make(name, call["params"]), seed, seeded)
                fitted = fitted if state is None else self._continued(fitted, state)
                y = y.astype(int) if classifies else y
                if classifies and y.ndim == 1 and any(type(part).__module__.startswith("xgboost.") for part in (fitted, *_parts(fitted))):
                    # XGBoost takes only the classes 0 to n - 1. The object keeps the classes of the dataset, also in its file.
                    fitted._dataset_classes, y = np.unique(y, return_inverse=True)
                known = {}
                unit, positions = rows["axis"] or (None, None)
                if unit == "nm" and getattr(fitted, "_requires_wavelengths", False):
                    known["wavelengths"] = fitted._wavelengths = np.asarray(positions, dtype=float)  # `transform` reads them from the object, also in a later session.
                # Core sends the rows that watch a training to an operator with `watched_training`.
                watch = {} if rows.get("watch") is None else {"watch": np.asarray(rows["watch"], dtype=int)}
                own = call["task"]["role"] == "transformer" and _has_own_fit_transform(fitted)
                made = self.call_rows(fitted, "fit_transform" if own else "fit", [x] if y is None else [x, y], rows, **known, **masks, **watch, **views)
                if own:
                    block = made[0] if isinstance(made, tuple) else made  # A PLS adds the scores of the target.
            elif action == "mask":
                known = {column: np.asarray(cells) for column, cells in rows["metadata"].items()}
                known = {"metadata": known} if "metadata" in inspect.signature(fitted.get_mask).parameters else {}
                block = np.asarray(fitted.get_mask(x, *([] if y is None else [y]), **known), dtype=bool)
            elif action == "predict_proba" and not hasattr(fitted, action):
                return "{}", None
            else:
                block = self.call_rows(fitted, action, [x], rows, **masks)
                if action == "predict" and hasattr(fitted, "_dataset_classes"):
                    block = fitted._dataset_classes[np.asarray(block, dtype=int)]
        if action == "split":
            return json.dumps({"folds": folds, "seeded": seeded}), None
        kept = self._keep(fitted, seeded, classifies) if action == "fit" else {"seeded": seeded}
        if block is None:
            return json.dumps(kept), None
        if hasattr(block, "toarray"):
            if math.prod(block.shape) > _MOST_CELLS:
                raise ValueError(f"{type(fitted).__name__} gives a sparse table of {block.shape[0]} rows and {block.shape[1]} columns, which needs "
                                 f"{8 * math.prod(block.shape)} bytes once each zero is written. Make fewer columns, for example with bins or fewer categories.")
            block = block.toarray()
        block = np.asarray(block, dtype="<f8")
        block = block.reshape(len(block), -1)
        return json.dumps({**kept, "shape": block.shape}), block.tobytes()

    @staticmethod
    def call_rows(operator: Any, action: str, data: Sequence[Any], rows: Mapping[str, Any], **others: Any) -> Any:
        """Call `action` of an operator, with the arguments on the rows that it and the operators inside it name.

        `rows` can have ``sample_weight``, ``sample_ids``, ``groups`` and ``metadata``, whose columns become one mapping for
        each row. scikit-learn routes them to the operators inside another one. When it cannot, the call is refused. With
        ``numbered_rows``, nobody gave the ``sample_ids``: an operator that they cannot reach goes without them.
        """
        import numpy as np

        known = {"sample_ids": rows.get("sample_ids"), "groups": rows.get("group_names") or rows.get("groups"), "metadata": rows.get("metadata")}
        known = {name: item for name, item in known.items() if item}
        chosen = known.keys() - ({"sample_ids"} if rows.get("numbered_rows") else set())

        def value(name: str) -> Any:
            if name == "metadata":
                return [dict(zip(known[name], cells, strict=True)) for cells in zip(*known[name].values(), strict=True)]
            return known[name] if name == "sample_ids" else np.asarray(weights if name == "sample_weight" else known[name])

        fits = action in ("fit", "fit_transform")
        weights = rows.get("sample_weight") if fits else None
        weighted = {} if weights is None else _weighted(operator, np.asarray(weights))
        given = {name: value(name) for name in known if _names(operator, action, name)}
        for name in chosen - given.keys() if action == "fit_transform" else ():
            if _names(operator, "fit", name) or _names(operator, "transform", name):
                raise ValueError(f"`{type(operator).__name__}` reads `{name}`, and its own `fit_transform` does not name it: add this argument to `fit_transform`")
        # Each reader has its own name for an argument, which shows whether scikit-learn brings it there.
        readers = {f"{name}__{at}": (name, *found) for name in known if not _reads(operator, name) for at, found in enumerate(_readers(operator, name))}
        grouped = _grouped(operator) if fits and "groups" not in given else None
        if not readers and grouped is None:
            return getattr(operator, action)(*data, **others, **given, **dict.fromkeys(weighted, value("sample_weight") if weighted else None))

        from sklearn import config_context

        readers |= {f"sample_weight__{at}": ("sample_weight", part, ()) for at, (path, part) in enumerate(weighted.items()) if path != "sample_weight"}
        requests = [(part, vars(part).get("_metadata_request")) for _, part, _ in readers.values()]
        try:
            with config_context(enable_metadata_routing=True):
                for alias, (name, part, _) in readers.items():
                    for call in _ROW_CALLS:
                        if _names(part, call, name) and hasattr(part, f"set_{call}_request"):
                            getattr(part, f"set_{call}_request")(**{name: alias})
                lost = _lost_readers(operator, action, readers)
                if refused := next((reason for alias, reason in lost.items() if readers[alias][0] in {*chosen, "sample_weight"}), None):
                    raise ValueError(refused)
                given |= {alias: value(readers[alias][0]) for alias in _arriving(operator, action, readers) - lost.keys()}
                if grouped is not None and _arriving(operator, action, ["groups"]):
                    given["groups"] = _groups(grouped, rows)
                if "sample_weight" in weighted:
                    given["sample_weight"] = value("sample_weight")
                return getattr(operator, action)(*data, **others, **given)
        finally:  # A fitted model of the user keeps its own requests.
            for part, request in requests:
                vars(part).pop("_metadata_request", None) if request is None else vars(part).update(_metadata_request=request)

    def _continued(self, made: Any, state: bytes) -> Any:
        """The operator `made`, whose fit starts from the weights of a fitted model."""
        return pickle.loads(state).set_params(**{**made.get_params(deep=False), "warm_start": True})

    def _keep(self, fitted: Any, seeded: list[str], classifies: bool) -> dict[str, Any]:
        import numpy as np

        handle = next(self._handles)
        self._fitted[handle] = fitted
        # A classifier of several targets has a list of classes for each one.
        known = getattr(fitted, "_dataset_classes", getattr(fitted, "classes_", None)) if classifies else None
        several = known is None or any(np.ndim(label) for label in known)
        classes = None if several else [int(label) for label in known]
        points = [[float(point) for point in edges[1:-1]] for edges in getattr(fitted, "bin_edges_", ())]
        return {"handle": handle, "classes": classes, "seeded": seeded, "result": points or None, "components": _fewer_components(fitted), **({"note": note} if (note := getattr(fitted, "_run_note", None)) else {})}

    def _find(self, name: str, *, any_object: bool = False) -> Any:
        """The object or the class of a reference, or None. `any_object`: also a function that a module has. A module that exists and does not load raises its own error."""
        name = _bare(name)
        if name in self._objects:
            return self._objects[name]
        module, _, attribute = name.rpartition(".")
        if not module:
            return None
        try:
            found = getattr(import_module(module), attribute, None)
        except (ModuleNotFoundError, TypeError, ValueError) as error:
            absent = getattr(error, "name", None)
            if absent and not f"{module}.".startswith(f"{absent}."):  # A package that this module imports.
                raise
            return None
        return found if any_object or isinstance(found, type) else None

    def _is_gone(self, name: str) -> bool:
        """Whether the name is that of an object of another session."""
        return _bare(name).startswith("object.") and _bare(name) not in self._objects

    def _class_of(self, name: str) -> Any:
        """The operator of a name. An object of another session is known by its class, which is enough to load its fitted state."""
        return self._find(_bare(name).split(".", 2)[2] if self._is_gone(name) else name)

    def _describe(self, name: str, made: Any = None) -> dict[str, Any] | None:
        found = self._class_of(name)
        said = next((role for role in (*_ROLES, "sample_filter", "model") if f"as_{role}." in name), None)
        # The class of trained operators does not say what the one in a file does: the step says it.
        role = said or ("any" if isinstance(found, type) and hasattr(found, "for_rows") else _role(found))
        if found is None or role is None:
            return None
        cls = found if isinstance(found, type) else type(found)
        bases = {base.__name__ for base in cls.__mro__}
        capabilities = ["column_aligned"] if bases & {"OneToOneFeatureMixin", "SpectraTransformerMixin"} else []
        # A composition lists the parameters of its steps once assembled.
        if "_BaseComposition" in bases and made is not None:
            found = made
        elif "_BaseComposition" in bases or _takes_any(cls):
            capabilities.append("open_params")
        capabilities += ["open_params", "reads_sources"] if getattr(cls, "reads_sources", False) else []
        capabilities += [name for name in ("inverse_transform", "predict_proba") if hasattr(found, name)]
        # An explanation reads the coefficients of these steps, and checks them on its rows.
        capabilities += ["affine_transform"] if bases & _AFFINE_TRANSFORMS else []
        capabilities += ["trained", "stateless", "reads_views"] if hasattr(cls, "for_rows") else []
        capabilities += ["stateless"] if role == "transformer" and _is_stateless(found) else []
        # The class of a `Pipeline` or of a search does not say what the operators inside it read.
        labels = any(_names(found, call, name) for call in _ROW_CALLS[1:] for name in ("groups", "metadata", "sample_ids"))
        capabilities += ["labelled_rows"] if role != "splitter" and (labels or _routes(cls)) else []
        # A target that it cuts has classes, with the same points in every fold.
        capabilities += ["discretizer"] if "KBinsDiscretizer" in bases else []
        # Their `warm_start` goes on from the weights of the last fit.
        capabilities += ["warm_start"] if bases & {"BaseSGD", "BaseMultilayerPerceptron"} else []
        capabilities += ["affine"] if role == "regressor" and bases & {"LinearModel", "_PLS"} else []
        if role == "splitter":
            inputs = {"y": "optional", "groups": "required" if "GroupsConsumerMixin" in bases else "none"}
            # Those of scikit-learn only count the rows, so they can come after a transform.
            inputs |= {"x": "none"} if cls.__module__.startswith("sklearn.model_selection") else {}
        else:
            reads = inspect.signature(cls.fit).parameters
            # An operator inside this one can read the groups, and `call_rows` then finds or refuses the way.
            inputs = {"groups": "optional"} | {name: "optional" for name in ("y", "sample_weight") if name in reads}
            inputs |= {"sample_weight": "optional"} if "Pipeline" in bases else {}
            # A fit such as `fit(self, features, labels)` takes the target under another name.
            after = list(reads.values())[2:3]
            inputs |= {"y": "optional"} if after and after[0].kind is after[0].POSITIONAL_OR_KEYWORD and after[0].default is after[0].empty else {}
            inputs |= {"y": "required"} if role in ("regressor", "classifier", "model") else {}
            if role == "sample_filter" and (y := inspect.signature(cls.get_mask).parameters.get("y")):
                inputs["y"] = "required" if y.default is y.empty else "optional"
        # An object has the parameters of the objects inside it, as `ridge__alpha` in a Pipeline.
        inside = hasattr(found, "get_params") and not isinstance(found, type)
        params = _defaults(cls)
        if inside:
            params.update(found.get_params())
        params = [{"name": key, "type": "any", "default": item if _is_json(item) else None} for key, item in params.items()]
        # The recipe says if a transformer changes the rows or makes copies of them.
        roles = {"transformer": [role, "augmenter"], "model": ["regressor", "classifier"], "any": ["transformer", "regressor", "classifier"]}.get(role, [role])
        return {"roles": roles, "capabilities": capabilities, "inputs": inputs, "params": params, "library": _library_of(cls), "code": _code_of(found)}

    def _make(self, name: str, params: Mapping[str, Any]) -> Any:
        """A new unfitted operator. A number keeps its type: ``max_samples=1.0`` is all rows, and 1 is one row."""
        if self._is_gone(name):
            raise RuntimeError(f"`{name}` was made in another session and its recipe has no text for it: pass the recipe again to `nirs4all.run`")
        found = self._find(name)
        own = _defaults(found) if isinstance(found, type) else _params(found) if hasattr(found, "get_params") else {}
        # JSON has no tuple: a list for `feature_range=(0, 1)` is one.
        values = {key: tuple(item) if isinstance(item, list) and isinstance(own.get(key), tuple) else item for key, item in ((key, self._read(item)) for key, item in params.items())}
        if isinstance(found, type):
            # The parts of an object, as `est` and `est__alpha` in a Pipeline, are no arguments of its class.
            sets = hasattr(found, "set_params") and not _takes_any(found)
            named = {key: item for key, item in values.items() if key in own or not sets and "__" not in key}
            made, values = found(**named), {key: item for key, item in values.items() if key not in named}
        else:
            from sklearn.base import clone

            made = _restore(clone(found, safe=False), found)
        # `est` comes before `est__alpha`, a parameter of the new part.
        for key, item in sorted(values.items(), key=lambda pair: pair[0].count("__")):
            # `cfg__depth` is a parameter of the object `cfg`, or an entry of this dictionary.
            outer, _, inner = key.partition("__")
            deep = made.get_params() if inner else {}
            held = deep.get(outer)
            if inner and key not in deep and not hasattr(held, "set_params"):
                *path, last = inner.split("__")
                if held is not None and not isinstance(held, dict):  # An object of the user without parameters: `made` has its own copy.
                    place = held
                    for part in path:
                        place = getattr(place, part, None)
                    if not hasattr(place, last):
                        raise ValueError(f"`{key}` is a setting inside `{outer}`, and `{outer}` is {held!r}: remove one of the two")
                    setattr(place, last, item)
                    continue
                held = place = copy.deepcopy(held or {})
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
            if unread := [key for key in item if key not in ("class", "params")]:
                raise ValueError(f"`{unread[0]}` has no effect beside `class: {item['class']}`: write the parameters of this object under `params`")
            return self._make(item["class"].removeprefix("python:"), item.get("params") or {})
        if item.keys() == {"tuple"}:
            return tuple(self._read(item["tuple"]))
        if item.keys() == {"enum"} and isinstance(item["enum"], str):
            return enum_member(item["enum"])
        if item.keys() == {"float"} and isinstance(item["float"], str):
            return float(item["float"])
        if item.keys() == {"dict"} and isinstance(item["dict"], list):
            return {self._read(key): self._read(value) for key, value in item["dict"]}
        return {key: self._read(value) for key, value in item.items()}


def _fewer_components(fitted: Any) -> dict[str, Any] | None:
    """A fitted PLS whose last components have scores of zero but for rounding: the rows have fewer components."""
    import numpy as np

    model = getattr(fitted, "_final_estimator", fitted)
    scores = getattr(model, "x_scores_", None)
    if np.ndim(scores) != 2:
        return None
    size = np.linalg.norm(scores, axis=0)
    found = int((size > 1e-12 * size.max()).sum())
    return {"model": type(model).__name__, "asked": size.size, "found": found} if found < size.size else None


def _sources(x: Any, sources: list[dict[str, Any]], apart: bool) -> tuple[Any, dict[str, Any]]:
    """The rows as their operator reads them, and the samples that each source has when some lack one."""

    blocks, masks, start = {}, {}, 0
    for source in sources:
        block = x[:, start : start + source["columns"]]
        start += source["columns"]
        if source["presence"]:
            block, masks[source["name"]] = block[:, :-1], block[:, -1] != 0
        if source["words"] is not None:
            block = block.astype(object)
            for column, cells in enumerate(source["words"]):
                for row, cell in enumerate(cells):
                    if cell is not None:
                        block[row, column] = json.loads(cell)
        blocks[source["name"]] = block if source["shape"] is None else block.reshape(len(x), *source["shape"])
    if apart and blocks:
        return blocks, {"source_masks": masks} if masks else {}
    return next(iter(blocks.values()), x), {}


def _digest(value: Any) -> str:
    """Two objects that differ never have one name, in this session or in another."""
    try:
        return hashlib.sha256(pickle.dumps(value)).hexdigest()[:12]
    except (pickle.PicklingError, AttributeError, TypeError):
        return uuid4().hex[:12]


@cache
def _packages() -> Mapping[str, list[str]]:
    return metadata.packages_distributions()


def _definition(value: Any) -> Any:
    """What the code of a module has: a function, a class, or the class of an object."""
    return value if inspect.isfunction(value) or isinstance(value, type) else type(value)


def _library_of(cls: Any) -> str | None:
    """Name and version of the distribution of a class. The code of the user has none."""
    names = _packages().get(str(cls.__module__).partition(".")[0])  # None for a function that `exec` made.
    return f"{names[0]} {metadata.version(names[0])}" if names else None


def _code_of(operator: Any) -> str | None:
    """A digest of the classes and functions of an operator that are in no library, as those of a script."""
    inside = hasattr(operator, "get_params") and not isinstance(operator, type)
    own: set[Any] = set()
    for part in (operator, *(operator.get_params().values() if inside else ())):
        if inspect.isfunction(part):
            own.add(part)
        else:
            own.update((part if isinstance(part, type) else type(part)).__mro__)
    own = {item for item in own if str(item.__module__).partition(".")[0] not in sys.stdlib_module_names and _library_of(item) is None}
    try:
        sources = sorted(inspect.getsource(item) for item in own)
    except (OSError, TypeError):
        return None  # Python keeps no source, as for a class made by `exec`.
    return hashlib.sha256("\n".join(sources).encode()).hexdigest()[:12] if sources else None


def _bare(name: str) -> str:
    """The name without the role that the recipe gives to the operator."""
    return name.partition(".")[2] if name.startswith("as_") else name


def _role(operator: Any) -> str | None:
    """The role of an operator. A model that does not say whether it learns numbers or classes is a `model`."""
    if is_splitter(operator):
        return "splitter"
    if hasattr(operator, "get_mask"):
        return "sample_filter"
    if not hasattr(operator, "fit") or not (hasattr(operator, "predict") or hasattr(operator, "transform")):
        return None
    from sklearn.base import is_classifier, is_regressor

    cls = operator if isinstance(operator, type) else type(operator)
    # A stack has a `transform`, and its `predict` exists after its fit only: its base class says what it learns.
    bases = {base.__name__ for base in cls.__mro__}
    if not hasattr(operator, "predict") and not (hasattr(cls, "predict") and bases & {"ClassifierMixin", "RegressorMixin"}):
        return "transformer"
    # An object without a base class of scikit-learn has no tags, and scikit-learn stops on it.
    says = cls is not operator and (hasattr(operator, "__sklearn_tags__") or hasattr(operator, "_estimator_type"))
    for role, declares in (("classifier", is_classifier), ("regressor", is_regressor)):
        known = f"{role.capitalize()}Mixin" in bases or getattr(cls, "_estimator_type", None) == role
        if known or (says and declares(operator)):
            return role
    return "model"


def _reads_groups(splitter: Any) -> bool:
    return any(base.__name__ == "GroupsConsumerMixin" for base in type(splitter).__mro__)


def _names(operator: Any, action: str, name: str) -> bool:
    """Whether this method has an argument of this name. A `fit_transform` with `**params` takes those of `fit`."""
    call = getattr(operator, action, None)
    # Every `fit` of `n4m.roles` has an argument `groups`, and its manifest says which methods use it.
    if call is None or name == "groups" and hasattr(operator, "input_requirements") and operator.input_requirements()["groups"] == "none":
        return False
    params = inspect.signature(call).parameters
    passes = action == "fit_transform" and any(item.kind is item.VAR_KEYWORD for item in params.values())
    return name in params or passes and _names(operator, "fit", name)


def _reads(operator: Any, name: str) -> bool:
    return any(_names(operator, action, name) for action in _ROW_CALLS)


def _parts(operator: Any) -> Iterator[Any]:
    """The operators that are parameters of this one, alone or in lists and dictionaries."""
    held = [operator.get_params(deep=False)] if hasattr(operator, "get_params") else []
    while held:
        item = held.pop()
        if isinstance(item, (dict, list, tuple)):
            held.extend(item.values() if isinstance(item, dict) else item)
        elif hasattr(item, "fit") and not isinstance(item, type):
            yield item


def _readers(operator: Any, name: str, around: tuple[Any, ...] = ()) -> Iterator[tuple[Any, tuple[Any, ...]]]:
    """The operators inside this one that name an argument, with those around each. One that names it answers for its own parts."""
    around = (*around, operator)
    for part in _parts(operator):
        if _reads(part, name):
            yield part, around
        else:
            yield from _readers(part, name, around)


def _grouped(operator: Any) -> Any:
    """The operator that keeps the groups together in its own folds, as ``GridSearchCV(cv=GroupKFold(3))``, or None."""
    if _reads_groups(getattr(operator, "cv", None)):
        return operator
    return next((found for part in _parts(operator) if (found := _grouped(part)) is not None), None)


def _weighted(operator: Any, weights: Any, path: str = "") -> dict[str, Any]:
    """The operators that learn from the weights, under the argument that a `Pipeline` has for each."""
    import numpy as np

    if _is_pipeline(operator):
        steps = [_weighted(step, weights, f"{path}{name}__") for name, step in operator.steps if hasattr(step, "fit")]
        return {key: part for found in steps for key, part in found.items()}
    if _names(operator, "fit", "sample_weight"):
        return {f"{path}sample_weight": operator}
    if np.ptp(weights) and not _is_stateless(operator):
        raise ValueError(f"`{type(operator).__name__}` takes no sample weights, and the rows of this fit do not all have the same weight. "
                         "Choose an operator with weights, or give one row for each unit")
    return {}


def _routes(cls: type) -> bool:
    """Whether scikit-learn brings arguments from this class to the operators inside it."""
    from sklearn.base import BaseEstimator

    return getattr(cls, "get_metadata_routing", BaseEstimator.get_metadata_routing) is not BaseEstimator.get_metadata_routing


def _arriving(operator: Any, action: str, names: Any) -> set[str]:
    """The arguments of this call that scikit-learn brings to an operator inside this one."""
    from sklearn.utils.metadata_routing import get_routing_for_object

    try:
        return set(get_routing_for_object(operator).consumes(action, list(names)))
    except NotImplementedError:  # Such as AdaBoost
        return set()


def _lost_readers(operator: Any, action: str, readers: Mapping[str, tuple[str, Any, tuple[Any, ...]]]) -> dict[str, str]:
    """The operators inside this one that name an argument which this call, or a prediction after this fit, cannot bring to them, with the reason."""
    lost: dict[str, str] = {}
    fits = action in ("fit", "fit_transform")
    after = [call for call in ("predict", "predict_proba") if hasattr(type(operator), call)] or ["transform"]
    for call in [action, *after] if fits else [action]:
        arriving = _arriving(operator, call, readers)
        for alias, (name, part, around) in readers.items():
            asked = {"fit" if call == "fit_transform" else call} | (set() if hasattr(part, "predict") else {"transform"})
            asked = {method for method in asked if _names(part, method, name)}
            # The `fit_transform` of scikit-learn calls `transform` without the arguments of the rows.
            skipped = call == action and fits and "transform" in asked and hasattr(part, "fit_transform") and not _has_own_fit_transform(part)
            # The folds inside a stack look for an argument under its first name, and only its last model has the new one.
            scorer = next((outer for outer in around if (bases := {base.__name__ for base in type(outer).__mro__}) and (
                asked - {"fit"} and bases & _SCORE_INSIDE or "_BaseStacking" in bases and outer.final_estimator not in (*around, part))), None)
            if asked and (alias not in arriving or skipped or scorer):
                closed = next((outer for outer in around if not _routes(type(outer))), None)
                holder, read = type(scorer or closed or (around or (operator,))[-1]).__name__, min(asked - {"fit"} or asked)
                advice = f"or define `fit_transform` with the argument `{name}` in its class" if skipped else "and tune it with `finetune_params` in place of a search of scikit-learn"
                lost.setdefault(alias, f"`{type(part).__name__}` reads `{name}` in its `{read}`, and `{holder}` does not give it there. "
                                       f"Write `{type(part).__name__}` as a step of the recipe, {advice}")
    return lost


def _groups(operator: Any, rows: Mapping[str, Any]) -> Any:
    """The group of each training row, for a model that keeps them together."""
    import numpy as np

    groups = np.asarray(rows.get("groups") or [])
    if len(np.unique(groups)) == len(groups):
        raise ValueError(f"the folds inside {type(operator).__name__} keep the groups together, and no group of the training rows has two of them: give the groups to the dataset, or another `cv`")
    return groups


def _is_pipeline(operator: Any) -> bool:
    return "Pipeline" in {base.__name__ for base in type(operator).__mro__}


def _named_sources(operator: Any) -> list[str]:
    """The sources that this operator reads, when its attribute ``reads_sources`` names them."""
    names = getattr(operator, "reads_sources", ())
    return list(names) if isinstance(names, (tuple, list)) else []


def _inner_folds(operator: Any) -> list[str]:
    """The estimators of scikit-learn in this operator that share out the rows of a fit with a `cv` that reads no groups."""
    params, names = operator.get_params() if hasattr(operator, "get_params") else {}, set()
    for name, value in params.items():
        outer, _, last = name.rpartition("__")
        owner = params.get(outer) if outer else operator
        if last == "cv" and type(owner).__module__.startswith("sklearn.") and not isinstance(value, str) and not _reads_groups(value):
            names.add(type(owner).__name__)
    return sorted(names)


# The classes of scikit-learn whose parameter is the number of their columns. The first ones give it or refuse the fit.
_EXACT = dict.fromkeys(("PCA", "PLSRegression", "PLSCanonical", "PLSSVD", "CCA", "GaussianRandomProjection", "SparseRandomProjection"), "n_components")
# These give fewer when the rows, or the columns that they receive, are fewer.
_AT_MOST = {"KernelPCA": "n_components", "Nystroem": "n_components", "TruncatedSVD": "n_components", "SelectKBest": "k"}


def _columns(operator: Any) -> dict[str, Any] | None:
    """How many columns the step gives, or None before a fit. Your own class can say it in its attribute `columns`.

    A recipe is refused on the word ``exact``, so only an operator that is known to keep it has it.
    """
    declared = getattr(operator, "columns", None)
    if isinstance(declared, Mapping) and "form" in declared:
        return dict(declared)
    cls = type(operator)
    # A class of a user that extends one of these can give other columns.
    name = cls.__name__ if cls.__module__.startswith("sklearn.") else ""
    asked = getattr(operator, _EXACT.get(name) or _AT_MOST.get(name, ""), None)
    if isinstance(asked, Integral):
        return {"form": "exact" if name in _EXACT else "at_most", "columns": int(asked)}
    # The mixins of scikit-learn speak for the class that writes `transform`, not for one that extends it.
    owner = next((base for base in cls.__mro__ if "transform" in vars(base)), object)
    same = next((base for base in owner.__bases__ if base.__name__ == "OneToOneFeatureMixin"), None)
    # `TargetEncoder` has the mixin and names of its own: it gives a column for each class.
    if same and cls.get_feature_names_out is same.get_feature_names_out:
        return {"form": "exact"}
    return {"form": "at_most"} if owner.__name__ == "SelectorMixin" or (name == "PCA" and isinstance(asked, float)) else None


def _has_own_fit_transform(operator: Any) -> bool:
    """Whether the class writes its `fit_transform`, which can give the rows of the fit another form than `transform`."""
    from sklearn.base import TransformerMixin

    return getattr(type(operator), "fit_transform", TransformerMixin.fit_transform) is not TransformerMixin.fit_transform


def _is_stateless(found: Any) -> bool:
    """Whether the operator says that its fit learns nothing: the tag ``requires_fit`` of scikit-learn is false."""
    from sklearn.utils import get_tags

    try:
        return not get_tags(found() if isinstance(found, type) else found).requires_fit
    except Exception:  # noqa: BLE001 A class with a required parameter, or without tags, says nothing.
        return False


def _defaults(cls: type) -> dict[str, Any]:
    named = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    found = [item for item in inspect.signature(cls).parameters.values() if item.kind in named]
    # The models of XGBoost take `**kwargs`, and only `get_params` names their parameters.
    built = _takes_any(cls) and hasattr(cls, "get_params") and all(item.default is not item.empty for item in found)
    others = cls().get_params(deep=False) if built else {}
    return others | {item.name: None if item.default is item.empty else item.default for item in found}


def _takes_any(cls: type) -> bool:
    return any(item.kind is item.VAR_KEYWORD for item in inspect.signature(cls).parameters.values())


def _params(estimator: Any) -> dict[str, Any]:
    try:
        return dict(estimator.get_params(deep=False))
    except AttributeError as error:
        cls, name = type(estimator).__qualname__, error.name
        raise ValueError(f"{cls} does not keep its argument {name!r}, so a run cannot copy it. Write self.{name} = {name}") from error


def _keeps_its_fit(value: Any) -> bool:
    """Whether a copy of this object is trained too, as that of a `FrozenEstimator`: its parameters do not make it again."""
    from sklearn.base import BaseEstimator

    own = getattr(type(value), "__sklearn_clone__", None)
    return own is not None and own is not BaseEstimator.__sklearn_clone__ and getattr(value, "file", None) is None


def _lost(made: Any, held: Any) -> dict[str, Any]:
    """The settings of `held` that `made` does not have. A name that ends in ``_`` comes from a fit."""
    settings = {key: item for key, item in getattr(held, "__dict__", {}).items() if not key.startswith("_") and not key.endswith("_")}
    own = getattr(made, "__dict__", {})
    return {key: item for key, item in settings.items() if key not in own or not _same(own[key], item)}


def _same(made: Any, held: Any) -> bool:
    if isinstance(made, dict) and isinstance(held, dict):
        return made.keys() == held.keys() and all(_same(item, held[key]) for key, item in made.items())
    if isinstance(made, (list, tuple)) and isinstance(held, (list, tuple)):
        return len(made) == len(held) and all(map(_same, made, held))
    if hasattr(made, "get_params"):
        return type(made) is type(held) and not _lost(made, held)
    try:
        return bool(made is held or made == held or (made != made and held != held))
    except ValueError:  # Arrays
        return pickle.dumps(made) == pickle.dumps(held)


def _restore(made: Any, held: Any) -> Any:
    """Give the settings of `held` to its clone, which only has those that `get_params` names."""
    if isinstance(made, (list, tuple)) and type(made) is type(held):
        for item, setting in zip(made, held, strict=False):
            _restore(item, setting)
    elif isinstance(made, dict) and isinstance(held, dict):
        for key in made.keys() & held.keys():
            _restore(made[key], held[key])
    elif hasattr(made, "get_params"):
        for key, setting in _lost(made, held).items():
            _restore(vars(made).get(key), setting)
            if key in _lost(made, held):
                setattr(made, key, copy.deepcopy(setting))
    return made


def _is_json(value: Any) -> bool:
    if isinstance(value, Enum):  # A whole number for `json`, and the operator can compare it by identity
        return False
    try:
        return bool(json.loads(json.dumps(value, allow_nan=False)) == value)
    except (TypeError, ValueError):
        return False


def _seeded(operator: Any, seed: int, seeded: list[str]) -> Any:
    """Give the seed of the step to each seed parameter that the user left empty, nested ones too."""
    fits = hasattr(operator, "get_params")
    params = operator.get_params() if fits else vars(operator)
    empty = {key: seed for key, item in params.items() if item is None and key.rpartition("__")[2] in ("random_state", "seed")}
    trained = [f"{key}__" for key, item in params.items() if _keeps_its_fit(item)]
    empty = {key: seed for key in empty if not key.startswith(tuple(trained))}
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
