"""The controllers that a program adds: how a run uses the operators of a library that nirs4all does not know."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, TypeVar

from sklearn.base import BaseEstimator
from sklearn.utils.metaestimators import available_if

C = TypeVar("C")
#: The controllers of this program, the last one first.
REGISTERED: list[Any] = []
#: What `FunctionOperator` takes.
FUNCTIONS = ("fit", "predict", "predict_proba", "transform")


def register_controller(controller: C) -> C:
    """Add a controller for the operators of another library. Also a decorator of its class.

    A controller has two functions. ``matches(operator)`` says whether it knows a class or an object of a recipe.
    ``make(operator)`` returns what runs instead: an estimator with the interface of scikit-learn, as its class or as
    an object. The last registered controller is asked first, and before those of nirs4all.

    A controller with ``owns``, ``reference`` and ``__call__`` is a full member of the host, as
    ``nirs4all.hosts.HostMember`` describes it.

    Example:
        >>> @nirs4all.register_controller
        ... class PolynomialController:
        ...     @staticmethod
        ...     def matches(operator):
        ...         return isinstance(operator, mylibrary.Polynomial)
        ...     @staticmethod
        ...     def make(operator):
        ...         return PolynomialRegressor(operator.degree)   # It has `fit` and `predict`.
        >>> nirs4all.run([KFold(3), mylibrary.Polynomial(2)], data)
    """
    made = controller() if isinstance(controller, type) else controller
    if not is_member(made) and not (callable(getattr(made, "matches", None)) and callable(getattr(made, "make", None))):
        raise TypeError(f"`{type(made).__name__}` is no controller: write its functions `matches(operator)` and `make(operator)`.")
    same = (type(made).__module__, type(made).__qualname__)
    REGISTERED[:] = [made, *(own for own in REGISTERED if (type(own).__module__, type(own).__qualname__) != same)]
    return controller


def is_member(controller: Any) -> bool:
    """Whether a controller answers the calls of Core itself."""
    return all(callable(getattr(controller, name, None)) for name in ("owns", "reference", "__call__"))


def adapted(operator: Any) -> Any:
    """What runs instead of an operator: the estimator of the first controller that knows it, or the operator."""
    for controller in REGISTERED:
        if not is_member(controller) and controller.matches(operator):
            return controller.make(operator)
    return operator


class FunctionOperator(BaseEstimator):
    """A model or a transformation from its functions. See :func:`nirs4all.controller`."""

    def __init__(self, functions: Mapping[str, Callable[..., Any]], task: str = "regression", params: Mapping[str, Any] | None = None) -> None:
        self.functions, self.task, self.params = functions, task, params

    def __getstate__(self) -> dict[str, Any]:
        """The functions as bytes: pickle alone refuses a function that no import finds."""
        import cloudpickle

        return {**super().__getstate__(), "functions": cloudpickle.dumps(self.functions)}

    def __setstate__(self, state: dict[str, Any]) -> None:
        import cloudpickle

        super().__setstate__({**state, "functions": cloudpickle.loads(state["functions"])})

    @property
    def _estimator_type(self) -> str | None:
        models = {"regression": "regressor", "classification": "classifier"}
        return models[self.task] if "predict" in self.functions or "predict_proba" in self.functions else None

    def fit(self, X: Any, y: Any = None) -> FunctionOperator:
        import numpy as np

        if self.task == "classification" and self._estimator_type is not None:
            self.classes_ = np.unique(y)
        params = dict(self.params or {})
        self.state_ = self.functions["fit"](X, y, params) if "fit" in self.functions else params
        return self

    @available_if(lambda self: self._estimator_type is not None)
    def predict(self, X: Any) -> Any:
        if "predict" in self.functions:
            return self.functions["predict"](self.state_, X)
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    @available_if(lambda self: "predict_proba" in self.functions)
    def predict_proba(self, X: Any) -> Any:
        return self.functions["predict_proba"](self.state_, X)

    @available_if(lambda self: "transform" in self.functions)
    def transform(self, X: Any) -> Any:
        return self.functions["transform"](self.state_, X)


def controller(functions: Mapping[str, Any]) -> FunctionOperator:
    """Make an operator of a recipe from its functions.

    Args:
        functions: ``fit(x, y, params)`` returns the state that the model file keeps. ``predict(state, x)``,
            ``predict_proba(state, x)`` and ``transform(state, x)`` read it. Without ``fit``, the state is ``params``.
            ``task`` is ``"regression"`` or ``"classification"``, and ``params`` holds the parameters.

    Example:
        >>> ridge = nirs4all.controller({
        ...     "fit": lambda x, y, params: np.linalg.solve(x.T @ x + params["alpha"] * np.eye(x.shape[1]), x.T @ y),
        ...     "predict": lambda state, x: x @ state,
        ...     "params": {"alpha": 1.0},
        ... })
        >>> nirs4all.run([KFold(3), ridge], data)
    """
    given = dict(functions)
    task, params = given.pop("task", "regression"), given.pop("params", None)
    if unknown := sorted(given.keys() - set(FUNCTIONS)):
        raise ValueError(f"A controller has no {unknown}. It takes {', '.join(FUNCTIONS)}, task and params.")
    if task not in ("regression", "classification"):
        raise ValueError(f"`task` is 'regression' or 'classification', and not {task!r}.")
    if not {"predict", "predict_proba", "transform"} & given.keys():
        raise ValueError("A controller needs `predict`, `predict_proba` or `transform`.")
    return FunctionOperator(given, task, params)
