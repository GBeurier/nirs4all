"""The Python libraries that run operators for Core.

Core keeps the folds, the seeds, the selection and the scores. It calls a host for each fit, transform and
prediction of an operator that Methods does not have. `PythonHost` is the one host of Python that Core sees. It
gives each call to the member that runs the class of the operator: PyTorch, TensorFlow, JAX, AutoGluon, then
scikit-learn.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from typing import Any, Protocol

from nirs4all_core._host_worker import HostWorker
from nirs4all_core._recipe import write_recipe
from nirs4all_core._sklearn_host import SklearnHost

from .autogluon import AutoGluonHost, write_autogluon
from .jax import JaxHost
from .networks import imported
from .pytorch import TorchHost
from .tensorflow import TensorFlowHost


class HostMember(Protocol):
    """The part of a host that runs the operators of one library."""

    def owns(self, operator: Any) -> bool:
        """Whether this member runs the class, the object or the function `operator`."""

    def reference(self, operator: Any, role: str | None = None) -> str | dict[str, Any]:
        """The name of an operator in the recipe: ``python:<name>``, or ``{"class": ..., "params": ...}``.

        Two members never give the same name. An operator without a public name gets one that this member keeps.
        """

    def __call__(self, fields: str, x: Any, y: Any, state: bytes | None) -> tuple[str, bytes | None]:
        """Answer one call of Core, as the scikit-learn host does.

        `fields` is a JSON object with the `action`, the `operator` name, the `params`, the `task` and its seed.
        `x` and `y` are the blocks of numbers of the rows. `state` holds the bytes of a saved model.
        """


class PythonHost:
    """The operators of Python in one run. The first member that owns an operator runs it."""

    language = "python"

    def __init__(self, members: Sequence[HostMember] | None = None) -> None:
        # scikit-learn comes last: many libraries offer estimators with its interface.
        self.members: tuple[HostMember, ...] = tuple(members) if members is not None else (TorchHost(), TensorFlowHost(), JaxHost(), AutoGluonHost(), SklearnHost())
        self._names: dict[str, HostMember] = {}

    def recipe(self, value: Any) -> Any:
        """Write a recipe with its classes and objects by name."""
        written = write_recipe(write_autogluon(value), self.reference)
        for name in _class_names(written):  # A name in the text is checked as the class itself.
            if (operator := imported(name.removeprefix("python:"))) is not None and self._owner(operator) is None:
                self.reference(operator)
        return written

    def reference(self, operator: Any, role: str | None = None) -> str | dict[str, Any]:
        """The name of an operator, from the member that runs it. Only scikit-learn has models that also transform."""
        from nirs4all_core._native import UnsupportedRecipe

        member = self.members[-1] if role == "chart_renderer" else self._owner(operator)
        if member is None:
            cls = operator if hasattr(operator, "__qualname__") else type(operator)
            raise UnsupportedRecipe(f"No library of this version runs `{cls.__module__}.{cls.__qualname__}` for Core.")
        written = member.reference(operator, role)
        name = (written["class"] if isinstance(written, dict) else written).removeprefix("python:")
        if self._names.setdefault(name, member) is not member:
            raise ValueError(f"Two hosts give the name `{name}` to an operator.")
        return written

    def worker(self) -> HostWorker:
        """This host in its own process, for one worker of ``n_jobs``."""
        return HostWorker(self)

    def __call__(self, fields: str, x: Any, y: Any, state: bytes | None) -> tuple[str, bytes | None]:
        """Give one call of Core to the member that runs its operator."""
        return self._named(json.loads(fields)["operator"])(fields, x, y, state)

    def _owner(self, operator: Any) -> HostMember | None:
        return next((member for member in self.members if member.owns(operator)), None)

    def _named(self, name: str) -> HostMember:
        """The member of a name that the recipe gives as text, or that a saved model holds."""
        if name not in self._names:
            # The last member says that nobody knows the operator.
            self._names[name] = self._owner(imported(name.removeprefix("python:"))) or self.members[-1]
        return self._names[name]


def _class_names(recipe: Any) -> Iterator[str]:
    """The classes of the steps that the text of a recipe names."""
    if isinstance(recipe, dict):
        if isinstance(recipe.get("class"), str):
            yield recipe["class"]
            if recipe["class"].startswith("python:"):  # Its host wrote it. An object in its parameters is no step.
                return
        for key, item in recipe.items():
            if key != "renderer":  # Core asks for it only when drawing.
                yield from _class_names(item)
    elif isinstance(recipe, list):
        for item in recipe:
            if isinstance(item, str):
                yield item
            else:
                yield from _class_names(item)
