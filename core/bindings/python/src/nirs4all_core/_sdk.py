"""What the objects of the results need around them: the hosts of the operators, the library of Methods, and how data is read."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import numpy as np

from ._native_pipeline import _hosts, _library, _methods_library, _record, _rows, in_frames, lent

if TYPE_CHECKING:
    from ._models import Model


@cache
def _find_library_with(path: str | Path | None) -> None:
    """Core asks for the library of Methods when a question needs it."""
    from ._native import find_library_with

    find_library_with(lambda: _methods_library(path))


class Sdk:
    """The hosts and the library of some results. The package `nirs4all` has its own, which reads more kinds of data."""

    def __init__(self, hosts: Any = None, library: str | Path | None = None) -> None:
        self.hosts = _hosts(hosts)
        self._path = library

    @property
    def library(self) -> str:
        """The path of the library of Methods."""
        return _library(self._path)

    def question(self, ask: Callable[..., bytes], question: Mapping[str, Any]) -> bytes:
        """The frame that answers a question."""
        _find_library_with(self._path)
        return ask(in_frames(question)[0], self.hosts)

    def call(self, ask: Callable[..., Any], request: Mapping[str, Any], *more: Any) -> Any:
        """Give a request with its datasets to a function of the native library that runs a model."""
        text, datasets = in_frames(request)
        return ask(text, self.library, f"run:{ask.__name__}:{uuid4().hex}", *more, hosts=self.hosts, datasets=lent(datasets))

    def reference(self, value: Any, role: str) -> Any:
        """The name of a function or of an object of the user. The first host keeps it."""
        if not self.hosts:
            from ._sklearn_host import SklearnHost

            self.hosts.append(SklearnHost())
        return self.hosts[0].reference(value, role)

    def recipe(self, value: Any) -> Any:
        """A recipe in the words of its host."""
        return self.hosts[0].recipe(value) if self.hosts else value

    def rows(self, data: Any, sample_ids: Any = None) -> dict[str, Any]:
        """New rows, as the fields of a request."""
        if isinstance(data, np.ndarray):
            return _rows(np.atleast_2d(data), None, sample_ids, None)
        if hasattr(data, "columns"):
            return _rows(data, None, sample_ids, None)
        return _rows(None, data, sample_ids, None)

    def training(self, data: Any) -> dict[str, Any]:
        """A dataset to train with, as the fields of a request."""
        return {"dataset": _record(data)}

    def drawn(self, description: dict[str, Any], file: str | Path | None) -> Any:
        """A chart of results, which is also written in `file`."""
        from ._charts import described, draw_chart

        made = described(description, self.hosts)
        if file is not None:
            Path(file).write_bytes(draw_chart(made, Path(file).suffix[1:]))
        return made

    def explain(self, model: Model, data: Any, **options: Any) -> Any:
        """The record of an explanation of `model`."""
        return model._explanation(self.rows(data), options)

    def calibrate(self, model: Model, data: Any, **options: Any) -> dict[str, Any]:
        """The calibration of `model` on labelled rows."""
        from ._conformal import calibrate_pipeline

        return calibrate_pipeline(model, data, **options)

    def robustness(self, model: Model, data: Any, scenarios: Sequence[Mapping[str, Any]], **options: Any) -> dict[str, Any]:
        """The report of `model` on changed spectra."""
        from ._robustness import pipeline_robustness

        return pipeline_robustness(model, data, scenarios, **options)
