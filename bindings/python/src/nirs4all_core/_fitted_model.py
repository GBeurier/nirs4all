"""Models outside the run that made them: read from their file, trained again on new data."""

from __future__ import annotations

import json
import warnings
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any
from uuid import uuid4

from . import _states
from ._native_pipeline import NativePipeline, _cells, _hosts, _library, _record, _unpickled, _warned
from ._step_rows import StepRows, step_rows


class FittedModel:
    """A model of one fit, without folds and scores, such as the one of `transfer`. Its archive is all that it has."""

    def __init__(self, archive: bytes, methods_library_path: str | Path | None = None, host: Any = None) -> None:
        self._archive, self._methods_library_path, self._hosts = archive, methods_library_path, _hosts(host)

    def __enter__(self) -> FittedModel:
        return self

    def __exit__(self, *_: object) -> None:
        """Nothing to free: a training gives this model or a `RunResult`, and both take `with`."""

    def export(self, path: str | Path) -> Path:
        """Write the ``.n4a`` file of the model."""
        Path(path).write_bytes(self._archive)
        return Path(path)

    def predict(self, x: Any = None, *, dataset: Any = None, sample_ids: Any = None, metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """The answer of `NativePipeline.predict`, for a matrix or for the rows of `dataset`."""
        from ._native import predict_model_json

        return self._ask(predict_model_json, self._rows(x, dataset, sample_ids, metadata))

    def transform(
        self, x: Any = None, *, step: str | None = None, dataset: Any = None, sample_ids: Any = None, metadata: Mapping[str, Any] | None = None
    ) -> list[StepRows]:
        """See `NativePipeline.transform`."""
        from ._native import transform_model_json

        return step_rows(self._ask(transform_model_json, self._rows(x, dataset, sample_ids, metadata) | {"step": step}))

    @property
    def steps(self) -> list[dict[str, Any]]:
        """See `NativePipeline.steps`."""
        from ._native import model_steps_json

        return list(json.loads(model_steps_json(self._archive)))

    def fitted_step(self, node: str) -> Any:
        """See `NativePipeline.fitted_step`."""
        from ._native import host_step_state

        return _unpickled(host_step_state(self._archive, node))

    @staticmethod
    def _rows(x: Any, dataset: Any, sample_ids: Any, metadata: Mapping[str, Any] | None) -> dict[str, Any]:
        if (x is None) == (dataset is None):
            raise ValueError("Provide either x or dataset")
        if dataset is not None:
            return {"dataset": _record(dataset)}
        ids = [f"predict:{row}" for row in range(len(x))] if sample_ids is None else [str(name) for name in sample_ids]
        rows = {"x": _cells(x), "sample_ids": ids}
        if metadata is not None:
            rows["metadata"] = {name: list(cells) for name, cells in metadata.items()}
        return rows

    def _ask(self, ask: Callable[..., str], rows: dict[str, Any]) -> dict[str, Any]:
        library = _library(self._methods_library_path)
        return _warned(json.loads(ask(self._archive, json.dumps(rows), library, f"run:predict:{uuid4().hex}", self._hosts)))

    def retrain(self, data: Any) -> FittedModel:
        """Fit every step again, once, on all the rows of `data`."""
        return _trained(self, data, "full", None, self._methods_library_path, self._hosts)


def load_model(path: str | Path, *, methods_library_path: str | Path | None = None, host: Any = None) -> NativePipeline | FittedModel | None:
    """Read the ``.n4a`` file of a run or of one fit. None: another part of the ecosystem wrote it."""
    from ._native import model_file

    kind = model_file(str(path))
    if kind == "run":
        return NativePipeline.load(path, methods_library_path=methods_library_path, host=host)
    return FittedModel(Path(path).read_bytes(), methods_library_path, host) if kind == "fit" else None


def transfer(
    model: NativePipeline | FittedModel, data: Any, new_model: Any = None, *, methods_library_path: str | Path | None = None, host: Any = None
) -> FittedModel:
    """Keep the fitted steps of `model`, and fit its last model, or `new_model`, once on all the rows of `data`.

    `new_model` is an operator, or a step such as ``{"model": ...}``.
    """
    return _trained(model, data, "transfer", new_model, methods_library_path or model._methods_library_path, _hosts(host) or model._hosts)


def _trained(model: NativePipeline | FittedModel, data: Any, mode: str, new_model: Any, library: str | Path | None, hosts: list[Any]) -> FittedModel:
    from ._native import retrain_model_archive

    states: list[bytes] = []
    source = model._archive if isinstance(model, FittedModel) else _states.dumps(model._record, states)
    if new_model is not None:
        new_model = json.dumps(hosts[0].recipe(new_model) if hosts else new_model)
    archive, said = retrain_model_archive(source, json.dumps(_record(data)), mode, new_model, _library(library), f"run:retrain:{uuid4().hex}", hosts, states)
    for text in said:
        warnings.warn(text, stacklevel=3)
    return FittedModel(archive, library, hosts)
