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
    """A model of one fit, without folds and scores, such as a transfer. Its archive is all that it has."""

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

    def predict(
        self, x: Any = None, *, dataset: Any = None, partition: str | None = None, sample_ids: Any = None, metadata: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """The answer of `NativePipeline.predict`, for a matrix, for the rows of `dataset` or for one `partition` of them."""
        from ._native import predict_model_json

        rows = self._rows(x, dataset, sample_ids, metadata)
        return self._ask(predict_model_json, rows if partition is None else rows | {"partition": partition})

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
        rows = {"x": _cells(x)}
        if sample_ids is not None:
            rows["sample_ids"] = [str(name) for name in sample_ids]
        if metadata is not None:
            rows["metadata"] = {name: list(cells) for name, cells in metadata.items()}
        return rows

    def _ask(self, ask: Callable[..., str], rows: dict[str, Any]) -> dict[str, Any]:
        library = _library(self._methods_library_path)
        return _warned(json.loads(ask(self._archive, json.dumps(rows), library, f"run:predict:{uuid4().hex}", self._hosts)))

    def retrain(self, data: Any, *, random_state: int | None = None) -> FittedModel:
        """Fit every step again, once, on all the rows of `data`."""
        return retrain_model(self, data, random_state=random_state)


def load_model(path: str | Path, *, methods_library_path: str | Path | None = None, host: Any = None) -> NativePipeline | FittedModel | None:
    """Read the ``.n4a`` file of a run or of one fit. None: another part of the ecosystem wrote it."""
    from ._native import model_file

    kind = model_file(str(path))
    if kind == "run":
        return NativePipeline.load(path, methods_library_path=methods_library_path, host=host)
    return FittedModel(Path(path).read_bytes(), methods_library_path, host) if kind == "fit" else None


def retrain_model(
    model: NativePipeline | FittedModel,
    data: Any,
    mode: str = "full",
    new_model: Any = None,
    *,
    random_state: int | None = None,
    methods_library_path: str | Path | None = None,
    host: Any = None,
) -> FittedModel:
    """Fit a model again, once, on all the rows of `data`.

    ``full`` fits every step. ``transfer`` keeps the fitted steps before the last model and fits this model, or
    `new_model`, an operator or a step such as ``{"model": ...}``. `random_state` is the seed of a ``full``
    training, in place of the one of the recipe.
    """
    from ._native import retrain_model_archive

    library, hosts = methods_library_path or model._methods_library_path, _hosts(host) or model._hosts
    states: list[bytes] = []
    source = model._archive if isinstance(model, FittedModel) else _states.dumps(model._record, states)
    if new_model is not None:
        new_model = json.dumps(hosts[0].recipe(new_model) if hosts else new_model)
    archive, said = retrain_model_archive(source, json.dumps(_record(data)), mode, new_model, _library(library), f"run:retrain:{uuid4().hex}", hosts, states, random_state)
    for text in said:
        warnings.warn(text, stacklevel=3)
    return FittedModel(archive, library, hosts)
