"""Models outside the run that made them: read from their file, trained again on new data."""

from __future__ import annotations

import json
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from uuid import uuid4

from ._dataset import dataset
from ._native_pipeline import NativePipeline, _hosts, _library, _record, _warned


class FittedModel:
    """A model of one fit, without folds and scores, such as the one of `transfer`. Its archive is all that it has."""

    def __init__(self, archive: bytes, methods_library_path: str | Path | None = None, host: Any = None) -> None:
        self._archive, self._methods_library_path, self._hosts = archive, methods_library_path, _hosts(host)

    def __enter__(self) -> FittedModel:
        return self

    def __exit__(self, *_: object) -> None:
        """Nothing to free: a training gives this model or a `RunResult`, and both take `with`."""

    def export(self, path: str | Path) -> Path:
        """Write the ``.n4a`` file of the model. As every export, it replaces no file."""
        with Path(path).open("xb") as file:
            file.write(self._archive)
        return Path(path)

    def predict(self, x: Any = None, *, data: Any = None, sample_ids: Any = None, metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """The answer of `NativePipeline.predict`, for a matrix or for the rows ``predict`` of the dataset `data`."""
        from ._native import predict_model_json

        if (x is None) == (data is None):
            raise ValueError("Provide either x or data")
        if data is None:
            ids = [f"predict:{row}" for row in range(len(x))] if sample_ids is None else [str(name) for name in sample_ids]
            data = dataset({"spectra": x}, sample_ids=ids, partitions=["predict"] * len(ids), metadata=metadata, representations={"spectra": "tabular_numeric"})
        library = _library(self._methods_library_path)
        return _warned(json.loads(predict_model_json(self._archive, json.dumps(_record(data)), library, f"run:predict:{uuid4().hex}", self._hosts)))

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

    source = model._archive if isinstance(model, FittedModel) else json.dumps(model._record)
    if new_model is not None:
        new_model = json.dumps(hosts[0].recipe(new_model) if hosts else new_model)
    archive, said = retrain_model_archive(source, json.dumps(_record(data)), mode, new_model, _library(library), f"run:retrain:{uuid4().hex}", hosts)
    for text in said:
        warnings.warn(text, stacklevel=3)
    return FittedModel(archive, library, hosts)
