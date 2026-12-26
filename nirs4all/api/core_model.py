"""Predict with the models that Core fitted, explain them, and train them again.

A model of Core is the result of `nirs4all.run`, a row of this result, or its `.n4a` file.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

import numpy as np
from nirs4all_core import NativePipeline, RunResult, open_n4a_file, predict_n4a_native, retrain_n4a_native
from nirs4all_core import dataset as io_dataset
from nirs4all_io import MultimodalDataset

from nirs4all.data.dataset import SpectroDataset
from nirs4all.hosts import PythonHost

from .core_run import CONTENTS, RUNS, is_empty, materialized, methods_library, record_of
from .result import PredictResult

#: The member that only the archive of a recipe run has.
RECIPE = "recipe.json"


class TransferredModel:
    """A model that a transfer fitted once, without folds and scores. Its archive is all that it has."""

    def __init__(self, archive: bytes) -> None:
        self._archive = archive

    def __enter__(self) -> TransferredModel:
        return self

    def __exit__(self, *_: object) -> None:
        """Nothing to free: `retrain` gives this model or a `RunResult`, and both take `with`."""

    def export(self, path: str | Path) -> Path:
        """Write the `.n4a` file of the model. As every export of Core, it replaces no file."""
        with Path(path).open("xb") as file:
            file.write(self._archive)
        return Path(path)

    def predict(self, x: Any = None, *, sample_ids: Any = None, dataset: dict[str, Any] | None = None) -> dict[str, Any]:
        """The answer of Core for new rows, as `RunResult.predict` gives it."""
        record, source = dataset, ""
        if record is None:
            ids, source = [f"predict:{row}" for row in range(len(x))] if sample_ids is None else [str(name) for name in sample_ids], "spectra"
            record = dict(io_dataset({"spectra": x}, sample_ids=ids, partitions=["predict"] * len(ids), representations={"spectra": "tabular_numeric"}).to_dict())
        ids = record["dataset"]["sample_ids"]
        given = predict_n4a_native(
            self._archive, record=json.dumps(record).encode(), entrypoint="predict-external", require_training_schema=False, source_id=source,
            partition="predict", request_id="request:predict", run_id=f"run:predict:{uuid4().hex}", host=PythonHost(), **_runtime(),
        )
        (output,) = given["replay"]["outputs"]
        block = output["prediction"]
        order = {name: row for row, name in enumerate(block["sample_ids"])}
        values = [block["values"][order[name]] for name in ids]
        return {"outputs": [{"predictions": [{**block, "sample_ids": ids, "values": values}]}], "class_labels": given["class_labels"]}


def core_model(source: Any) -> NativePipeline | TransferredModel | None:
    """The model of Core that `source` names, or None when another part of the SDK made it."""
    if isinstance(source, TransferredModel):
        return source
    if isinstance(source, RunResult):
        return source.pipeline
    if isinstance(source, Mapping) and {"run_id", "variant_id", "refit_context"} <= source.keys():
        return _model_of_row(source)
    if isinstance(source, (str, Path)) and Path(source).suffix == ".n4a" and Path(source).is_file():
        return _model_of_file(Path(source))
    return None


def _model_of_row(row: Mapping[str, Any]) -> NativePipeline | None:
    if row["run_id"] not in RUNS:
        raise ValueError("The run of this row is closed. Pass the result, or the `.n4a` file that `result.export` writes.")
    run = RUNS[row["run_id"]]
    final = RunResult(run).final or {}
    if all(row[name] == final.get(name) for name in ("variant_id", "model_id")):
        return run
    return RunResult(run).model_of(row)


def _model_of_file(path: Path) -> NativePipeline | TransferredModel | None:
    try:
        with open_n4a_file(path) as file:
            manifest = json.loads(file.manifest_bytes())
    except ValueError:  # Not a container of this version: its reader says so.
        return None
    if not any(member["path"] == RECIPE for member in manifest["members"]):
        return None
    if not any(artifact["kind"] == "score" for artifact in manifest["artifacts"]):
        return TransferredModel(path.read_bytes())
    return NativePipeline.load(path, methods_library_path=methods_library(), host=PythonHost())


def _runtime() -> dict[str, Any]:
    library = methods_library()
    return {"methods_library_path": library, "methods_library_sha256": sha256(Path(library).read_bytes()).hexdigest()}


def predict(model: NativePipeline | TransferredModel, data: Any, options: Mapping[str, Any]) -> PredictResult:
    """Predict new rows. `options` are those of `nirs4all.predict`; an option that Core does not have is refused."""
    _refuse(options)
    data = _read(data)
    if isinstance(data, MultimodalDataset) or (isinstance(data, SpectroDataset) and data.features_sources() > 1):
        record = record_of(data, "")  # The sources go to the steps that read them, by their names.
        names = {"sample_ids": record["dataset"]["sample_ids"]}
        answer = model.predict(dataset=record)
    else:
        rows, names = _rows(data)
        answer = model.predict(rows, **names)
    (block,) = answer["outputs"][0]["predictions"]
    values = np.asarray(answer.get("labels") or block["values"])
    scores = (answer.get("classification_probabilities") or [None])[0]
    return PredictResult(
        y_pred=values[:, 0] if values.ndim == 2 and values.shape[1] == 1 else values,
        metadata={"engine": RunResult.execution_engine, "target_names": block.get("target_names")},
        sample_ids=list(names["sample_ids"]) if "sample_ids" in names else None,
        y_proba=np.asarray(scores["values"]) if scores else None,
        # Core gives the names of text classes. The others are numbers.
        class_names=(answer.get("class_labels") or [json.loads(str(label)) for label in scores["class_labels"]]) if scores else None,
    )


def _read(data: Any) -> Any:
    """The dataset that `data` names. Arrays, with or without the names of their rows, stay as they are."""
    from nirs4all.pipeline.dagml.dataset import _materialize_dataset

    arrays = isinstance(data, np.ndarray) or (isinstance(data, Mapping) and "X" in data) or (isinstance(data, tuple) and data and isinstance(data[0], np.ndarray))
    return data if arrays or isinstance(data, MultimodalDataset) else _materialize_dataset(str(data) if isinstance(data, Path) else data)


def _rows(data: Any) -> tuple[np.ndarray, dict[str, Any]]:
    """The features of new rows, with the names and the metadata that the user gave."""
    names = {}
    if isinstance(data, Mapping) and "X" in data and data.keys() <= {"X", "y", "sample_ids", "metadata"}:
        names = {key: data[key] for key in ("sample_ids", "metadata") if data.get(key) is not None}
        data = data["X"]
    if isinstance(data, tuple) and data and isinstance(data[0], np.ndarray):
        data = data[0]
    if not isinstance(data, np.ndarray):
        dataset = _read(data)
        if dataset.features_sources() != 1:
            raise ValueError("Core reads one source of new rows from Python.")
        data = dataset.x({}, layout="2d", concat_source=True)
    rows = np.asarray(data, dtype=float)
    if "metadata" in names:
        names["metadata"] = {name: [None if is_empty(value) else value for value in cells] for name, cells in dict(names["metadata"]).items()}
    return rows[None, :] if rows.ndim == 1 else rows, names


def name_of(model: NativePipeline) -> str:
    """The name of the final model: the one that the recipe gives, or the one of its operator."""
    nodes = model._record["training_outcome"]["effective_plan"]["graph_plan"]["graph"]["nodes"]
    models = [node for node in nodes if node["kind"] == "model"]
    return str(models[-1]["metadata"].get("dsl_name") or models[-1]["operator"].replace(":", ".").rsplit(".", 1)[-1]) if models else ""


def rows_to_explain(data: Any) -> tuple[np.ndarray, dict[str, Any]]:
    """The rows, and how `NativePipeline.explain` reads them. A dataset keeps its names, wavelengths and metadata."""
    from nirs4all.data import DatasetConfigs
    from nirs4all.pipeline.dagml.dataset import _materialize_dataset

    if isinstance(data, (str, Path, SpectroDataset, DatasetConfigs)) or isinstance(data, Mapping) and "X" not in data:
        dataset = _materialize_dataset(str(data) if isinstance(data, Path) else data)
        record = record_of(dataset, "")
        rows = np.asarray(record["dataset"]["sources"][0]["array"]["values"], dtype=float)
        headers = [str(header) for header in dataset.headers(0) or []]
        return rows, {"dataset": record, **({"feature_names": headers} if len(headers) == rows.shape[1] else {})}
    rows, names = _rows(data)
    return rows, {"x": rows, **names}


def retrain(model: NativePipeline | TransferredModel, data: Any, options: Mapping[str, Any], *, mode: str, new_model: Any = None) -> RunResult | TransferredModel:
    """Fit the recipe of a model on new data (`full`), or its last model only (`transfer`).

    A full training has folds and scores, and gives a `RunResult`. A transfer is one fit on all the rows, without
    scores, and gives the model.
    """
    _refuse(options)
    source = data if isinstance(data, MultimodalDataset) else materialized(data)
    record = record_of(source, "")
    if mode not in ("full", "transfer"):
        raise ValueError(f"mode='{mode}' is not available. Use 'full', or 'transfer' to keep the fitted steps before the model.")
    if mode == "full" and new_model is not None:
        raise ValueError("`new_model` needs `mode='transfer'`: a full training fits the recipe as it is.")
    if mode == "full" and isinstance(model, NativePipeline):
        again = model.retrain(record)
        RUNS[again._record["results"]["manifest"]["run_id"]] = again
        CONTENTS[again] = None if isinstance(source, MultimodalDataset) else source.content_hash()
        return RunResult(again)
    name = uuid4().hex
    made = retrain_n4a_native(
        _archive(model), record=json.dumps(record).encode(), run_id=f"run:retrain:{name}", container_id=f"archive:{name}",
        embed_training_record=False, host=PythonHost(), mode=mode,
        new_model=new_model if new_model is None or isinstance(new_model, Mapping) else {"model": new_model}, **_runtime(),
    )
    return TransferredModel(made["archive_bytes"])


def _archive(model: NativePipeline | TransferredModel) -> bytes:
    with TemporaryDirectory(prefix="nirs4all-model-") as folder:
        return model.export(Path(folder) / "model.n4a").read_bytes()


def _refuse(options: Mapping[str, Any]) -> None:
    if asked := [name for name, value in options.items() if value not in (None, False)]:
        raise ValueError(f"A model of Core does not take the option `{asked[0]}`.")
