"""Predict with the models that Core fitted, explain them, and train them again.

A model of Core is the result of `nirs4all.run`, a row of this result, or its `.n4a` file.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
from nirs4all_core import NativePipeline, RunResult, open_n4a_file, retrain_n4a_native

from nirs4all.hosts import PythonHost

from .core_run import RUNS, methods_library, record_of
from .result import PredictResult

#: The member that only the archive of a recipe run has.
RECIPE = "recipe.json"


def core_model(source: Any) -> NativePipeline | None:
    """The model of Core that `source` names, or None when another part of the SDK made it."""
    if isinstance(source, RunResult):
        return source.pipeline
    if isinstance(source, Mapping) and {"run_id", "variant_id", "refit_context"} <= source.keys():
        return _model_of_row(source)
    if isinstance(source, (str, Path)) and Path(source).suffix == ".n4a" and Path(source).is_file() and _is_recipe_run(Path(source)):
        return NativePipeline.load(source, methods_library_path=methods_library(), host=PythonHost())
    return None


def _model_of_row(row: Mapping[str, Any]) -> NativePipeline | None:
    if row["run_id"] not in RUNS:
        raise ValueError("The run of this row is closed. Pass the result, or the `.n4a` file that `result.export` writes.")
    run = RUNS[row["run_id"]]
    kept = RunResult(run).final or {}
    if any(row[name] != kept.get(name) for name in ("variant_id", "model_id")):
        raise ValueError(f"The run keeps `{kept.get('model_name')}`, the model that it selected and refitted. Pass `result.best`, or run the recipe of `{row['model_name']}` alone.")
    return run


def _is_recipe_run(path: Path) -> bool:
    try:
        with open_n4a_file(path) as file:
            return any(member["path"] == RECIPE for member in json.loads(file.manifest_bytes())["members"])
    except ValueError:  # Not a container of this version: its reader says so.
        return False


def predict(model: NativePipeline, data: Any, options: Mapping[str, Any]) -> PredictResult:
    """Predict new rows. `options` are those of `nirs4all.predict`; an option that Core does not have is refused."""
    _refuse(options)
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
        class_names=(answer.get("class_labels") or [json.loads(label) for label in scores["class_labels"]]) if scores else None,
    )


def _rows(data: Any) -> tuple[np.ndarray, dict[str, Any]]:
    """The features of new rows, with the names and the metadata that the user gave."""
    from nirs4all.pipeline.dagml.dataset import _materialize_dataset

    names = {}
    if isinstance(data, Mapping) and "X" in data and data.keys() <= {"X", "y", "sample_ids", "metadata"}:
        names = {key: data[key] for key in ("sample_ids", "metadata") if data.get(key) is not None}
        data = data["X"]
    if isinstance(data, tuple) and data and isinstance(data[0], np.ndarray):
        data = data[0]
    if not isinstance(data, np.ndarray):
        dataset = _materialize_dataset(str(data) if isinstance(data, Path) else data)
        if dataset.features_sources() != 1:
            raise ValueError("Core reads one source of new rows from Python.")
        data = dataset.x({}, layout="2d", concat_source=True)
    rows = np.asarray(data, dtype=float)
    return rows[None, :] if rows.ndim == 1 else rows, names


def name_of(model: NativePipeline) -> str:
    """The name of the final model: the one that the recipe gives, or the one of its operator."""
    nodes = model._record["training_outcome"]["effective_plan"]["graph_plan"]["graph"]["nodes"]
    models = [node for node in nodes if node["kind"] == "model"]
    return str(models[-1]["metadata"].get("dsl_name") or models[-1]["operator"].replace(":", ".").rsplit(".", 1)[-1]) if models else ""


def rows_to_explain(data: Any) -> tuple[np.ndarray, dict[str, Any]]:
    """The rows, and how `NativePipeline.explain` reads them. A dataset keeps its names, wavelengths and metadata."""
    from nirs4all.data import DatasetConfigs
    from nirs4all.data.dataset import SpectroDataset
    from nirs4all.pipeline.dagml.dataset import _materialize_dataset

    if isinstance(data, (str, Path, SpectroDataset, DatasetConfigs)) or isinstance(data, Mapping) and "X" not in data:
        dataset = _materialize_dataset(str(data) if isinstance(data, Path) else data)
        record = record_of(dataset, "")
        rows = np.asarray(record["dataset"]["sources"][0]["array"]["values"], dtype=float)
        headers = [str(header) for header in dataset.headers(0) or []]
        return rows, {"dataset": record, **({"feature_names": headers} if len(headers) == rows.shape[1] else {})}
    rows, names = _rows(data)
    return rows, {"x": rows, **names}


def retrain(model: NativePipeline, data: Any, options: Mapping[str, Any], *, mode: str, new_model: Any = None) -> RunResult | NativePipeline:
    """Fit the recipe of a model on new data (`full`), or its last model only (`transfer`).

    A full training has folds and scores, and gives a `RunResult`. A transfer is one fit on all the rows, without
    scores, and gives the model.
    """
    _refuse(options)
    host = PythonHost()
    record = record_of(data, "")
    if mode == "full":
        if new_model is not None:
            raise ValueError("`new_model` needs `mode='transfer'`: a full training fits the recipe as it is.")
        again = model.retrain(record)
        RUNS[again._record["results"]["manifest"]["run_id"]] = again
        return RunResult(again)
    if mode != "transfer":
        raise ValueError(f"mode='{mode}' is not available. Use 'full', or 'transfer' to keep the fitted steps before the model.")
    library = methods_library()
    with tempfile.TemporaryDirectory(prefix="nirs4all-transfer-") as folder:
        source, target = Path(folder) / "source.n4a", Path(folder) / "model.n4a"
        model.export(source)
        name = uuid4().hex
        made = retrain_n4a_native(
            source.read_bytes(), record=json.dumps(record).encode(), methods_library_path=library,
            methods_library_sha256=sha256(Path(library).read_bytes()).hexdigest(), run_id=f"run:transfer:{name}",
            container_id=f"archive:{name}", host=host, mode=mode,
            new_model=None if new_model is None else new_model if isinstance(new_model, Mapping) else {"model": new_model},
        )
        target.write_bytes(made["archive_bytes"])
        return NativePipeline.load(target, methods_library_path=library, host=host)


def _refuse(options: Mapping[str, Any]) -> None:
    if asked := [name for name, value in options.items() if value not in (None, False)]:
        raise ValueError(f"A model of Core does not take the option `{asked[0]}`.")
