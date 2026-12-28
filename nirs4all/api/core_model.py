"""Predict with the models that Core fitted, explain them, and train them again.

A model of Core is the result of `nirs4all.run`, a row of this result, or its `.n4a` file.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from nirs4all_core import FittedModel, NativePipeline, RunResult, StepRows, load_model, retrain_model
from nirs4all_io import dataset_item

from nirs4all.data.dataset import SpectroDataset, real_array
from nirs4all.data.inputs import rows_of
from nirs4all.hosts import PythonHost

from .core_run import bands_in, in_text, methods_library, record_of
from .results import PredictResult


def core_model(source: Any) -> NativePipeline | FittedModel | None:
    """The model of Core that `source` names, or None when Core did not make it."""
    if isinstance(source, (NativePipeline, FittedModel)):
        return source
    if isinstance(source, RunResult):
        return source.pipeline
    if isinstance(source, Mapping) and {"run_id", "variant_id", "refit_context"} <= source.keys():
        return _model_of_row(source)
    if isinstance(source, (str, Path)):
        return load_model(source, methods_library_path=methods_library(), host=PythonHost())
    return None


def _model_of_row(row: Mapping[str, Any]) -> NativePipeline:
    run: NativePipeline | None = getattr(row, "run", None)
    if run is None:
        raise ValueError("This row does not hold its run. Pass the row as the result gives it, the result, or the `.n4a` file that `result.export` writes.")
    final = RunResult(run).final or {}
    if all(row[name] == final.get(name) for name in ("variant_id", "model_id", "fold_id")):
        return run
    return RunResult(run).model_of(row)


def predict(model: NativePipeline | FittedModel, data: Any, options: Mapping[str, Any]) -> PredictResult:
    """Predict new rows. `options` are those of `nirs4all.predict`; an option that Core does not have is refused."""
    refuse(options)
    answer = model.predict(**_given(data))
    (block,) = answer["outputs"][0]["predictions"]
    values = np.asarray(block["values"])
    if answer.get("labels"):
        values = np.asarray(answer["labels"])
    scores = (answer.get("classification_probabilities") or [None])[0]
    return PredictResult(
        y_pred=values[:, 0] if values.ndim == 2 and values.shape[1] == 1 else values,
        metadata={"target_names": block.get("target_names"), "row_identity": answer["row_identity"], **({"cut_points": answer["cut_points"]} if "cut_points" in answer else {})},
        model_name=name_of(model) if isinstance(model, NativePipeline) else "",
        sample_ids=None if answer["unnamed_matrix"] else block["sample_ids"],
        y_proba=np.asarray(scores["values"]) if scores else None,
        class_names=answer["class_labels"] if scores else None,
    )


def transform(model: NativePipeline | FittedModel, data: Any, step: str | None) -> list[StepRows]:
    """New rows after the fitted steps, for `nirs4all.transform`."""
    return model.transform(step=step, **_given(data))


def _given(data: Any) -> dict[str, Any]:
    """New rows as a model of Core takes them."""
    if isinstance(data, np.ndarray):
        return {"x": np.atleast_2d(real_array(data))}
    return {"dataset": dict(data) if isinstance(data, Mapping) and "schema" in data else record_of(data)}


def name_of(model: NativePipeline) -> str:
    """The name of the model that answers: the one that the recipe gives, or the one of its operator."""
    nodes = model._record["training_outcome"]["effective_plan"]["graph_plan"]["graph"]["nodes"]
    outputs = {output["node_id"] for output in (model._record.get("package") or {}).get("output_bindings", ())}
    models = [node for node in nodes if node["kind"] == "model"]
    models = [node for node in models if node["id"] in outputs] or models
    return str(models[-1]["metadata"].get("dsl_name") or models[-1]["operator"].replace(":", ".").rsplit(".", 1)[-1]) if models else ""


def rows_to_explain(model: NativePipeline | FittedModel, data: Any) -> tuple[np.ndarray | None, dict[str, Any]]:
    """The rows, and how `NativePipeline.explain` reads them. A dataset keeps its names, wavelengths and metadata.

    The columns are those of the training, in its order, also for the figures and for the other engines. Several
    sources have no matrix for these two.
    """
    if isinstance(data, np.ndarray):
        return np.atleast_2d(real_array(data)), {}
    rows = rows_of(data)
    declared, matrices = bands_in(rows, model) if isinstance(model, NativePipeline) else rows
    record = dataset_item(declared, matrices, targets_read=isinstance(data, SpectroDataset))["dataset"]
    if len(declared["sources"]) > 1:
        return None, {"dataset": in_text(record)}
    headers = declared["sources"][0]["headers"]
    return record["dataset"]["sources"][0]["array"]["values"], {"dataset": in_text(record), **({"feature_names": headers} if headers else {})}


def retrain(model: NativePipeline | FittedModel, data: Any, options: Mapping[str, Any], *, mode: str, new_model: Any = None) -> RunResult | FittedModel:
    """Fit the recipe of a model on new data (`full`), or its last model only (`transfer`).

    A full training has folds and scores, and gives a `RunResult`. A transfer is one fit on all the rows, without
    scores, and gives the model. The option `random_state` is the seed of a full training.
    """
    options = dict(options)
    seed = options.pop("random_state", None)
    refuse(options)
    record = record_of(data)
    if mode == "full" and new_model is None and isinstance(model, NativePipeline):
        return RunResult(model.retrain(record, random_state=seed))
    return retrain_model(model, record, mode, new_model, random_state=seed, methods_library_path=methods_library(), host=PythonHost())


def refuse(options: Mapping[str, Any]) -> None:
    """Refuse an option that nothing would read."""
    # A run without its final model is not what these functions make.
    if asked := [name for name, value in options.items() if value not in (None, False) or name == "refit" and value is False]:
        raise ValueError(f"A model of Core does not take the option `{asked[0]}`.")
