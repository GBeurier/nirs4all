"""Predict with the models that Core fitted, explain them, and train them again.

A model of Core is the result of `nirs4all.run`, a row of this result, or its `.n4a` file.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from nirs4all_core import FittedModel, NativePipeline, RunResult, StepRows, load_model, retrain_model

from nirs4all.data.dataset import real_array
from nirs4all.hosts import PythonHost

from .core_run import in_text, item_of, methods_library, record_of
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
    return RunResult(run).model_of(row)


def predict(model: NativePipeline | FittedModel, data: Any, options: Mapping[str, Any]) -> PredictResult:
    """Predict new rows. `options` are those of `nirs4all.predict`; an option that Core does not have is refused."""
    answer = model.predict(**_given(data))
    return PredictResult(
        y_pred=np.asarray(answer["y_pred"]),
        metadata={key: answer[key] for key in ("target_names", "row_identity", "cut_points") if key in answer},
        model_name=answer.get("model_name", ""),
        sample_ids=None if answer["unnamed_matrix"] else answer["sample_ids"],
        y_proba=np.asarray(answer["y_proba"]) if "y_proba" in answer else None,
        class_names=answer.get("class_names"),
        raw_values=np.asarray(answer["raw_values"]),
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
    from nirs4all_core._native_pipeline import _invoke

    request = {"model": model._record, "request": {"name": "model_name"}}
    return str(_invoke(model._cli, "results", request)["rows"][0]["model_name"])


def retrain(model: NativePipeline | FittedModel, data: Any, options: Mapping[str, Any], *, mode: str, new_model: Any = None) -> RunResult | FittedModel:
    """Fit the recipe of a model on new data (`full`), or its last model only (`transfer`).

    A full training has folds and scores, and gives a `RunResult`. A transfer is one fit on all the rows, without
    scores, and gives the model. The option `random_state` is the seed of a full training.
    """
    options = dict(options)
    seed = options.pop("random_state", None)
    refuse(options)
    if mode == "full" and new_model is None and isinstance(model, NativePipeline):
        item = item_of(data)
        folds = {"folds": item["folds"]} if item.get("folds") else {}
        return RunResult(model.retrain(in_text(item["dataset"]), random_state=seed, **folds))
    return retrain_model(model, record_of(data), mode, new_model, random_state=seed, methods_library_path=methods_library(), host=PythonHost())


def refuse(options: Mapping[str, Any]) -> None:
    """Refuse an option that nothing would read."""
    for name, value in options.items():
        if name in ("verbose", "save_charts", "plots_visible", "save_artifacts") and value in (None, False):
            continue
        raise ValueError(f"A model of Core does not take the option `{name}`.")
