"""Predict with the models that Core fitted and explain them.

A model of Core is the result of `nirs4all.run`, a row of this result, or its `.n4a` file.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd
from nirs4all_core._fitted_model import FittedModel, load_model
from nirs4all_core._native_multimodal import NativeMultimodal
from nirs4all_core._native_pipeline import NativePipeline
from nirs4all_core._results import Experiment
from nirs4all_core._run_result import RunResult
from nirs4all_core._step_rows import StepRows
from nirs4all_core._workspace import Workspace

from nirs4all.data.dataset import real_array
from nirs4all.hosts import PythonHost

from .core_run import methods_library, record_of
from .results import PredictResult


def core_model(source: Any, row: Any = None) -> NativePipeline | NativeMultimodal | FittedModel | None:
    """The model of Core that `source` names, or None when Core did not make it."""
    from .session import Session

    if isinstance(source, Session):
        source = source._trained()
    if isinstance(source, Mapping) and {"run_id", "variant_id", "refit_context"} <= source.keys():
        row, source = source, getattr(source, "run", None)
        if source is None:
            raise ValueError("This row does not hold its run. Pass the row as the result gives it, the result, or the `.n4a` file that `result.export` writes.")
    if isinstance(source, Workspace):
        if not row:
            raise ValueError("Name the run of the workspace")
        with TemporaryDirectory() as folder:
            return core_model(source.export_model(row, Path(folder) / "model.n4a"))
    if isinstance(source, Experiment):
        source = source.path
    if isinstance(source, bytes):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "model.n4a"
            path.write_bytes(source)
            return core_model(path, row)
    if isinstance(source, (str, Path)):
        if not Path(source).exists():
            raise FileNotFoundError(f"There is no model file `{source}`.")
        source = load_model(source, methods_library_path=methods_library(), host=PythonHost())
    if row is not None:
        if isinstance(row, str):
            row = {"run_id": row}
        if isinstance(source, (NativePipeline, RunResult)):
            return source.model_of(row)
        raise ValueError("Give a run, its .n4a file, an experiment or a workspace with the row")
    if isinstance(source, RunResult):
        return source.pipeline
    if isinstance(source, (NativePipeline, NativeMultimodal, FittedModel)):
        return source
    return None


def predict(model: NativePipeline | NativeMultimodal | FittedModel, data: Any, sample_ids: Any) -> PredictResult:
    """Predict new rows and return the arrays of Core."""
    if isinstance(model, NativeMultimodal):
        answer = model.predict(data, sample_ids=sample_ids)
    else:
        answer = model.predict(**_given(data, sample_ids))
    return PredictResult(
        y_pred=np.asarray(answer["y_pred"]),
        metadata={key: answer[key] for key in ("target_names", "unnamed_targets", "row_identity", "cut_points") if key in answer},
        model_name=answer.get("model_name", ""),
        sample_ids=None if answer["unnamed_matrix"] else answer["sample_ids"],
        y_proba=np.asarray(answer["y_proba"]) if "y_proba" in answer else None,
        class_names=answer.get("class_names"),
        raw_values=np.asarray(answer["raw_values"]),
    )


def transform(model: NativePipeline | FittedModel, data: Any, step: str | None, sample_ids: Any) -> list[StepRows]:
    """New rows after the fitted steps, for `nirs4all.transform`."""
    return model.transform(step=step, **_given(data, sample_ids))


def _given(data: Any, sample_ids: Any = None) -> dict[str, Any]:
    """New rows as a model of Core takes them."""
    if sample_ids is not None:
        if isinstance(data, tuple) and len(data) == 2:
            data = {"X": data[0], "y": data[1]}
        elif isinstance(data, (np.ndarray, pd.DataFrame, list, tuple)):
            data = {"X": data}
        if isinstance(data, Mapping) and "X" in data and data.get("sample_ids") is None:
            data, sample_ids = {**data, "sample_ids": sample_ids}, None
    if isinstance(data, np.ndarray):
        return {"x": np.atleast_2d(real_array(data))}
    record = dict(data) if isinstance(data, Mapping) and "schema" in data else record_of(data)
    return {"dataset": record, "sample_ids": sample_ids}


def name_of(model: NativePipeline) -> str:
    """The name of the model that answers: the one that the recipe gives, or the one of its operator."""
    from nirs4all_core._native_pipeline import _invoke

    request = {"model": model._record, "request": {"name": "model_name"}}
    return str(_invoke(model._cli, "results", request)["rows"][0]["model_name"])


def refuse(options: Mapping[str, Any]) -> None:
    """Refuse an option that nothing would read."""
    for name, value in options.items():
        if name in ("verbose", "save_charts", "plots_visible", "save_artifacts") and value in (None, False):
            continue
        raise ValueError(f"A model of Core does not take the option `{name}`.")
