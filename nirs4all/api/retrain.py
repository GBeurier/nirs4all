"""Train the recipe of a model again."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

from nirs4all_core._fitted_model import FittedModel, retrain_model
from nirs4all_core._native_multimodal import NativeMultimodal
from nirs4all_core._native_pipeline import NativePipeline
from nirs4all_core._run_result import RunResult
from nirs4all_core._native_pipeline import _invoke, _warned

from nirs4all.hosts import PythonHost

from .core_model import core_model, refuse
from .core_run import in_text, item_of, methods_library


def retrain(
    source: RunResult | NativePipeline | NativeMultimodal | FittedModel | Mapping[str, Any] | str | Path,
    data: Any,
    *,
    mode: str = "full",
    new_model: Any = None,
    random_state: int | None = None,
    **options: Any,
) -> RunResult | NativeMultimodal | FittedModel:
    """Train the recipe of a model on new data.

    Args:
        source: The result of :func:`nirs4all.run`, one of its rows, or its ``.n4a`` file.
        data: The new training data. A full run keeps its folds, repetition and aggregation as in :func:`nirs4all.run`.
        mode: ``"full"`` runs the complete recipe again, with its folds, variants and search. ``"transfer"`` keeps the fitted steps
            before the model, and fits the model on all the rows, without scores.
        new_model: Another model for ``"transfer"``.
        random_state: The seed of the new run. A transfer draws nothing and refuses it.

    Returns:
        A ``RunResult`` for a full training. A transfer gives the model, with ``predict`` and ``export``.

    Example:
        >>> again = nirs4all.retrain("model.n4a", (X_new, y_new))
    """
    fitted = core_model(source)
    if fitted is None:
        raise ValueError("`retrain` reads the result of `nirs4all.run`, one of its rows, or a `.n4a` file of `result.export` of nirs4all 1.11 or later.")
    refuse(options)
    if isinstance(fitted, NativeMultimodal):
        return fitted.retrain(data, mode=mode, new_model=new_model, random_state=random_state)
    item = item_of(data)
    record = in_text(item.pop("dataset"))
    host, library = PythonHost(), methods_library()
    if isinstance(fitted, FittedModel):
        return retrain_model(fitted, record, mode, new_model, random_state=random_state, methods_library_path=library, host=host)
    request = {"model": fitted._record, "dataset": record, "mode": mode, **item}
    if new_model is not None:
        request["new_model"] = host.recipe(new_model)
    if random_state is not None:
        request["random_state"] = random_state
    hosts = fitted._hosts or [host]
    with TemporaryDirectory() as folder:
        answer = _invoke(fitted._cli, "retrain", request, hosts=hosts, methods_library=library, run_id=f"run:retrain:{uuid4().hex}", destination=Path(folder) / "model.n4a")
        if "path" in answer:
            return FittedModel(Path(_warned(answer)["path"]).read_bytes(), library, hosts)
    return RunResult(NativePipeline(answer, fitted._cli, library, hosts))
