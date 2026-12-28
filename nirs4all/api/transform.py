"""New rows after the fitted steps of a trained model."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from nirs4all_core._fitted_model import FittedModel
from nirs4all_core._native_pipeline import NativePipeline
from nirs4all_core._run_result import RunResult
from nirs4all_core._step_rows import StepRows

from .core_model import core_model
from .core_model import transform as transform_on_core


def transform(model: RunResult | Mapping[str, Any] | str | Path | Any, data: Any, step: str | None = None, *, sample_ids: Any = None) -> list[StepRows]:
    """New rows after the fitted steps of a trained model, as its prediction makes them.

    Args:
        model: What :func:`nirs4all.predict` takes: a result, one of its rows, or a ``.n4a`` file.
        data: The rows, as for :func:`nirs4all.predict`.
        step: The name of a step, such as ``"snv"``, or its ``node``, which ``result.pipeline.steps`` gives. Without it, the rows as
            the model reads them.
        sample_ids: The names of the rows, which the result keeps.

    Returns:
        One table for each place that the rows come from: one for a plain pipeline, one for each model of a stack, and one for each
        branch or source that has the step. Each has ``values``, ``sample_ids``, ``node``, ``name``, ``branch`` and ``sources``, with
        the names and the wavelengths of the columns. ``to_dataframe()`` gives them together.

    Raises:
        FileNotFoundError: The file does not exist.
        ValueError: The model has no such step, or the rows cannot be used. The text says what to change.

    Example:
        >>> [spectra] = nirs4all.transform("model.n4a", X_new, "snv")
        >>> spectra.values.shape
    """
    fitted = core_model(model)
    if not isinstance(fitted, (NativePipeline, FittedModel)):
        raise ValueError("`transform` reads the result of `nirs4all.run`, one of its rows, or a `.n4a` file of `result.export`.")
    return transform_on_core(fitted, data, step, sample_ids)
