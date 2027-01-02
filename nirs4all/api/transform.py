"""New rows after the fitted steps of a trained model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from nirs4all_core._models import Model
from nirs4all_core._results import Results
from nirs4all_core._step_rows import StepRows

from .core_model import fitted_model


def transform(model: Results | Model | str | Path | Any, data: Any, step: str | None = None, *, sample_ids: Any = None) -> list[StepRows]:
    """New rows after the fitted steps of a trained model, as its prediction makes them.

    Args:
        model: What :func:`nirs4all.predict` takes: a result, one of its models, or a ``.n4a`` file.
        data: The rows, as for :func:`nirs4all.predict`.
        step: The name of a step, such as ``"snv"``, or its ``node``, which the answer has. Without it, the rows as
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
    return fitted_model(model, "transform").transform(data, step, sample_ids)
