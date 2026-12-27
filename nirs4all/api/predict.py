"""Predict new rows with a trained model."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from nirs4all_core import RunResult
from nirs4all_io import MultimodalDataset, TensorSource, metadata_columns

from nirs4all import archive_1_10

from .core_model import core_model, refuse
from .core_model import predict as predict_on_core
from .results import PredictResult


def predict(model: RunResult | Mapping[str, Any] | str | Path | Any, data: Any, *, sample_ids: Any = None, **options: Any) -> PredictResult:
    """Predict new rows with a trained model.

    Args:
        model: The result of :func:`nirs4all.run`, one of its rows such as ``result.best``, what :func:`nirs4all.retrain` returned,
            or a ``.n4a`` file. A file with Python operators loads their fitted objects, which can run code: open only a
            file that you trust. The files that nirs4all 1.10 wrote are read too.
        data: The rows: an array, ``{"X": X, "sample_ids": names, "metadata": columns}``, or a dataset as for :func:`nirs4all.run`.
            A model with a branch by metadata needs these columns. Sensors with their own order of the rows are
            ``{"sample_ids": names, "sources": {"source_0": {"sample_ids": own_names, "values": X}}}``, joined by the names.
            ``feature_axis_cm1`` beside ``values`` gives the bands of a sensor. ``groups`` and ``metadata`` beside ``sources``
            follow the names of ``sample_ids``.
        sample_ids: The names of the rows, which the result keeps.
        **options: Core has no other option, and refuses the one that you give.

    Returns:
        The predictions, with the probabilities of a classifier.

    Raises:
        FileNotFoundError: The file does not exist.
        ValueError: The model or the rows cannot be used. The text says what to change.

    Example:
        >>> nirs4all.predict("model.n4a", X_new).to_dataframe()
    """
    refuse(options)
    if isinstance(model, (str, Path)) and not Path(model).exists():
        raise FileNotFoundError(f"There is no model file `{model}`.")
    if sample_ids is not None:
        if isinstance(data, Mapping) and data.get("sample_ids") is not None:
            raise ValueError("give the names of the rows in `data` or in `sample_ids`, not in both")
        data = {**(data if isinstance(data, Mapping) and "X" in data else {"X": data}), "sample_ids": sample_ids}
    if isinstance(data, Mapping) and "sample_ids" in data and isinstance(data.get("sources"), Mapping):
        data = _joined_by_name(**data)
    fitted = core_model(model)
    old = model if isinstance(model, archive_1_10.Archive) else archive_1_10.open_archive(model) if fitted is None and isinstance(model, (str, Path)) else None
    if old is not None:
        return old.predict(data)
    if fitted is None and isinstance(model, (str, Path)):
        raise ValueError(f"`{model}` is not a model file of nirs4all 1.10 or later. Predict with the version that wrote it, or train again and write the file with `result.export`.")
    if fitted is None:
        raise ValueError("`predict` reads the result of `nirs4all.run`, one of its rows, or a `.n4a` file of `result.export`.")
    return predict_on_core(fitted, data, options)


def _joined_by_name(sample_ids: Any, sources: Mapping[str, Mapping[str, Any]], groups: Any = None, metadata: Any = None) -> MultimodalDataset:
    """The rows of these sources in the order of ``sample_ids``, which ``groups`` and ``metadata`` have already."""
    def source(sample_ids: Any, values: Any, feature_axis_cm1: Any = None) -> TensorSource:
        if feature_axis_cm1 is None:
            return TensorSource(values, sample_ids, representation_id="tabular_numeric")
        return TensorSource(values, sample_ids, representation_id="signal_1d", axis_units={"wavelength": "cm-1"}, axis_coordinates={"wavelength": feature_axis_cm1})

    return MultimodalDataset(
        {name: source(**given) for name, given in sources.items()}, sample_ids=sample_ids, partitions=["predict"] * len(sample_ids),
        groups=groups, metadata=None if metadata is None else metadata_columns(metadata),
    )
