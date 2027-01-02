"""Predict new rows with a trained model."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from nirs4all_core._models import Model
from nirs4all_core._predictions import Predictions, predictions
from nirs4all_core._results import Results
from nirs4all_io import MultimodalDataset, TensorSource, metadata_columns

from nirs4all._sdk import PythonSdk

from ._trained import TrainedModel, trained_operator
from .core_model import fitted_model, refuse


def predict(model: Results | Model | str | Path | Any, data: Any, *, sample_ids: Any = None, predictor: str | None = None, **options: Any) -> Predictions:
    """Predict new rows with a trained model.

    Args:
        model: The result of :func:`nirs4all.run`, one of its models such as ``result.best``, what :func:`nirs4all.retrain` returned,
            or a ``.n4a`` or ``.onnx`` file. Also a model that another program trained: a fitted estimator, a network of PyTorch or Keras, or
            its file (``.joblib``, ``.pkl``, ``.h5``, ``.hdf5``, ``.keras``, ``.pt``, ``.pth``, ``.ckpt``, or the folder of AutoGluon or of a
            TensorFlow SavedModel). Such files and the Python operators of a ``.n4a`` can run code: open only a file that you trust.
        data: The rows: an array, ``{"X": X, "sample_ids": names, "metadata": columns}``, or a dataset as for :func:`nirs4all.run`.
            A model with a branch by metadata needs these columns. Sensors with their own order of the rows are
            ``{"sample_ids": names, "sources": {"source_0": {"sample_ids": own_names, "values": X}}}``, joined by the names.
            ``feature_axis_cm1`` beside ``values`` gives the bands of a sensor. ``groups`` and ``metadata`` beside ``sources``
            follow the names of ``sample_ids``.
            For a portable neural archive give a mapping with profile="onnx-neural-regression@1",
            X, sample_ids, feature_names in physical order and input_representation.
        sample_ids: The names of the rows, which the result keeps.
        predictor: ``refit``, or ``average``, ``weighted_average`` or the name of a fold for a run with ``keep_models="all"``.
        **options: Core has no other option, and refuses the one that you give.

    Returns:
        The predictions, with the probabilities of a classifier, and the scores when `data` has measured values.

    Raises:
        FileNotFoundError: The file does not exist.
        ValueError: The model or the rows cannot be used. The text says what to change.

    Example:
        >>> nirs4all.predict("model.n4a", X_new).table()
        >>> nirs4all.predict("ridge.joblib", X_new).predicted
    """
    refuse(options)
    if isinstance(data, Mapping) and isinstance(data.get("profile"), str) and data["profile"].startswith("onnx-neural-regression@"):
        if data["profile"] != "onnx-neural-regression@1":
            raise ValueError("unsupported neural prediction profile")
        from nirs4all_core import predict_onnx_neural

        if set(data) - {"X", "sample_ids", "feature_names", "input_representation", "profile"} or not {"X", "feature_names", "input_representation"} <= data.keys():
            raise ValueError("neural prediction expects X, feature_names, input_representation and sample_ids")
        if (sample_ids is not None) == ("sample_ids" in data):
            raise ValueError("give sample_ids exactly once")
        matrix = data["X"]
        if hasattr(matrix, "columns") and list(matrix.columns) != list(data["feature_names"]):
            raise ValueError("feature_names must match the input columns in order")
        if not isinstance(model, (str, Path, bytes)):
            raise TypeError("neural prediction requires a Core archive path or bytes")
        result = predict_onnx_neural(
            model if isinstance(model, bytes) else Path(model).read_bytes(), matrix,
            sample_ids=data.get("sample_ids", sample_ids), feature_names=data["feature_names"],
            input_representation=data["input_representation"],
        )
        return predictions(result["values"], result["sample_ids"], targets=result["target_names"], name=result["profile"], sdk=PythonSdk())
    if isinstance(data, Mapping) and "sample_ids" in data and isinstance(data.get("sources"), Mapping):
        data = _joined_by_name(**data)
    if (trained := trained_operator(model)) is not None:
        return TrainedModel(trained).predict(data, sample_ids, predictor)
    return fitted_model(model, "predict").predict(data, sample_ids, predictor)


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
