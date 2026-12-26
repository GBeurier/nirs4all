"""Labelled rows, and the predictions of a model for them, for the calibration and the robustness report."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np

from nirs4all.api.result import PredictResult, RunResult, _matching_sample_ids, _prediction_row_ids
from nirs4all.data.bands import matrix_bands
from nirs4all.data.config import DatasetConfigs
from nirs4all.data.dataset import SpectroDataset
from nirs4all.pipeline.dagml.target_capture import with_measured_targets


@dataclass
class LabelledRows:
    """Spectra with their targets, the name of the sample of each row, and metadata columns."""

    X: np.ndarray
    y: np.ndarray
    sample_ids: list[str]
    metadata: dict[str, list[Any]] = field(default_factory=dict)
    spectro: SpectroDataset | None = None

    def record(self) -> dict[str, Any]:
        """The same rows as a public dataset record, which Core reads."""
        from nirs4all_io.public_dataset import dataset

        rows = [f"row{at}" for at in range(len(self.sample_ids))] if len(set(self.sample_ids)) < len(self.sample_ids) else self.sample_ids
        made = dataset({"spectra": self.X}, sample_ids=rows, origin_ids=self.sample_ids, y=self.y, metadata=self.metadata or None)
        return cast(dict[str, Any], made.to_dict())


def labelled_rows(data: Any, selector: Mapping[str, Any] | None = None, unnamed: str = "sample") -> LabelledRows:
    """Read ``(X, y)``, a mapping with ``X``, ``y``, ``sample_ids`` and ``metadata``, or the selected rows of a dataset.

    The name of a sample is the one that a run gives to it, so that the training samples of a model are found.
    Rows without names are ``unnamed`` and their number: give another word to rows of another set.
    """
    if isinstance(data, tuple):
        data = dict(zip(("X", "y", "sample_ids", "metadata"), data, strict=False))
    if isinstance(data, Mapping) and "X" in data:
        if unknown := sorted(set(data) - {"X", "y", "sample_ids", "metadata"}):
            raise ValueError(f"labelled rows accept X, y, sample_ids and metadata, not {', '.join(map(str, unknown))}")
        if data.get("y") is None:
            raise ValueError("labelled rows need their measured targets in y")
        X, y = np.asarray(data["X"], dtype=float), np.asarray(data["y"])
        names = data.get("sample_ids")
        ids = [f"{unnamed}{at}" for at in range(len(X))] if names is None else [str(name) for name in names]
        metadata = {str(name): np.asarray(cells).tolist() for name, cells in dict(data.get("metadata") or {}).items()}
        return LabelledRows(X, y[:, 0] if y.ndim == 2 and y.shape[1] == 1 else y, ids, metadata)
    from nirs4all.pipeline.dagml.identity import mint_identity

    if not isinstance(data, SpectroDataset):
        configs = data if isinstance(data, DatasetConfigs) else DatasetConfigs(data)
        if len(configs.configs) != 1:
            raise ValueError("give exactly one dataset")
        data = configs.get_dataset_at(0)
    chosen = dict(selector or {})
    # Whole numbers and text are read as they were measured, not as label numbers.
    y = np.asarray(with_measured_targets(data).y({**chosen, "y": "raw"}, include_augmented=False))
    if y.shape[0] == 0:
        partitions = sorted(map(str, set(data.index_column("partition", {}))))
        raise ValueError(f"No sample matches the selector {chosen}. The partitions of this dataset are: {', '.join(partitions)}.")
    X = np.asarray(data.x(chosen, layout="2d", concat_source=True, include_augmented=False), dtype=float)
    pairs = zip(data.index_column("sample", chosen), data.index_column("origin", chosen), strict=True)
    names = {row.sample_int: row.sample_id for row in mint_identity(data).identities}
    frame = data.metadata(chosen, include_augmented=False)
    metadata = {name: frame[name].to_list() for name in frame.columns}
    return LabelledRows(X, y[:, 0] if y.ndim == 2 and y.shape[1] == 1 else y,
                        [names[sample] for sample, origin in pairs if sample == origin], metadata, data)


def predictor(model: Any, workspace_path: str | Path | None = None) -> Callable[[LabelledRows, np.ndarray], PredictResult]:
    """Predict a matrix with an estimator, a run result, a ``.n4a`` file, or the chain of a workspace.

    The matrix can differ from the spectra of its rows: these give the names and the wavelengths.
    """
    if hasattr(model, "predict") and not isinstance(model, RunResult):
        def ask(rows: LabelledRows, X: np.ndarray) -> PredictResult:
            classes = getattr(model, "classes_", None)
            scores = model.predict_proba(X) if classes is not None and hasattr(model, "predict_proba") else None
            return PredictResult(y_pred=np.asarray(model.predict(X)), y_proba=scores, class_names=None if classes is None else list(classes))
        return ask

    def replay(rows: LabelledRows, X: np.ndarray) -> PredictResult:
        from nirs4all.api.predict import predict

        chain = isinstance(model, str) and workspace_path is not None and not model.endswith(".n4a")
        with nullcontext() if rows.spectro is None else matrix_bands(rows.spectro):
            result = predict(**({"chain_id": model} if chain else {"model": model}), data={"X": X, "sample_ids": rows.sample_ids},
                             workspace_path=workspace_path, verbose=0)
        _matching_sample_ids(rows.sample_ids, _prediction_row_ids(result))
        return result
    return replay


def training_samples(model: Any, workspace_path: str | Path | None = None) -> set[str] | None:
    """The samples that fitted or selected the model, or ``None`` when it does not record them, like an estimator or a file."""
    from nirs4all.data.predictions import Predictions

    predictions, chain_id = None, model if isinstance(model, str) else None
    if isinstance(model, RunResult):
        predictions, model = model.predictions, model.best
    if isinstance(model, Mapping):
        chain_id, workspace_path = model.get("chain_id"), workspace_path or model.get("workspace_path")
    if not isinstance(predictions, Predictions) and workspace_path is not None and (Path(workspace_path) / "catalog.sqlite").exists():
        predictions = Predictions.from_workspace(workspace_path)
    if not chain_id or not isinstance(predictions, Predictions):
        return None
    return {
        str(sample)
        for row in predictions.filter_predictions(load_arrays=True)
        if row.get("chain_id") == chain_id and row["partition"] in {"train", "val"} and not _shows_test_rows(row)
        for sample in (row.get("metadata") or {}).get("physical_sample_id") or ()
    } or None


def _shows_test_rows(row: Mapping[str, Any]) -> bool:
    """Without a splitter, the test rows are also stored as ``val``. A model that nothing chose has not used them."""
    evaluation = (row.get("result_metadata") or {}).get("evaluation") or {}
    return row["partition"] == "val" and row.get("refit_context") == "full_train" and evaluation.get("test_only_measures") is True


def names(value: str | Sequence[str]) -> list[str]:
    """One name or several names, as a list."""
    return [value] if isinstance(value, str) else list(value)
