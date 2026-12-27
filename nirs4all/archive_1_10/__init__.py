"""Predict with the `.n4a` files that nirs4all 1.10 wrote.

Python wrote the fitted objects of these files. This package reads them, and only predicts. It is frozen: Core
writes and reads the files of nirs4all 1.11 and later.
"""

from __future__ import annotations

import hashlib
import io
import json
import platform
import zlib
from collections.abc import Mapping
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any
from zipfile import ZipFile, is_zipfile

import numpy as np
import pandas as pd
from joblib.numpy_pickle import NumpyUnpickler
from packaging.version import InvalidVersion, Version

if TYPE_CHECKING:
    from nirs4all.api.results import PredictResult

#: The member that describes the fitted model.
MANIFEST = "host/bundle_manifest.json"


def is_archive(path: str | Path) -> bool:
    """Whether a file has the form that nirs4all 1.10 wrote."""
    if not is_zipfile(path):
        return False
    with ZipFile(path) as file:
        return MANIFEST in file.namelist()


def predict(path: str | Path, data: Any) -> PredictResult:
    """Predict new rows with a file of nirs4all 1.10. This loads its fitted objects, which can run code."""
    from nirs4all.api.results import PredictResult

    model, manifest = _load(path)
    rows, names = _rows(data)
    values = np.asarray(model.predict(rows))
    probabilities = model.class_scores(rows)
    return PredictResult(
        y_pred=values[:, 0] if values.ndim == 2 and values.shape[1] == 1 else values, sample_ids=names, metadata={"target_names": manifest.get("target_names")},
        y_proba=None if probabilities is None else probabilities[0], class_names=None if probabilities is None else probabilities[1],
    )


def _load(path: str | Path) -> tuple[Any, dict[str, Any]]:
    from .models import Model

    with ZipFile(path) as file:
        manifest = json.loads(file.read(MANIFEST))
        writer = manifest.get("nirs4all_version")
        if writer is None or not writer.startswith("1.10."):
            raise ValueError(f"nirs4all {writer or 'before 1.10'} wrote `{path}`, and this version reads the files of 1.10 and of 1.11 or later. Predict with the version that wrote it, or train again.")
        members = [name for name in file.namelist() if name.startswith("artifacts/") and name.endswith(".joblib")]
        packed = file.read(members[0])
    if manifest.get("artifact_integrity", {}).get(members[0]) != f"sha256:{hashlib.sha256(packed).hexdigest()}":
        raise ValueError(f"The fitted model of `{path}` is not the one that nirs4all wrote: the file was changed or damaged. Take the original file again.")
    _check_packages(str(path), manifest.get("multimodal_host") or {})
    model = _Reader(str(path), io.BytesIO(zlib.decompress(packed) if packed[:1] == b"x" else packed), ensure_native_byte_order=True).load()
    if not isinstance(model, Model):
        raise ValueError(f"`{path}` has a `{type(model).__name__}`, which this version does not read. Predict with nirs4all 1.10, or train again.")
    return model, manifest


def _check_packages(path: str, written_with: Mapping[str, Any]) -> None:
    """Refuse a package of the fitted objects that is missing or older than the one that wrote them, before they are loaded."""
    needed: dict[str, str] = written_with.get("dependencies", {})
    python = platform.python_version()
    # Such a file holds the code of its classes, which another Python does not read.
    if "cloudpickle" in needed and written_with["python"].split(".")[:2] != python.split(".")[:2]:
        raise ImportError(f"`{path}` needs Python {written_with['python']}, and this is Python {python}. Predict with that version, or train again.")
    for package, wanted in needed.items():
        if package.startswith(("nirs4all", "dag-ml")):  # This package reads what they wrote.
            continue
        try:
            found: str | None = version(package)
        except PackageNotFoundError:
            found = None
        try:
            enough = found is not None and Version(found) >= Version(wanted)
        except InvalidVersion:
            enough = found == wanted
        if not enough:
            raise ImportError(f"`{path}` needs {package} {wanted} or later, and this environment has {found or 'no such package'}. Install it, or train again.")


class _Reader(NumpyUnpickler):
    """Give the classes of nirs4all 1.10 that a file names, from :mod:`.models` when they left the package."""

    def find_class(self, module: str, name: str) -> Any:
        from .models import CLASSES

        if module.startswith("nirs4all.") and name in CLASSES:
            return CLASSES[name]
        try:
            return super().find_class(module, name)
        except (ImportError, AttributeError) as error:
            raise ValueError(f"This file of nirs4all 1.10 needs `{module}.{name}`, which this environment does not have. Predict with nirs4all 1.10, or train again.") from error


def _rows(data: Any) -> tuple[Any, list[str] | None]:
    """The new rows with their names: one matrix, the sources by name, and the metadata columns."""
    from nirs4all_io import MultimodalDataset

    from nirs4all.data.inputs import read_dataset

    from .models import Rows

    if isinstance(data, MultimodalDataset):
        return Rows(None, {name: np.asarray(source.values) for name, source in data.sources.items()}, {}), list(data.sample_ids)
    names: list[str] | None = None
    metadata: dict[str, np.ndarray] = {}
    if isinstance(data, Mapping) and "X" in data:
        names, columns, data = data.get("sample_ids"), data.get("metadata"), data["X"]
        metadata = {} if columns is None else {str(name): np.asarray(cells) for name, cells in pd.DataFrame(columns).items()}
    if not isinstance(data, (np.ndarray, list)):
        dataset = read_dataset(data)
        table = dataset.metadata({})
        metadata, data = {name: table[name].to_numpy() for name in table.columns}, dataset.x({}, layout="2d", concat_source=True)
    matrix = np.concatenate([np.asarray(block, dtype=float) for block in data], axis=1) if isinstance(data, list) else np.asarray(data, dtype=float)
    return Rows(matrix.reshape(1, -1) if matrix.ndim == 1 else matrix, {}, metadata), names
