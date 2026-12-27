"""Predict with the `.n4a` files that nirs4all 1.10 wrote.

Python wrote the fitted objects of most of these files. Those of `engine="native"` have the states of n4m, which Core
reads. This package only predicts. It is frozen: Core writes and reads the files of nirs4all 1.11 and later.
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
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any
from zipfile import ZipFile, is_zipfile

import nirs4all_core as core
import numpy as np
import pandas as pd
from joblib.numpy_pickle import NumpyUnpickler
from packaging.version import InvalidVersion, Version

if TYPE_CHECKING:
    from nirs4all.api.results import PredictResult

#: The member that describes the fitted model.
MANIFEST = "host/bundle_manifest.json"
#: The member with the model of a file of `engine="native"`.
NATIVE = "dagml/model.json"


class Archive:
    """A model file of nirs4all 1.10, read once: a later change of the file has no effect."""

    def __init__(self, path: str | Path) -> None:
        self.path, self._content = str(path), Path(path).read_bytes()

    def predict(self, data: Any) -> PredictResult:
        """Predict new rows. This loads the fitted objects of the file, which can run code."""
        from nirs4all.api.results import PredictResult

        with ZipFile(io.BytesIO(self._content)) as file:
            if MANIFEST not in file.namelist():
                return self._predict_native(data, json.loads(file.read(NATIVE)))
        model, manifest = _load(self.path, self._content)
        rows, names = _rows(data)
        values = np.asarray(model.predict(rows))
        probabilities, points = model.class_scores(rows), model.cut_points()
        return PredictResult(
            y_pred=values[:, 0] if values.ndim == 2 and values.shape[1] == 1 else values, sample_ids=names,
            metadata={"target_names": manifest.get("target_names"), **({} if points is None else {"cut_points": points})},
            y_proba=None if probabilities is None else probabilities[0], class_names=None if probabilities is None else probabilities[1],
        )

    def _predict_native(self, data: Any, package: dict[str, Any]) -> PredictResult:
        """Predict rows, or the partition of a record: ``{"record": record, "partition": name}``."""
        from nirs4all.api.core_run import methods_library
        from nirs4all.api.results import PredictResult

        library = methods_library()
        runtime = {"methods_library_path": library, "methods_library_sha256": hashlib.sha256(Path(library).read_bytes()).hexdigest(), "request_id": "replay:nirs4all", "run_id": "run:nirs4all"}
        targets = package["output_bindings"][0]["target_names"]
        if isinstance(data, Mapping) and "record" in data:
            record = data["record"]
            record = Path(record).read_bytes() if isinstance(record, (str, Path)) else record if isinstance(record, bytes) else json.dumps(core.dataset(record).to_dict()).encode()
            source = core.inspect_n4a_bytes(self._content)["training"]["source_id"]
            answer = core.predict_n4a_native(self._content, record=record, entrypoint="predict-external", source_id=source, partition=data["partition"], **runtime)
            given = names = answer["sample_ids"]
            outcome = answer["replay"]
        else:
            rows, given = _rows(data)
            names = [f"row{at}" for at in range(len(rows.x))] if given is None else [str(name) for name in given]
            with TemporaryDirectory() as folder:
                path = Path(folder) / "model.n4a"
                path.write_bytes(self._content)
                outcome = core.predict_methods_archive_v2_matrix(path, names, rows.x.tolist(), targets, outcome_id="outcome:nirs4all", **runtime)
        (block,) = outcome["outputs"][0]["predictions"]
        found = dict(zip(block["sample_ids"], block["values"], strict=True))
        values = np.array([found[name] for name in names])
        return PredictResult(y_pred=values[:, 0] if values.shape[1] == 1 else values, sample_ids=given, metadata={"target_names": targets})

    def export(self, path: str | Path) -> Path:
        """Write the same file at another place."""
        Path(path).write_bytes(self._content)
        return Path(path)


def open_archive(path: str | Path) -> Archive | None:
    """The model of a file that nirs4all 1.10 wrote, or None."""
    if not is_zipfile(path):
        return None
    with ZipFile(path) as file:
        known = {MANIFEST, NATIVE} & set(file.namelist())
    return Archive(path) if known else None


def _load(path: str, content: bytes) -> tuple[Any, dict[str, Any]]:
    from .models import Model

    with ZipFile(io.BytesIO(content)) as file:
        manifest = json.loads(file.read(MANIFEST))
        writer = manifest.get("nirs4all_version")
        if writer is None or not writer.startswith("1.10."):
            raise ValueError(f"nirs4all {writer or 'before 1.10'} wrote `{path}`, and this version reads the files of 1.10 and of 1.11 or later. Predict with the version that wrote it, or train again.")
        members = [name for name in file.namelist() if name.startswith("artifacts/") and name.endswith(".joblib")]
        if not members:
            raise ValueError(f"`{path}` lacks its fitted model `{', '.join(manifest.get('artifact_integrity', {}))}`: the file was changed or damaged. Take the original file again.")
        packed = file.read(members[0])
    if manifest.get("artifact_integrity", {}).get(members[0]) != f"sha256:{hashlib.sha256(packed).hexdigest()}":
        raise ValueError(f"The fitted model of `{path}` is not the one that nirs4all wrote: the file was changed or damaged. Take the original file again.")
    _check_packages(path, manifest.get("multimodal_host") or {})
    model = _Reader(path, io.BytesIO(zlib.decompress(packed) if packed[:1] == b"x" else packed), ensure_native_byte_order=True).load()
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
