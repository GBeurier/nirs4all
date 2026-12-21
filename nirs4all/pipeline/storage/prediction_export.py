"""Portable, read-only prediction array exports backed by a committed store snapshot."""

from __future__ import annotations

import base64
import io
import zipfile
from collections.abc import Collection, Generator
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .workspace_store import WorkspaceStore

if TYPE_CHECKING:
    import polars as pl

MAX_EXPORT_BYTES = 24 * 1024 * 1024
MAX_SOURCE_BYTES = 64 * 1024 * 1024


def _selected_datasets(names: Collection[str], selected: list[str] | None, export_format: str) -> list[str]:
    datasets = list(dict.fromkeys(selected)) if selected is not None else sorted(set(names))
    if not datasets:
        raise ValueError("not_found: No prediction datasets are available")
    if any(name not in names for name in datasets):
        raise ValueError("not_found: Selected prediction dataset does not exist")
    if export_format == "parquet" and len(datasets) != 1:
        raise ValueError("Parquet export requires exactly one dataset")
    return datasets


def _native_frames(workspace: Path, selected: list[str] | None, export_format: str) -> Generator[tuple[str, pl.DataFrame], None, None]:
    import numpy as np
    import polars as pl

    from nirs4all.data import Predictions
    from nirs4all.workspace.store import WorkspaceStore as NativeWorkspaceStore

    from .array_store import ArrayStore

    target = Predictions()
    with NativeWorkspaceStore.open_readonly(workspace) as store:
        store.load_predictions(target, dataset_name=None, load_arrays=True)
    by_dataset: dict[str, list[dict[str, Any]]] = {}
    for row in target.to_dicts():
        row["prediction_id"] = row["id"]
        row["sample_metadata"] = row.get("metadata")
        for key in ("sample_indices", "weights"):
            if row.get(key) is not None:
                row[key] = np.asarray(row[key])
        by_dataset.setdefault(row["dataset_name"], []).append(row)
    writer = ArrayStore(workspace, read_only=True)
    for name in _selected_datasets(by_dataset.keys(), selected, export_format):
        table = writer._records_to_table(by_dataset[name])
        # Native rows have no per-dataset source file to measure.
        if table.nbytes > MAX_SOURCE_BYTES:
            raise ValueError("Prediction array source exceeds 64 MiB")
        yield writer._parquet_path(name).name, pl.DataFrame(table)


def _legacy_frames(workspace: Path, selected: list[str] | None, export_format: str) -> Generator[tuple[str, pl.DataFrame], None, None]:
    import polars as pl

    if not (workspace / "store.sqlite").is_file():
        raise ValueError("not_found: Prediction results store does not exist")
    with WorkspaceStore(workspace, read_only=True) as store:
        live = store._fetch_pl("SELECT prediction_id, dataset_name FROM predictions")
        for name in _selected_datasets(live["dataset_name"].to_list(), selected, export_format):
            source = store.array_store._parquet_path(name)
            if source.is_symlink() or source.parent.is_symlink() or not source.resolve().is_relative_to(workspace.resolve()):
                raise ValueError("Unsafe prediction array file")
            if not source.is_file():
                raise ValueError(f"not_found: Prediction arrays missing for dataset {name}")
            if source.stat().st_size > MAX_SOURCE_BYTES:
                raise ValueError("Prediction array source exceeds 64 MiB")
            ids = live.filter(pl.col("dataset_name") == name)["prediction_id"].to_list()
            frame = pl.read_parquet(source)
            yield source.name, frame.filter(pl.col("prediction_id").is_in(ids) & (pl.col("dataset_name") == name))


def export_prediction_arrays(workspace_path: str, request: dict[str, Any]) -> dict[str, str]:
    """Export selected live prediction rows as self-describing Parquet or ZIP.

    Read the native SDK presentation at one pinned Core revision. The legacy
    store likewise uses a committed snapshot and omits deleted prediction arrays.
    """
    if set(request) - {"dataset_names", "format", "partition", "model_name"}:
        raise ValueError("Unknown prediction export fields")
    export_format = request.get("format", "zip")
    if export_format not in {"parquet", "zip"}:
        raise ValueError("Prediction export format must be parquet or zip")
    selected = request.get("dataset_names")
    if selected is not None and (not isinstance(selected, list) or not 1 <= len(selected) <= 128 or any(not isinstance(name, str) or not name or len(name) > 256 for name in selected)):
        raise ValueError("Prediction export requires 1 to 128 dataset names")
    for field in ("partition", "model_name"):
        if field in request and (not isinstance(request[field], str) or not request[field] or len(request[field]) > 256):
            raise ValueError(f"Invalid prediction export {field}")
    import polars as pl

    workspace = Path(workspace_path)
    frames = _native_frames if (workspace / "catalog.sqlite").exists() else _legacy_frames
    members: list[tuple[str, bytes]] = []
    seen_paths: set[str] = set()
    total = 0
    with closing(frames(workspace, selected, export_format)) as datasets:
        for index, (member, frame) in enumerate(datasets):
            for field in ("partition", "model_name"):
                if field in request:
                    frame = frame.filter(pl.col(field) == request[field])
            buffer = io.BytesIO()
            frame.write_parquet(buffer, compression="zstd")
            data = buffer.getvalue()
            total += len(data)
            if total > MAX_EXPORT_BYTES:
                raise ValueError("Prediction export exceeds 24 MiB")
            if member in seen_paths:
                member = f"{index}_{member}"
            seen_paths.add(member)
            members.append((member, data))

    if export_format == "parquet":
        filename, content = members[0]
        media_type = "application/octet-stream"
    else:
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for member, data in members:
                archive.writestr(member, data)
        content = output.getvalue()
        filename = "predictions_export.zip"
        media_type = "application/zip"
    if len(content) > MAX_EXPORT_BYTES:
        raise ValueError("Prediction export exceeds 24 MiB")
    return {"filename": filename, "media_type": media_type, "content_base64": base64.b64encode(content).decode("ascii")}
