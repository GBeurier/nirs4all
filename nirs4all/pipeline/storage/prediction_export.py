"""Portable, read-only prediction array exports backed by a committed store snapshot."""

from __future__ import annotations

import base64
import io
import zipfile
from collections.abc import Generator
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import polars as pl

MAX_EXPORT_BYTES = 24 * 1024 * 1024
MAX_SOURCE_BYTES = 64 * 1024 * 1024


def _selected_datasets(by_dataset: dict[str, list[dict[str, Any]]], selected: list[str] | None, export_format: str) -> list[str]:
    datasets = list(dict.fromkeys(selected)) if selected is not None else sorted(by_dataset)
    if any(name not in by_dataset for name in datasets):
        raise ValueError("not_found: Selected prediction dataset does not exist")
    datasets = [name for name in datasets if by_dataset[name]]
    if not datasets:
        raise ValueError("not_found: No prediction datasets are available")
    if export_format == "parquet" and len(datasets) != 1:
        raise ValueError("Parquet export requires exactly one dataset")
    return datasets


def _native_frames(workspace: Path, selected: list[str] | None, export_format: str, filters: dict[str, str]) -> Generator[tuple[str, pl.DataFrame], None, None]:
    import numpy as np
    import polars as pl

    from nirs4all.data import Predictions
    from nirs4all.workspace.store import WorkspaceStore as NativeWorkspaceStore

    from .prediction_parquet import prediction_parquet_filename, prediction_records_to_table

    target = Predictions()
    with NativeWorkspaceStore.open_readonly(workspace) as store:
        store.load_predictions(target, dataset_name=None, load_arrays=True)
    by_dataset: dict[str, list[dict[str, Any]]] = {}
    for row in target.to_dicts():
        # The requested rows decide which datasets count. A dataset without one is known but not exported.
        rows = by_dataset.setdefault(row["dataset_name"], [])
        if any(row[field] != value for field, value in filters.items()):
            continue
        row["prediction_id"] = row["id"]
        row["sample_metadata"] = row.get("metadata")
        for key in ("sample_indices", "weights"):
            if row.get(key) is not None:
                row[key] = np.asarray(row[key])
        rows.append(row)
    for name in _selected_datasets(by_dataset, selected, export_format):
        table = prediction_records_to_table(by_dataset[name])
        # Native rows have no per-dataset source file to measure.
        if table.nbytes > MAX_SOURCE_BYTES:
            raise ValueError("Prediction array source exceeds 64 MiB")
        yield prediction_parquet_filename(name), pl.DataFrame(table)


def export_prediction_arrays(workspace_path: str, request: dict[str, Any]) -> dict[str, str]:
    """Export selected live prediction rows as self-describing Parquet or ZIP.

    Read the SDK presentation at one pinned Core revision.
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
    workspace = Path(workspace_path)
    filters: dict[str, str] = {field: request[field] for field in ("partition", "model_name") if field in request}
    members: list[tuple[str, bytes]] = []
    seen_paths: set[str] = set()
    total = 0
    with closing(_native_frames(workspace, selected, export_format, filters)) as datasets:
        for index, (member, frame) in enumerate(datasets):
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
