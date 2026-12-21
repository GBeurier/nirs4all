"""Parquet-based storage for prediction arrays.

Stores dense numerical arrays (y_true, y_pred, y_proba, optional replay X,
sample_indices, weights) in one Parquet file per dataset, with Zstd compression.  Each
file embeds lightweight metadata columns (model_name, fold_id, partition,
metric, val_score, task_type) making it self-describing and portable.

The relational metadata (runs, pipelines, chains, full scores) stays in
SQLite.  This module only manages the array sidecar files.

Classification string/int64 targets use optional versioned JSON label columns,
with a sorted typed vocabulary and integer positions. These positions describe
storage only: they never change the model's probability-column class order.
Purely numerical files retain their historical schema and target representation.

Workspace layout::

    workspace/
        store.sqlite          # Metadata only
        arrays/
            wheat.parquet     # All prediction arrays for dataset "wheat"
            corn.parquet      # All prediction arrays for dataset "corn"
            _tombstones.json  # Pending deletes (prediction_ids)
"""

from __future__ import annotations

import contextlib
import errno
import functools
import gc
import json
import logging
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Concatenate, ParamSpec, TypeVar

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from nirs4all.data._predictions.target_codec import decode_target_array

from .prediction_parquet import (
    LABEL_PREDICTION_SCHEMA,
    PREDICTION_SCHEMA,
    prediction_parquet_filename,
    prediction_records_to_table,
)

try:  # POSIX advisory locking
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]
try:  # Windows byte-range locking
    import msvcrt
except ImportError:  # pragma: no cover - POSIX
    msvcrt = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)


_P = ParamSpec("_P")
_R = TypeVar("_R")


def _locked(method: Callable[Concatenate[ArrayStore, _P], _R]) -> Callable[Concatenate[ArrayStore, _P], _R]:
    """Serialize an ArrayStore mutation against other processes (and threads).

    See :meth:`ArrayStore._process_lock` for the locking semantics.
    """

    @functools.wraps(method)
    def wrapper(self: ArrayStore, *args: _P.args, **kwargs: _P.kwargs) -> _R:
        with self._process_lock():
            return method(self, *args, **kwargs)

    return wrapper


# Zstd level 3: good compression ratio, fast decompression
_COMPRESSION = "zstd"
_COMPRESSION_LEVEL = 3
_TOMBSTONE_FILE = "_tombstones.json"
_WINDOWS_REPLACE_RETRIES = 12
_WINDOWS_REPLACE_INITIAL_DELAY_S = 0.01

# Characters invalid in filenames across platforms
def _unique_metadata_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject duplicate keys at any depth before migration can lose a value."""
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate metadata key")
    return obj


def _read_metadata(row: dict[str, Any], field: str, *, strict: bool) -> Any:
    raw = row.get(field)
    if raw is None:
        return {}
    if not strict:
        if isinstance(raw, str):
            with contextlib.suppress(json.JSONDecodeError, TypeError):
                return json.loads(raw)
        return {}

    # The writer accepts NumPy values, including NaN in per-sample metadata.
    # Keep that representation while enforcing the object contract on reload.
    try:
        if not isinstance(raw, str):
            raise TypeError("Expected text")
        obj = json.loads(raw, object_pairs_hook=_unique_metadata_object)
        if not isinstance(obj, dict):
            raise ValueError("Expected a JSON object")
        return obj
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {field} for prediction {row['prediction_id']!r}: {exc}") from exc


def _align_to_schema(table: pa.Table, target_schema: pa.Schema) -> pa.Table:
    """Align a table to the target schema, adding missing columns (as null) and dropping extra ones."""
    columns = []
    for field in target_schema:
        if field.name in table.schema.names:
            col = table.column(field.name)
            if col.type != field.type:
                col = col.cast(field.type)
            columns.append(col)
        else:
            columns.append(pa.nulls(len(table), type=field.type))
    return pa.table(columns, schema=target_schema)


def _atomic_replace_with_windows_retry(tmp: Path, path: Path) -> None:
    """Atomically publish ``tmp`` to ``path``, tolerating transient Windows locks.

    PyArrow/Polars readers can briefly keep a Parquet destination handle open on
    Windows after a read-modify-write cycle. ``os.replace`` is still the correct
    publication primitive, but unlike POSIX it raises ``PermissionError`` while
    another handle lacks delete sharing. Retry only that platform-specific case.
    """
    delay = _WINDOWS_REPLACE_INITIAL_DELAY_S
    for attempt in range(_WINDOWS_REPLACE_RETRIES):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if os.name != "nt" or attempt == _WINDOWS_REPLACE_RETRIES - 1:
                raise
            gc.collect()
            time.sleep(delay)
            delay = min(delay * 2, 0.25)


class ArrayStore:
    """Parquet-backed storage for prediction arrays.

    Arrays live under ``base_dir / 'arrays'``, one ``.parquet`` file per
    dataset.  Writes append row groups; deletes use a tombstone file that
    is applied during :meth:`compact`.

    Args:
        base_dir: Workspace root directory.  The ``arrays/`` subdirectory
            is created automatically.
    """

    def __init__(self, base_dir: Path, *, read_only: bool = False) -> None:
        self._read_only = read_only
        self._base_dir = Path(base_dir)
        self._arrays_dir = self._base_dir / "arrays"
        if read_only:
            return
        self._arrays_dir.mkdir(parents=True, exist_ok=True)
        # A temp file can belong to another ArrayStore instance that is actively
        # publishing a write.  Serialize crash cleanup with mutations so the
        # constructor never unlinks a live writer's file before os.replace().
        with self._process_lock():
            for tmp_file in self._arrays_dir.glob("*.parquet.tmp"):
                try:
                    tmp_file.unlink()
                    logger.debug("Cleaned orphaned temp file: %s", tmp_file.name)
                except OSError:
                    pass

    @property
    def arrays_dir(self) -> Path:
        """Directory containing the Parquet array files."""
        return self._arrays_dir

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _parquet_path(self, dataset_name: str) -> Path:
        """Return the Parquet file path for a given dataset."""
        return self._arrays_dir / prediction_parquet_filename(dataset_name)

    def _tombstone_path(self) -> Path:
        return self._arrays_dir / _TOMBSTONE_FILE

    def _read_tombstones(self) -> dict[str, str]:
        """Read the tombstone file.  Returns {prediction_id: timestamp}."""
        path = self._tombstone_path()
        if not path.exists():
            return {}
        with open(path) as f:
            return dict(json.load(f))

    def _write_tombstones(self, tombstones: dict[str, str]) -> None:
        """Write the tombstone file atomically via temp + rename."""
        path = self._tombstone_path()
        if not tombstones:
            if path.exists():
                path.unlink()
            return
        tmp = path.with_suffix(".json.tmp")
        with open(tmp, "w") as f:
            json.dump(tombstones, f)
        _atomic_replace_with_windows_retry(tmp, path)

    @contextlib.contextmanager
    def _process_lock(self):
        """Advisory inter-process lock serializing Parquet/tombstone mutations.

        Every mutation is a whole-file read-modify-write (``save_batch``,
        ``compact``) or a read-modify-write of the tombstone JSON
        (``delete_batch``); two processes mutating the same workspace concurrently
        would silently lose one side's writes (last-writer-wins). An exclusive lock
        on ``arrays/.lock`` serializes them: ``fcntl.flock`` on POSIX,
        ``msvcrt.locking`` on Windows, no-op where neither exists (behaviour is then
        unchanged from before). Each acquisition opens its own descriptor, so
        concurrent mutations from two threads of one process serialize too.
        Mutations never nest, so the non-reentrant lock cannot self-deadlock.
        Readers stay lock-free: ``_atomic_write_parquet`` publishes via temp +
        ``os.replace``, so they see old-or-new files, never torn ones.
        """
        if self._read_only:
            raise RuntimeError("ArrayStore is read-only")
        fd = os.open(str(self._arrays_dir / ".lock"), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_EX)
            elif msvcrt is not None:  # pragma: no cover - Windows only
                while True:
                    try:
                        msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
                        break
                    except OSError as exc:
                        # LK_LOCK sleeps 1s between its 10 attempts, then raises
                        # EDEADLOCK/EACCES on pure contention — keep waiting. Any
                        # other errno is a real filesystem fault: surface it.
                        if exc.errno not in (errno.EACCES, errno.EDEADLOCK):
                            raise
                        continue
            try:
                yield
            finally:
                if fcntl is not None:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                elif msvcrt is not None:  # pragma: no cover - Windows only
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        finally:
            os.close(fd)

    @staticmethod
    def _atomic_write_parquet(table: pa.Table, path: Path) -> None:
        """Write a Parquet table atomically via temp file + rename.

        Prevents data loss if a crash occurs mid-write: the original
        file remains intact until the new file is fully written and
        ``os.replace()`` atomically swaps the name.
        """
        tmp = path.with_suffix(".parquet.tmp")
        try:
            pq.write_table(
                table,
                tmp,
                compression=_COMPRESSION,
                compression_level=_COMPRESSION_LEVEL,
            )
            _atomic_replace_with_windows_retry(tmp, path)
        except BaseException:
            # Clean up partial temp file on any failure
            with contextlib.suppress(OSError):
                tmp.unlink()
            raise

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    @_locked
    def save_batch(self, records: list[dict]) -> int:
        """Write prediction arrays to Parquet.

        Each dict should contain::

            {prediction_id, dataset_name, model_name, fold_id, partition,
             metric, val_score, task_type, y_true, y_pred, y_proba,
             y_proba_shape, X, X_shape, spectra, spectra_shape,
             sample_indices, weights, sample_metadata, result_metadata}

        Records are grouped by ``dataset_name``; each group is appended
        to its dataset Parquet file.  Writes are idempotent by
        ``prediction_id`` (duplicates resolved on :meth:`compact`).

        Args:
            records: List of prediction array records.

        Returns:
            Number of rows written.
        """
        if not records:
            return 0

        # Validate every label payload before clearing tombstones or publishing
        # any dataset. A malformed late record must not partially resurrect IDs.
        groups: dict[str, list[dict]] = {}
        for rec in records:
            ds = rec["dataset_name"]
            groups.setdefault(ds, []).append(rec)
        tables = {dataset_name: prediction_records_to_table(group_records) for dataset_name, group_records in groups.items()}

        # Clear tombstones for prediction_ids being written (handles upserts)
        written_ids = {rec["prediction_id"] for rec in records}
        tombstones = self._read_tombstones()
        cleared = {k: v for k, v in tombstones.items() if k not in written_ids}
        if len(cleared) != len(tombstones):
            self._write_tombstones(cleared)

        total_written = 0
        for dataset_name, group_records in groups.items():
            table = tables[dataset_name]
            path = self._parquet_path(dataset_name)

            if path.exists():
                existing = pq.read_table(path)
                # Appending regression records must retain earlier typed labels.
                schema = LABEL_PREDICTION_SCHEMA if any(name in {"y_true_labels", "y_pred_labels"} for name in (*existing.schema.names, *table.schema.names)) else PREDICTION_SCHEMA
                if existing.schema != schema:
                    existing = _align_to_schema(existing, schema)
                if table.schema != schema:
                    table = _align_to_schema(table, schema)
                combined = pa.concat_tables([existing, table])
                self._atomic_write_parquet(combined, path)
            else:
                self._atomic_write_parquet(table, path)

            total_written += len(group_records)

        return total_written

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def load_batch(
        self,
        prediction_ids: list[str],
        dataset_name: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Load arrays for multiple predictions.

        Uses predicate pushdown on ``prediction_id`` for efficient reads.

        Args:
            prediction_ids: List of prediction IDs to load.
            dataset_name: If given, reads only that dataset's file.

        Returns:
            ``{prediction_id: {y_true, y_pred, y_proba, X, spectra,
            sample_indices, weights, sample_metadata, result_metadata}}``
        """
        return self._load_batch(prediction_ids, dataset_name or None, strict=False)

    def _load_batch(
        self,
        prediction_ids: list[str],
        dataset_name: str | None,
        *,
        strict: bool,
    ) -> dict[str, dict[str, Any]]:
        """Use strict reads during offline migration to distinguish missing and unreadable rows."""
        if not prediction_ids:
            return {}

        id_set = set(prediction_ids)
        result: dict[str, dict[str, Any]] = {}

        files = [self._parquet_path(dataset_name)] if dataset_name is not None else sorted(self._arrays_dir.glob("*.parquet"))

        for path in files:
            if not path.exists():
                continue

            # Read with predicate pushdown via Polars for efficiency
            try:
                df = pl.scan_parquet(path).filter(pl.col("prediction_id").is_in(list(id_set))).collect()
            except Exception as exc:
                if strict:
                    raise ValueError(f"Cannot read prediction arrays from {path}") from exc
                logger.warning("Failed to read Parquet file %s", path)
                continue

            if df.is_empty():
                continue

            if strict:
                # Match compaction. Appends replace an ID and SQLite already
                # identifies the live rows, even with a pending stale tombstone.
                df = df.unique(subset=["prediction_id"], keep="last", maintain_order=True)

            for row in df.iter_rows(named=True):
                pid = row["prediction_id"]
                if strict and row.get("dataset_name") != dataset_name:
                    raise ValueError(f"Unexpected dataset for prediction {pid!r}, expected {dataset_name!r}")
                arrays: dict[str, Any] = {}

                for field in ("y_true", "y_pred"):
                    arrays[field] = decode_target_array(row, field)

                for field in ("y_proba", "weights", "X", "spectra"):
                    val = row.get(field)
                    values = np.array(val, dtype=np.float64) if val is not None else None
                    shape = row.get(f"{field}_shape") if field != "weights" else None
                    if strict and shape is not None:
                        try:
                            if values is None or not isinstance(shape, list) or not shape or any(type(d) is not int or d < 0 for d in shape):
                                raise ValueError("Expected data with explicit array dimensions")
                            values = values.reshape(shape)
                        except ValueError as exc:
                            raise ValueError(f"Invalid {field}_shape for prediction {pid!r}") from exc
                    elif values is not None and shape is not None and len(shape) > 1:
                        with contextlib.suppress(ValueError):
                            values = values.reshape(shape)
                    arrays[field] = values

                val = row.get("sample_indices")
                if val is not None:
                    arrays["sample_indices"] = np.array(val, dtype=np.int32)
                else:
                    arrays["sample_indices"] = None

                for field in ("sample_metadata", "result_metadata"):
                    arrays[field] = _read_metadata(row, field, strict=strict)

                result[pid] = arrays
                id_set.discard(pid)

            if not id_set:
                break

        return result

    def load_single(
        self,
        prediction_id: str,
        dataset_name: str | None = None,
    ) -> dict[str, Any] | None:
        """Load arrays for one prediction.

        Args:
            prediction_id: Prediction ID to load.
            dataset_name: If given, reads only that dataset's file.

        Returns:
            Dict with array fields, or ``None`` if not found.
        """
        batch = self.load_batch([prediction_id], dataset_name=dataset_name)
        return batch.get(prediction_id)

    def load_dataset(self, dataset_name: str) -> pl.DataFrame:
        """Load the full Parquet file for a dataset.

        Returns all columns (arrays + metadata).  This is the
        'portable read' — the returned DataFrame is self-describing.

        Args:
            dataset_name: Name of the dataset.

        Returns:
            A Polars DataFrame with all rows and columns.

        Raises:
            FileNotFoundError: If no Parquet file exists for this dataset.
        """
        path = self._parquet_path(dataset_name)
        if not path.exists():
            raise FileNotFoundError(f"No Parquet file for dataset '{dataset_name}': {path}")
        return pl.read_parquet(path)

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------

    @_locked
    def delete_batch(
        self,
        prediction_ids: set[str],
        dataset_name: str | None = None,
    ) -> int:
        """Mark prediction_ids as deleted (tombstone).

        Physical removal happens during :meth:`compact`.

        Args:
            prediction_ids: Set of prediction IDs to mark as deleted.
            dataset_name: Optional dataset filter.

        Returns:
            Number of IDs marked for deletion.
        """
        if not prediction_ids:
            return 0

        from datetime import UTC, datetime

        tombstones = self._read_tombstones()
        ts = datetime.now(UTC).isoformat()
        count = 0
        for pid in prediction_ids:
            if pid not in tombstones:
                tombstones[pid] = ts
                count += 1
        self._write_tombstones(tombstones)
        return count

    @_locked
    def delete_dataset(self, dataset_name: str) -> bool:
        """Delete the entire Parquet file for a dataset.

        Args:
            dataset_name: Name of the dataset to delete.

        Returns:
            ``True`` if the file existed and was deleted.
        """
        path = self._parquet_path(dataset_name)
        if path.exists():
            path.unlink()
            return True
        return False

    # ------------------------------------------------------------------
    # Maintenance
    # ------------------------------------------------------------------

    def pending_tombstone_count(self) -> int:
        """Number of deletes pending physical removal.

        Cheap (single small JSON read, no Parquet access) — used to gate the
        startup reconciliation and the auto-compaction in ``WorkspaceStore``.
        """
        return len(self._read_tombstones())

    def has_pending_tombstones(self) -> bool:
        """Return True when deletes are pending physical removal."""
        return self.pending_tombstone_count() > 0

    @_locked
    def compact(self, dataset_name: str | None = None, live_ids: set[str] | None = None) -> dict[str, dict[str, Any]]:
        """Rewrite Parquet file(s): apply tombstones, deduplicate, re-sort.

        Args:
            dataset_name: If given, compact only that dataset's file.
                If ``None``, compact all datasets.
            live_ids: Prediction IDs that are LIVE in committed SQLite metadata.
                When given, a tombstoned id that is still live is NEVER removed —
                its stale tombstone is dropped instead. Stale tombstones arise from
                a crash or rollback between a SQLite write and the matching
                tombstone write (e.g. the ``save_prediction`` upsert window).
                When ``None``, tombstones are applied as-is; callers with access to
                the SQLite metadata should prefer ``WorkspaceStore.compact_arrays``,
                which also snapshots the live ids under the process lock.

        Returns:
            Stats per dataset::

                {dataset: {rows_before, rows_after, rows_removed,
                           bytes_before, bytes_after}}
        """
        return self._compact_unlocked(dataset_name, live_ids)

    def _compact_unlocked(self, dataset_name: str | None = None, live_ids: set[str] | None = None) -> dict[str, dict[str, Any]]:
        """:meth:`compact` body. The caller MUST hold :meth:`_process_lock` — either
        via the decorated :meth:`compact`, or explicitly like
        ``WorkspaceStore.compact_arrays``, which takes the lock BEFORE snapshotting
        the live SQLite ids so a concurrent delete-then-tombstone cannot make a
        fresh tombstone look stale (it would be cleared and the arrays leaked)."""
        tombstones = self._read_tombstones()
        tombstone_ids = set(tombstones.keys())
        stale_ids: set[str] = set()
        if live_ids is not None and tombstone_ids:
            stale_ids = tombstone_ids & live_ids
            if stale_ids:
                logger.warning(
                    "compact: ignoring %d stale tombstone(s) referencing live predictions; dropping the tombstone(s) and keeping the arrays.",
                    len(stale_ids),
                )
            tombstone_ids -= live_ids
        applied_ids: set[str] = set()
        stats: dict[str, dict[str, Any]] = {}

        files = [self._parquet_path(dataset_name)] if dataset_name else sorted(self._arrays_dir.glob("*.parquet"))

        for path in files:
            if not path.exists():
                continue

            ds_name = path.stem
            bytes_before = path.stat().st_size

            df = pl.read_parquet(path)
            rows_before = len(df)

            # Remove tombstoned rows and track which were actually applied
            if tombstone_ids:
                file_ids = set(df["prediction_id"].to_list())
                removed_here = tombstone_ids & file_ids
                applied_ids.update(removed_here)
                if removed_here:
                    df = df.filter(~pl.col("prediction_id").is_in(list(tombstone_ids)))

            # Deduplicate by prediction_id (keep last occurrence)
            df = df.unique(subset=["prediction_id"], keep="last")

            # Sort by partition, fold_id for better compression
            df = df.sort(["partition", "fold_id", "prediction_id"])

            rows_after = len(df)

            if rows_after == 0:
                path.unlink()
                stats[ds_name] = {
                    "rows_before": rows_before,
                    "rows_after": 0,
                    "rows_removed": rows_before,
                    "bytes_before": bytes_before,
                    "bytes_after": 0,
                }
            else:
                self._atomic_write_parquet(df.to_arrow(), path)
                bytes_after = path.stat().st_size
                stats[ds_name] = {
                    "rows_before": rows_before,
                    "rows_after": rows_after,
                    "rows_removed": rows_before - rows_after,
                    "bytes_before": bytes_before,
                    "bytes_after": bytes_after,
                }

        # Clear tombstones that were applied to files, plus stale tombstones for
        # live predictions (they must never be allowed to remove a live row's arrays).
        cleared_ids = applied_ids | stale_ids
        if cleared_ids:
            remaining = {k: v for k, v in tombstones.items() if k not in cleared_ids}
            self._write_tombstones(remaining)

        return stats

    def stats(self) -> dict[str, Any]:
        """Return storage stats.

        Returns:
            ``{total_files, total_rows, total_bytes,
               datasets: {name: {rows, bytes}}}``
        """
        datasets: dict[str, dict[str, int]] = {}
        total_files = 0
        total_rows = 0
        total_bytes = 0

        for path in sorted(self._arrays_dir.glob("*.parquet")):
            total_files += 1
            file_bytes = path.stat().st_size
            total_bytes += file_bytes

            try:
                metadata = pq.read_metadata(path)
                rows = metadata.num_rows
            except Exception:
                rows = 0

            total_rows += rows
            datasets[path.stem] = {"rows": rows, "bytes": file_bytes}

        return {
            "total_files": total_files,
            "total_rows": total_rows,
            "total_bytes": total_bytes,
            "datasets": datasets,
        }

    def integrity_check(
        self,
        expected_ids: set[str] | None = None,
    ) -> dict[str, Any]:
        """Check Parquet health.

        Args:
            expected_ids: If given, cross-check against these prediction IDs.

        Returns:
            ``{orphan_ids: [...], missing_ids: [...], corrupt_files: [...]}``
        """
        corrupt_files: list[str] = []
        all_parquet_ids: set[str] = set()

        for path in sorted(self._arrays_dir.glob("*.parquet")):
            try:
                df = pl.read_parquet(path, columns=["prediction_id"])
                ids = set(df["prediction_id"].to_list())
                all_parquet_ids.update(ids)
            except Exception:
                corrupt_files.append(str(path))

        orphan_ids: list[str] = []
        missing_ids: list[str] = []

        if expected_ids is not None:
            orphan_ids = sorted(all_parquet_ids - expected_ids)
            missing_ids = sorted(expected_ids - all_parquet_ids)

        return {
            "orphan_ids": orphan_ids,
            "missing_ids": missing_ids,
            "corrupt_files": corrupt_files,
        }

    def list_datasets(self) -> list[str]:
        """Return dataset names that have Parquet files."""
        return sorted(p.stem for p in self._arrays_dir.glob("*.parquet"))
