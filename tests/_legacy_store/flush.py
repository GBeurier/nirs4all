"""``Predictions.flush`` of nirs4all 1.10.0, as a function over an in-memory table."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from nirs4all.data.predictions import Predictions

from .workspace_store import WorkspaceStore


def flush(
    predictions: Predictions,
    store: WorkspaceStore,
    *,
    pipeline_id: str,
    chain_id_resolver: Callable[[dict[str, Any]], str],
    fold_id_override: str | None = None,
    refit_context_override: str | None = None,
) -> None:
    """Persist buffered predictions: metadata in SQLite, arrays in Parquet.

    Args:
        predictions: Table filled by the private engine.
        store: Private 1.10.0 store of the run.
        pipeline_id: Pipeline that owns the rows.
        chain_id_resolver: Maps each buffered row to its chain ID.
        fold_id_override: Fold ID applied to every row (refit persistence).
        refit_context_override: Refit context applied to every row.
    """
    if not predictions._buffer:  # noqa: SLF001
        return

    # Accumulate array records for batch Parquet write
    array_records: list[dict] = []

    # One transaction covers the row-by-row SQLite writes AND the Parquet batch:
    # a crash anywhere before COMMIT rolls the metadata back, so at worst the
    # Parquet write leaves orphan arrays (harmless: reads resolve through
    # SQLite) — never committed rows without arrays. Joins the orchestrator's
    # enclosing transaction when one is open.
    with store.transaction():
        for row in predictions._buffer:  # noqa: SLF001
            resolved_chain_id = chain_id_resolver(row)

            # Write chain_id back into the buffer row for downstream lookups
            row["chain_id"] = resolved_chain_id

            fold_id = fold_id_override if fold_id_override is not None else row["fold_id"]
            refit_context = refit_context_override if refit_context_override is not None else row.get("refit_context")

            pred_id = store.save_prediction(
                pipeline_id=pipeline_id,
                chain_id=resolved_chain_id,
                dataset_name=row["dataset_name"],
                model_name=row["model_name"],
                model_class=row["model_classname"],
                fold_id=str(fold_id),
                partition=row["partition"],
                val_score=row.get("val_score"),
                test_score=row.get("test_score"),
                train_score=row.get("train_score"),
                metric=row["metric"],
                task_type=row["task_type"],
                n_samples=row["n_samples"],
                n_features=row["n_features"],
                scores=row.get("scores", {}),
                best_params=row.get("best_params", {}),
                branch_id=row.get("branch_id"),
                branch_name=row.get("branch_name") or None,
                exclusion_count=row.get("exclusion_count") or 0,
                exclusion_rate=row.get("exclusion_rate") or 0.0,
                preprocessings=row.get("preprocessings", ""),
                prediction_id=row.get("id"),
                refit_context=refit_context,
            )

            # Accumulate arrays for batch write
            y_true = row.get("y_true")
            y_pred = row.get("y_pred")
            y_proba = row.get("y_proba")
            X = row.get("X")
            spectra = row.get("spectra")
            sample_indices = row.get("sample_indices")
            weights = row.get("weights")
            result_metadata = row.get("result_metadata")

            has_y_true = y_true is not None and (isinstance(y_true, np.ndarray) and y_true.size > 0)
            has_y_pred = y_pred is not None and (isinstance(y_pred, np.ndarray) and y_pred.size > 0)
            has_X = X is not None and isinstance(X, np.ndarray) and X.size > 0
            has_spectra = spectra is not None and isinstance(spectra, np.ndarray) and spectra.size > 0
            has_sample_indices = sample_indices is not None and len(sample_indices) > 0
            has_weights = weights is not None and len(weights) > 0

            if has_y_true or has_y_pred or has_X or has_spectra:
                array_records.append(
                    {
                        "prediction_id": pred_id,
                        "dataset_name": row["dataset_name"],
                        "model_name": row["model_name"],
                        "fold_id": str(fold_id),
                        "partition": row["partition"],
                        "metric": row["metric"],
                        "val_score": row.get("val_score"),
                        "task_type": row["task_type"],
                        "y_true": y_true if has_y_true else None,
                        "y_pred": y_pred if has_y_pred else None,
                        "y_proba": y_proba if (y_proba is not None and isinstance(y_proba, np.ndarray) and y_proba.size > 0) else None,
                        "X": X if has_X else None,
                        "spectra": spectra if has_spectra else None,
                        "sample_indices": np.array(sample_indices, dtype=np.int64) if has_sample_indices else None,
                        "weights": np.array(weights, dtype=np.float64) if has_weights else None,
                        "sample_metadata": row.get("metadata") or None,
                        "result_metadata": result_metadata if isinstance(result_metadata, dict) and result_metadata else None,
                    }
                )

        # Batch write all arrays to Parquet (one write per dataset)
        if array_records:
            store.array_store.save_batch(array_records)
