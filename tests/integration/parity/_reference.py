"""The rows of a reference file, with the names that `tests._core_reads.lines` gives."""

from __future__ import annotations

from typing import Any

_FIELDS = {"model_name": "name", "sample_indices": "positions", "y_pred": "predicted"}
_FOLDS = {"avg": "average", "w_avg": "weighted_average", "final": "refit"}


def reference_lines(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each row with ``partition``, ``fold``, ``score``, and the ``name``, ``positions`` and ``predicted`` that the file has."""
    found = []
    for row in rows:
        fold, partition = row.get("fold_id", row.get("fold")), row["partition"]
        name = f"fold{fold}" if fold.isdigit() else "folds" if (fold, partition) == ("avg", "val") else _FOLDS[fold]
        found.append({"partition": "cv" if partition == "val" else partition, "fold": name, "score": row.get(f"{partition}_score")}
                     | {new: row[old] for old, new in _FIELDS.items() if old in row})
    return found
