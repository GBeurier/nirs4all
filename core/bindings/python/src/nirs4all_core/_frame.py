"""The tables and the rows that cross between Python and Core as bytes, and not as text."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from importlib.util import find_spec
from typing import Any

import numpy as np
from nirs4all_io.frame import Answer, Lent, Table, lent_array, read_frame, write_frame

__all__ = ["Answer", "NewRows", "Table", "as_table", "placed", "read_frame", "shown", "target_columns", "write_frame"]


class NewRows:
    """Rows without a dataset for a fitted model: their numbers, and their names and metadata when they have some."""

    def __init__(self, x: Any, sample_ids: Any = None, metadata: Mapping[str, Sequence[Any]] | None = None) -> None:
        matrix = lent_array(x)
        columns = {f"metadata.{name}": cells for name, cells in (metadata or {}).items()}
        for title, cells in {"sample_ids": sample_ids, **(metadata or {})}.items():
            if cells is not None and len(cells) != len(matrix):
                raise ValueError(f"`{title}` has {len(cells)} values for {len(matrix)} rows.")
        if sample_ids is not None:
            columns["row.name"] = [str(name) for name in sample_ids]
        #: A frame, and the numbers, which are not copied.
        self.lent = Lent(write_frame(columns or None, {}, "rows", arrays={"x": matrix}, lent=True), [matrix])


def placed(record: Any, answer: Answer) -> Any:
    """A record of Core with its matrices and its names, which are beside it in the frame."""
    if isinstance(record, list):
        return [placed(one, answer) for one in record]
    if not isinstance(record, dict):
        return record
    if record.keys() == {"array"}:
        return answer.arrays[record["array"]]
    if record.keys() == {"column"}:
        return answer.cells(record["column"])
    return {name: placed(value, answer) for name, value in record.items()}


def shown(table: Table) -> Any:
    """A table for the user: of pandas when it is installed, else its columns by name. Its notes are a warning."""
    if table.notes:
        warnings.warn("\n".join(table.notes), UserWarning, stacklevel=4)
    return as_table(table.columns)


def as_table(columns: Mapping[str, Any]) -> Any:
    """These columns as a table of pandas, or as they are."""
    if find_spec("pandas") is None:
        return dict(columns)
    import pandas as pd

    return pd.DataFrame(dict(columns))


def target_columns(word: str, values: Any, names: Sequence[str] | None = None) -> dict[str, Any]:
    """The columns `word` of some targets: one array, or one column for each target. A table has its own names, and `names` are those of a matrix."""
    from nirs4all_io import column_names
    from nirs4all_io.targets import target_cells, unmasked

    if hasattr(values, "columns"):
        counted = [str(name) for name in values.columns]  # The columns 0 and 1 of pandas are names when the targets have these.
        names = column_names(values) or (counted if names and set(counted) == set(names) else names)
    cells = np.asarray(unmasked(values))
    if cells.ndim > 2:
        raise ValueError(f"`{word}` has {cells.ndim} dimensions: give one column for each target.")
    cells = cells[:, None] if cells.ndim == 1 else cells
    if cells.dtype.kind in "SUO" and any(isinstance(cell, (str, bytes)) for cell in cells.flat):
        # The names of classes as in a dataset: the text `nan` is a missing value.
        cells = target_cells(cells)
    if names is None:
        names = None if cells.shape[1] == 1 else [f"y{at}" for at in range(cells.shape[1])]
    if names is None:
        return {word: cells[:, 0]}
    if len(names) != cells.shape[1]:
        raise ValueError(f"There are {len(names)} names for the {cells.shape[1]} columns of `{word}`.")
    return {f"{word}.{name}": cells[:, at] for at, name in enumerate(names)}
