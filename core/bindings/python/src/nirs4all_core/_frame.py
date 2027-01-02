"""The tables that cross between Python and Core as one block of bytes, and not as text."""

from __future__ import annotations

import json
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib.util import find_spec
from typing import Any

import numpy as np

_MARK = b"N4F1"
_TYPES = {"f64": "<f8", "int": "<f8", "bool": "u1", "text": "<u4"}
#: An empty cell in a column of texts, and in a column of booleans.
_NO_TEXT, _NO_FLAG = 2**32 - 1, 255


@dataclass(frozen=True)
class Table:
    """The columns of one table by their names, with what its reader must know."""

    name: str
    rows: int
    columns: dict[str, np.ndarray]
    notes: list[str]


@dataclass(frozen=True)
class Answer:
    """The answer to a question: a record, a text, tables and the contents of files."""

    record: Any
    text: str | None
    tables: list[Table]
    files: list[bytes]


def read_frame(block: bytes) -> Answer:
    """Read an answer of Core. The columns of numbers are views of `block`."""
    data = 8 + int.from_bytes(block[4:8], "little")
    header = json.loads(block[8:data])
    tables = [
        Table(table["name"], table["rows"], {column["name"]: _cells(block, data, column, table["rows"]) for column in table["columns"]}, table.get("notes", []))
        for table in header.get("tables", [])
    ]
    files = [block[data + file["at"] : data + file["at"] + file["size"]] for file in header.get("files", [])]
    return Answer(header.get("record"), header.get("text"), tables, files)


def _cells(block: bytes, data: int, column: Mapping[str, Any], rows: int) -> np.ndarray:
    kind = column["type"]
    cells = np.frombuffer(block, dtype=_TYPES[kind], count=rows, offset=data + column["at"])
    if kind == "text":
        values = np.array([*column["values"], None], dtype=object)
        return values[np.minimum(cells, len(values) - 1)]
    if kind == "bool":
        return cells == 1 if not (cells == _NO_FLAG).any() else np.array([None if cell == _NO_FLAG else bool(cell) for cell in cells], dtype=object)
    return cells.astype(np.int64) if kind == "int" and not np.isnan(cells).any() else cells


def write_frame(columns: Mapping[str, Any] | None, record: Any = None, name: str = "predictions") -> bytes:
    """Write one table for Core, or a record alone. None and NaN are empty cells."""
    described: list[dict[str, Any]] = []
    blocks: list[bytes] = []
    at, rows = 0, 0
    for title, values in (columns or {}).items():
        own, block = _column(values)
        rows = len(block) // np.dtype(_TYPES[own["type"]]).itemsize
        described.append({"name": title, **own, "at": at, "size": len(block)})
        blocks.append(block + bytes(-len(block) % 8))
        at += len(blocks[-1])
    lengths = {column["size"] // np.dtype(_TYPES[column["type"]]).itemsize for column in described}
    if len(lengths) > 1:
        raise ValueError(f"The columns have different lengths: {', '.join(map(str, sorted(lengths)))} rows.")
    tables = [] if columns is None else [{"name": name, "rows": rows, "columns": described}]
    header = json.dumps({"record": record, "tables": tables}).encode()
    header += b" " * (-len(header) % 8)
    return _MARK + len(header).to_bytes(4, "little") + header + b"".join(blocks)


def _column(values: Any) -> tuple[dict[str, Any], bytes]:
    cells = np.asarray(values)
    if cells.ndim == 0:
        raise ValueError(f"A column must be a list with one value for each row, and not `{values}`.")
    if cells.dtype.kind in "iuf":
        return {"type": "f64"}, cells.astype("<f8").tobytes()
    if cells.dtype.kind == "b":
        return {"type": "bool"}, cells.astype("u1").tobytes()
    listed = cells.tolist()
    known = [cell for cell in listed if not _is_empty(cell)]
    if known and all(isinstance(cell, (int, float)) and not isinstance(cell, bool) for cell in known):
        return {"type": "f64"}, np.array([np.nan if _is_empty(cell) else cell for cell in listed], dtype="<f8").tobytes()
    places: dict[str, int] = {}
    codes = [_NO_TEXT if _is_empty(cell) else places.setdefault(str(cell), len(places)) for cell in listed]
    return {"type": "text", "values": list(places)}, np.array(codes, dtype="<u4").tobytes()


def _is_empty(cell: Any) -> bool:
    return cell is None or cell != cell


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
    from nirs4all_io.targets import unmasked

    if hasattr(values, "columns"):
        names = column_names(values) or names
    cells = np.asarray(unmasked(values))
    if cells.ndim > 2:
        raise ValueError(f"`{word}` has {cells.ndim} dimensions: give one column for each target.")
    cells = cells.reshape(len(cells), -1)
    if names is None:
        names = None if cells.shape[1] == 1 else [f"y{at}" for at in range(cells.shape[1])]
    if names is None:
        return {word: cells[:, 0]}
    if len(names) != cells.shape[1]:
        raise ValueError(f"There are {len(names)} names for the {cells.shape[1]} columns of `{word}`.")
    return {f"{word}.{name}": cells[:, at] for at, name in enumerate(names)}
