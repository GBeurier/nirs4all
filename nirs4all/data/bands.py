"""Match the spectral bands of data that a model reads by column position.

Two files can hold the same number of columns and other bands: they come from other
instruments, list the bands in another order, or lost different bands to
``na_policy="remove_feature"``. The count alone does not show it. This module keeps
the band names of each source and compares them.

Loading and prediction follow one rule, that of nirs4all-io. The same bands in another
order are put in the order of the training data. Other bands are refused. Data without
band names on one side is matched by position.
"""

import math
import re
import warnings
from bisect import bisect_left
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, TypeAlias

import numpy as np
import pandas as pd

from nirs4all.data._features.feature_constants import AssumedUnit
from nirs4all.data.loaders.base import HEADER_IS_DATA

# One source, as JSON values: ``names`` of the kept columns, whether they come from the
# data (``named``), their declared ``unit``, the original ``width`` and the ``removed``
# columns as ``[position, name]``.
SourceBands: TypeAlias = dict[str, Any]

# The bands of a prediction matrix whose caller has already taken it out of its dataset.
_MATRIX_BANDS: ContextVar[list[SourceBands] | None] = ContextVar("nirs4all_matrix_bands", default=None)
# The bands of the frozen preprocessing that a transfer applies, in a one-item tuple: models
# saved before nirs4all 1.11 have ``None``.
_FROZEN_BANDS: ContextVar[tuple[list[SourceBands] | None] | None] = ContextVar("nirs4all_frozen_bands", default=None)

# A band name read as a number: its value, and how many decimals it is written with. A value
# converted from another unit has no such number.
_Number: TypeAlias = tuple[float, int | None]
# The names of two sources read as numbers of one unit, and the smallest distance between two bands.
_Reading: TypeAlias = tuple[list[_Number | None], list[_Number | None], float]

# What pandas reads from an empty cell of the header row.
_MISSING = re.compile(r"|nan|Unnamed: \d+")

_ADVICE = "Remove the same bands from every file, or use another na_policy, for example 'remove_sample' or 'replace'."
_NO_HEADER = "If a file has no row of band names, declare has_header: false for it."


def _made_up(names: Sequence[str]) -> bool:
    """Whether these are the names that a loader gives to columns without a header."""
    return all(name in (f"feature_{position}", str(position)) for position, name in enumerate(names))


def _first_sample(features: pd.DataFrame) -> bool:
    """Whether the column names are a sample: each name is a number near the values of its own column."""
    row = [_number(str(name)) for name in features.columns]
    if not len(features) or any(value is None for value in row):
        return False
    cells = features.apply(pd.to_numeric, errors="coerce")
    low, high = cells.min().to_numpy(dtype=float), cells.max().to_numpy(dtype=float)
    first = np.array(row, dtype=float)
    return bool(np.mean((first >= low - (high - low)) & (first <= high + (high - low))) > 0.9)


def loaded_bands(columns: Sequence[str], report: dict[str, Any], unit: Any, table: pd.DataFrame, dropped: Sequence[str] = ()) -> SourceBands:
    """Describe a feature table after its missing-value policy.

    Args:
        columns: Column names after the policy.
        report: The report of the loader. A first row that it takes for a sample names no bands.
        unit: Header unit of the table.
        table: The feature table itself, without the targets.
        dropped: Columns that are targets and not features.
    """
    names = [str(name) for name in columns]
    removed = {position: str(name) for position, name in (report.get("na_handling") or {}).get("removed_columns", ())}
    for position in sorted(removed):
        names.insert(position, removed[position])
    features = [(position, name) for position, name in enumerate(names) if name not in dropped]
    return {
        "names": [name for position, name in features if position not in removed],
        "named": not _made_up(names) and HEADER_IS_DATA not in report.get("warnings", ()) and not _first_sample(table),
        "unit": None if isinstance(unit, AssumedUnit) else str(unit),
        "width": len(features),
        "removed": [[index, name] for index, (position, name) in enumerate(features) if position in removed],
    }


def dataset_bands(dataset: Any) -> list[SourceBands] | None:
    """Describe the sources of a loaded dataset, or return ``None`` for raw multimodal data."""
    from nirs4all.data.multimodal import MultimodalSpectroDataset

    if isinstance(dataset, MultimodalSpectroDataset) or not dataset.n_sources:
        return None
    widths = dataset.num_features
    sources = []
    for source, width in enumerate([widths] if isinstance(widths, int) else widths):
        headers = dataset.headers(source)
        names = [str(name) for name in headers] if headers is not None and len(headers) == width else [f"feature_{index}" for index in range(width)]
        # A file loader records the unit that it assumes. Only a declared one can convert names.
        declared = dataset.header_unit_recorded(source) and not dataset._features.sources[source]._header_mgr.header_unit_assumed
        bands = {
            "names": names, "named": not _made_up(names), "width": width, "removed": [],
            "unit": str(dataset.header_unit(source)) if declared else None,
        }
        loaded = dataset._removed_bands
        if loaded is not None and len(loaded) == dataset.n_sources and len(loaded[source]["names"]) == width:
            bands.update({key: loaded[source][key] for key in ("named", "width", "removed")})
        sources.append(bands)
    return sources


def _joined(sources: list[SourceBands]) -> SourceBands:
    """Describe the sources as the one matrix that holds them side by side."""
    removed, width = [], 0
    for source in sources:
        removed += [[width + position, name] for position, name in source["removed"]]
        width += source["width"]
    units = {source["unit"] for source in sources}
    return {
        "names": [name for source in sources for name in source["names"]], "named": all(source["named"] for source in sources),
        "unit": units.pop() if len(units) == 1 else None, "width": width, "removed": removed,
    }


def _kept_positions(bands: SourceBands) -> list[int]:
    removed = {position for position, _ in bands["removed"]}
    return [position for position in range(bands["width"]) if position not in removed]


def _matched_sources(training: list[SourceBands], new: list[SourceBands], source: int | None) -> list[tuple[int, SourceBands, SourceBands, int]]:
    """Pair what the model was trained on with what it reads: every source, or only ``source``.

    A model of one source reads a matrix of its own width, or its columns out of all sources.
    Each pair ends with the first column of the new part, when the new sources stand side by side.
    """
    widths, new_widths = ([len(bands["names"]) for bands in sources] for sources in (training, new))
    if source is not None and sum(new_widths) == widths[source]:
        return [(source, training[source], _joined(new), 0)]
    if widths == new_widths or (len(widths) == len(new_widths) and sum(widths) != sum(new_widths)):
        starts = [sum(new_widths[:index]) for index in range(len(new))]
        return [pair for pair in zip(range(len(training)), training, new, starts, strict=True) if source in (None, pair[0])]
    everything, matrix = _joined(training), _joined(new)
    if source is None or sum(widths) != sum(new_widths) or _compare(everything, matrix)[0] == "reordered":
        return [(0, everything, matrix, 0)]
    start = sum(widths[:source])
    end = start + widths[source]
    kept = _kept_positions(matrix)
    if matrix["width"] == everything["width"]:
        lower = sum(bands["width"] for bands in training[:source])
        upper = lower + training[source]["width"]
        if kept[start:end] != [position for position in kept if lower <= position < upper]:
            return [(0, everything, matrix, 0)]
    else:
        lower = kept[start - 1] + 1 if start else 0
        upper = kept[end] if end < len(kept) else matrix["width"]
    part = {
        "names": matrix["names"][start:end], "named": matrix["named"], "unit": matrix["unit"], "width": upper - lower,
        "removed": [[position - lower, name] for position, name in matrix["removed"] if lower <= position < upper],
    }
    return [(source, training[source], part, start)]


def _number(name: str) -> float | None:
    """Read a band name that is a number, as a spectral axis has."""
    try:
        value = float(name)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _labelled(name: str) -> tuple[tuple[str, str], _Number] | None:
    """Read the only number of a name such as ``1000``, ``X1000`` or ``1000 nm``, and the text around it."""
    text = name.strip()
    label, value = ("", ""), _number(text)
    if value is None:
        if not (match := re.fullmatch(r"(\D*?)(\d+(?:[.,]\d+)?)\s*(cm-1|cm\^-1|\D*)", text)):
            return None
        label, text = (match[1].strip().casefold(), match[3].strip().casefold()), match[2].replace(",", ".")
        value = float(text)
    return label, (value, len(text.rstrip("0").partition(".")[2]) if "." in text else 0)


def _axis(names: Sequence[str]) -> list[_Number | None]:
    """Read the names as numbers. Text around a number is ignored if every name has the same."""
    found = [_labelled(name) for name in names]
    if len({item[0] for item in found if item is not None}) > 1:
        found = [None if item is None or item[0] != ("", "") else item for item in found]
    return [None if item is None else item[1] for item in found]


def _converted(axis: list[_Number | None]) -> list[_Number | None]:
    return [(1e7 / item[0], None) if item is not None and item[0] else None for item in axis]


def _smallest_step(axis: list[_Number | None]) -> float:
    values = sorted(item[0] for item in axis if item is not None)
    steps = [right - left for left, right in zip(values, values[1:], strict=False) if right > left]
    return min(steps, default=1e-5 * abs(values[0]) if values else 0.0)


def _readings(first: SourceBands, other: SourceBands, *, convert: bool) -> list[_Reading]:
    """Read both sources as numbers of one unit: as written, or converted between nm and cm-1.

    A conversion gives one reading for each unit, because the names can be rounded in either.
    """
    left, right = _axis(first["names"]), _axis(other["names"])
    pairs = [(left, _converted(right)), (_converted(left), right)] if convert else [(left, right)]
    return [(*pair, min(_smallest_step(axis) for axis in pair)) for pair in pairs]


def _contradictory(first: SourceBands, other: SourceBands) -> bool:
    """Whether one source declares nm and the other cm-1."""
    return {first["unit"], other["unit"]} == {"nm", "cm-1"}


def _same(left: _Number | None, right: _Number | None, step: float, rounded: bool) -> bool:
    """Whether two numbers mean one band, for bands that lie at least ``step`` apart.

    They may differ by a quarter of the step, and by no more than 0.5. With ``rounded``, one of them
    can also be the other one written with fewer decimals.
    """
    if left is None or right is None:
        return False
    distance = abs(left[0] - right[0])
    if distance <= min(step / 4, 0.5):
        return True
    written = [decimals for _, decimals in (left, right) if decimals is not None]
    return rounded and left[1] != right[1] and distance <= step / 2 and distance < 10.0 ** -min(written)


def _differences(first: SourceBands, other: SourceBands, *, convert: bool, exact: bool = False) -> list[int]:
    """The positions whose names mean different bands. Both sources have the same number of columns.

    Args:
        first: One source.
        other: The other source.
        convert: Read the names of one source in nm and those of the other one in cm-1.
        exact: Accept no missing name, no label, no rounding and no other letter case.
    """
    readings = _readings(first, other, convert=convert)
    positions = []
    for index, (left, right) in enumerate(zip(first["names"], other["names"], strict=True)):
        left, right = left.strip(), right.strip()
        numeric = _number(left) is not None and _number(right) is not None
        if left == right and not (convert and numeric):
            continue
        if not exact and (_MISSING.fullmatch(left) or _MISSING.fullmatch(right) or not numeric and left.casefold() == right.casefold()):
            continue
        if (exact and not numeric) or not any(_same(lefts[index], rights[index], step, not exact) for lefts, rights, step in readings):
            positions.append(index)
    return positions


def _order(first: SourceBands, other: SourceBands) -> list[int] | None:
    """The columns of ``other`` in the order of ``first``, or ``None`` if they are not the same bands, each named once."""
    convert = _contradictory(first, other)
    names, other_names = ([name.strip() for name in bands["names"]] for bands in (first, other))
    if not convert and len(set(names)) == len(names) and set(names) == set(other_names):
        found = {name: index for index, name in enumerate(other_names)}
        return [found[name] for name in names]
    left, right, _ = _readings(first, other, convert=convert)[0]
    order = [-1] * len(names)
    numbers, other_numbers = ([(item[0], index) for index, item in enumerate(axis) if item is not None] for axis in (left, right))
    texts, other_texts = ([(name.casefold(), index) for index, (name, item) in enumerate(zip(labels, axis, strict=True)) if item is None] for labels, axis in ((names, left), (other_names, right)))
    for pairs, other_pairs in ((numbers, other_numbers), (texts, other_texts)):
        if len(pairs) != len(other_pairs) or any(len({value for value, _ in side}) != len(side) for side in (pairs, other_pairs)):
            return None
        for (_, index), (_, other_index) in zip(sorted(pairs), sorted(other_pairs), strict=True):
            order[index] = other_index
    moved = {**other, "names": [other["names"][index] for index in order]}
    return None if _differences(first, moved, convert=convert) else order


def _only_count(first: SourceBands, other: SourceBands) -> bool:
    """Whether one side numbers its columns from 0 or 1, as ``V1``, ``V2``, and so names no bands of the other side."""
    def counts(bands: SourceBands) -> bool:
        names = list(bands["names"])
        for position, name in bands["removed"]:
            names.insert(position, name)
        found = [re.fullmatch(r"(\D*)(\d+)", name.strip()) for name in names]
        numbers = [int(match[2]) - position for position, match in enumerate(found) if match]
        return len(numbers) == len(names) and len({match[1] for match in found if match}) == 1 and len(set(numbers)) == 1 and numbers[0] in (0, 1)

    if not (counts(first) or counts(other)):
        return False
    # "V1", "V2", "V4" and "V1", "V2", "V3" count the same columns. The numbers 1, 2, 3 can also be part of an axis.
    return not any(_number(name) is None for name in set(first["names"]) & set(other["names"]))


def _compare(first: SourceBands, other: SourceBands) -> tuple[str | None, list[int]]:
    """Compare the columns of two sources.

    Returns:
        ``None`` if they match or if nothing speaks against it; ``"reordered"`` if they are the same
        bands in another order, with the columns of ``other`` in the order of ``first``; ``"different"``
        if they are other bands, with the positions that differ; ``"unknown"`` if a missing-value
        policy removed bands and one side has no band names; ``"renamed"`` if the names are written
        differently, with their positions.
    """
    policy = bool(first["removed"] or other["removed"])
    if len(first["names"]) != len(other["names"]):
        return ("different" if policy else None), []
    renamed: list[int] = []
    if first["named"] and other["named"]:
        convert = _contradictory(first, other)
        renamed = _differences(first, other, convert=convert, exact=True)
        if not renamed:
            return None, []
        order = _order(first, other)
        if order is not None and order != sorted(order):
            return "reordered", order
        if not _only_count(first, other):
            # Names that agree at every position are the same bands, whatever units are declared or missing.
            for choice in (False, True) if first["unit"] != other["unit"] or first["unit"] is None else (False,):
                if not _differences(first, other, convert=choice):
                    return "renamed", renamed
            return "different", _differences(first, other, convert=convert)
    left, right = _kept_positions(first), _kept_positions(other)
    if policy and first["width"] != other["width"]:
        return "unknown", []
    if policy and left != right:
        return "different", [index for index, pair in enumerate(zip(left, right, strict=True)) if pair[0] != pair[1]]
    return ("renamed", renamed) if renamed else (None, [])


def _shown(names: Sequence[str]) -> str:
    return ", ".join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else "") if names else "none"


def _band(bands: SourceBands, index: int, other: SourceBands) -> str:
    """Name a column, with its unit if the two sources declare different ones."""
    unit = f" {bands['unit']}" if {bands["unit"], other["unit"]} == {"nm", "cm-1"} else ""
    return f"{bands['names'][index]}{unit}"


def _name_pairs(first: SourceBands, other: SourceBands, positions: list[int]) -> str:
    pairs = [f"{_band(first, index, other)} / {_band(other, index, first)}" for index in positions[:5]]
    return f"{len(positions)} of {len(first['names'])} columns: {', '.join(pairs)}{f' and {len(positions) - 5} more' if len(positions) > 5 else ''}."


def _only_in(first: SourceBands, other: SourceBands) -> list[str]:
    """Name the bands of ``first`` that ``other`` does not hold."""
    texts = {name.strip().casefold() for name in other["names"]}
    convert = _contradictory(first, other)
    readings = [(left, sorted((item for item in right if item is not None), key=lambda item: item[0]), step) for left, right, step in _readings(first, other, convert=convert)]

    def held(index: int, name: str) -> bool:
        if name.strip().casefold() in texts and not (convert and _number(name) is not None):
            return True
        for left, axis, step in readings:
            if (number := left[index]) is not None:
                near = bisect_left(axis, number[0], key=lambda item: item[0])
                if any(_same(number, item, step, True) for item in axis[max(near - 1, 0):near + 1]):
                    return True
        return False

    return [name for index, name in enumerate(first["names"]) if not held(index, name)]


def _removals(first_label: str, first: SourceBands, other_label: str, other: SourceBands) -> str:
    lost = [f"{label}: {_shown([name for _, name in bands['removed']])}" for label, bands in ((first_label, first), (other_label, other))]
    return f"Removed bands, {'; '.join(lost)}."


def _difference_text(first_label: str, first: SourceBands, other_label: str, other: SourceBands, positions: list[int]) -> str:
    """Name what was removed on each side, the first column that holds two bands and the bands of one side only."""
    policy = bool(first["removed"] or other["removed"])
    text = f"{_removals(first_label, first, other_label, other)} " if policy else ""
    if not positions:
        return f"{text}The {first_label} data keeps {len(first['names'])} columns and the {other_label} data {len(other['names'])}."
    index = positions[0]
    text += f"Column {index + 1} is {_band(first, index, other)} in the {first_label} data and {_band(other, index, first)} in the {other_label} data."
    if not (first["named"] and other["named"]):
        return text
    only = [(label, _only_in(*pair)) for label, pair in ((first_label, (first, other)), (other_label, (other, first)))]
    if any(names for _, names in only):
        text += f" Bands of one side only, {'; '.join(f'{label}: {_shown(names)}' for label, names in only)}."
    else:
        text += " A band name that stands twice leaves the order of the columns open."
    return text if policy else f"{text} {_NO_HEADER}"


def partition_orders(partitions: dict[str, list[SourceBands]]) -> dict[str, dict[int, list[int]]]:
    """Compare the bands of all partitions with those of the first one.

    Partitions with another number of sources or columns are left to the loader, which refuses them.

    Returns:
        For each partition, the sources that hold the bands of the first partition in another order,
        with their columns in its order.

    Raises:
        ValueError: If two partitions hold different bands.
    """
    if not partitions:
        return {}
    (first_part, first_sources), *others = partitions.items()
    unnamed, renamed = [], []
    orders: dict[str, dict[int, list[int]]] = {}
    for part, sources in others:
        for source, (first, other) in enumerate(zip(first_sources, sources, strict=False)):
            if len(first["names"]) != len(other["names"]):
                continue
            verdict, positions = _compare(first, other)
            if verdict == "reordered":
                orders.setdefault(part, {})[source] = positions
            if verdict == "different":
                policy = first["removed"] or other["removed"]
                raise ValueError(
                    f"{'na_policy ' + repr('remove_feature') + ' left' if policy else 'The files name'} different bands in the {first_part} and {part} data of source {source}. "
                    f"{_difference_text(first_part, first, part, other, positions)}{' ' + _ADVICE if policy else ''}"
                )
            if verdict == "unknown":
                unnamed.append(f"Source {source}: {_removals(first_part, first, part, other)}")
            if verdict == "renamed":
                renamed.append(f"Source {source}, {first_part} / {part}, {_name_pairs(first, other, positions)}")
    advice = "Columns are matched by position. Check that each column holds the same band in every partition."
    if unnamed:
        warnings.warn(
            f"nirs4all cannot check the bands, because one partition has no band names. {' '.join(unnamed)} {advice}", UserWarning, stacklevel=4,
        )
    if renamed:
        warnings.warn(f"The column names of the partitions differ. {' '.join(renamed)} {advice}", UserWarning, stacklevel=4)
    return orders


@contextmanager
def matrix_bands(dataset: Any) -> Iterator[None]:
    """Keep the bands of ``dataset`` for a prediction on a matrix taken out of it."""
    token = _MATRIX_BANDS.set(dataset_bands(dataset))
    try:
        yield
    finally:
        _MATRIX_BANDS.reset(token)


@contextmanager
def frozen_bands(training: list[SourceBands] | None) -> Iterator[None]:
    """Check the data of the runs started here against the bands of their frozen preprocessing."""
    token = _FROZEN_BANDS.set((training,))
    try:
        yield
    finally:
        _FROZEN_BANDS.reset(token)


def align_transfer_data(dataset: Any) -> Any:
    """Return training data with its bands in the order of the frozen preprocessing of a transfer, or refuse other bands."""
    frozen = _FROZEN_BANDS.get()
    return dataset if frozen is None else align_new_data(frozen[0], dataset)


def source_read(manifest: dict[str, Any], output: str | None = None) -> int | None:
    """The only source that an archived model or its named ``output`` reads, or ``None`` if it reads all of them."""
    entry = manifest.get("dagml_selected_source")
    if entry is None and output is not None:
        topology = manifest.get("dagml_independent_output_topology") or {}
        outputs = [*topology.get("outputs", ()), *topology.get("ranked_outputs", ())]
        entry = next((item for item in outputs if item.get("output_binding_id") == output), None)
    return None if entry is None else entry.get("source_index", entry.get("index"))


def align_new_data(training: list[SourceBands] | None, dataset: Any, source: int | None = None) -> Any:
    """Return new data with its bands in the order of the training data, or refuse other bands.

    Args:
        training: The ``training_bands`` stored with the model. Models saved before
            nirs4all 1.11 have none.
        dataset: The loaded data that the model reads. It is not changed.
        source: The only training source that the model reads (see :func:`source_read`).

    Returns:
        ``dataset``, or a copy of it if its columns had to move.

    Raises:
        ValueError: If the new data holds other bands than the model.
    """
    new = _MATRIX_BANDS.get() or dataset_bands(dataset)
    if new is None:
        return dataset
    if training is None:
        if lost := [name for bands in new for _, name in bands["removed"]]:
            warnings.warn(
                f"na_policy 'remove_feature' removed bands from the new data ({_shown(lost)}). The bands of the training data are not recorded, so nirs4all cannot "
                "check that the remaining columns are those of the training data. Columns are matched by position.",
                UserWarning, stacklevel=3,
            )
        return dataset
    renamed = []
    columns = list(range(sum(len(bands["names"]) for bands in new)))
    for index, first, other, start in _matched_sources(training, new, source):
        verdict, positions = _compare(first, other)
        if verdict == "reordered":
            columns[start:start + len(positions)] = [start + position for position in positions]
        if verdict == "different":
            raise ValueError(
                f"The new data does not hold the bands of the model in source {index}. {_difference_text('training', first, 'new', other, positions)} "
                "The new data must hold exactly the bands that the model was trained on."
            )
        if verdict == "unknown":
            warnings.warn(
                f"nirs4all cannot check the bands of source {index}, because the training data or the new data has no band names. "
                f"{_removals('training', first, 'new', other)} "
                "Columns are matched by position.",
                UserWarning, stacklevel=3,
            )
        if verdict == "renamed":
            renamed.append(f"Source {index}, training / new, {_name_pairs(first, other, positions)}")
    if renamed:
        warnings.warn(
            f"The column names of the new data differ from those of the training data. {' '.join(renamed)} "
            "Columns are matched by position. Check that each column holds the same band.",
            UserWarning, stacklevel=3,
        )
    return dataset if columns == sorted(columns) else dataset.with_feature_order(columns)
