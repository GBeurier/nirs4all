"""Match the spectral bands of data that a model reads by column position.

``na_policy="remove_feature"`` drops columns on the evidence of one file. Two
files that lost different bands can keep the same number of columns, so the
count alone does not show that column 3 holds another band. This module keeps
what each source lost and compares it.

Loading and prediction follow one rule. Data that lost bands is refused when the
removed positions or the names show that a column holds another band. When the
names only differ, or one side has none, the columns are matched by position
with a warning: such data can be right.
"""

import math
import re
import warnings
from bisect import bisect_left
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, TypeAlias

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

_ADVICE = "Remove the same bands from every file, or use another na_policy, for example 'remove_sample' or 'replace'."


def _made_up(names: Sequence[str]) -> bool:
    """Whether these are the names that a loader gives to columns without a header."""
    return all(name in (f"feature_{position}", str(position)) for position, name in enumerate(names))


def loaded_bands(columns: Sequence[str], report: dict[str, Any], unit: Any, dropped: Sequence[str] = ()) -> SourceBands:
    """Describe a feature table after its missing-value policy.

    Args:
        columns: Column names after the policy.
        report: The report of the loader. A first row that it takes for a sample names no bands.
        unit: Header unit of the table.
        dropped: Columns that are targets and not features.
    """
    names = [str(name) for name in columns]
    removed = {position: str(name) for position, name in (report.get("na_handling") or {}).get("removed_columns", ())}
    for position in sorted(removed):
        names.insert(position, removed[position])
    features = [(position, name) for position, name in enumerate(names) if name not in dropped]
    return {
        "names": [name for position, name in features if position not in removed],
        "named": not _made_up(names) and HEADER_IS_DATA not in report.get("warnings", ()),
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
        if dataset._removed_bands is not None:
            loaded = dataset._removed_bands[source]
            bands.update({key: loaded[key] for key in ("named", "width", "removed")})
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


def _matched_sources(training: list[SourceBands], new: list[SourceBands], source: int | None) -> list[tuple[int, SourceBands, SourceBands]]:
    """Pair what the model was trained on with what it reads: every source, or only ``source``.

    A model of one source reads a matrix of its own width, or its columns out of all sources.
    """
    widths, new_widths = ([len(bands["names"]) for bands in sources] for sources in (training, new))
    if source is not None and sum(new_widths) == widths[source]:
        return [(source, training[source], _joined(new))]
    if widths == new_widths or (len(widths) == len(new_widths) and sum(widths) != sum(new_widths)):
        return [pair for pair in zip(range(len(training)), training, new, strict=True) if source in (None, pair[0])]
    everything, matrix = _joined(training), _joined(new)
    if source is None or sum(widths) != sum(new_widths):
        return [(0, everything, matrix)]
    start = sum(widths[:source])
    end = start + widths[source]
    kept = _kept_positions(matrix)
    if matrix["width"] == everything["width"]:
        lower = sum(bands["width"] for bands in training[:source])
        upper = lower + training[source]["width"]
        if kept[start:end] != [position for position in kept if lower <= position < upper]:
            return [(0, everything, matrix)]
    else:
        lower = kept[start - 1] + 1 if start else 0
        upper = kept[end] if end < len(kept) else matrix["width"]
    part = {
        "names": matrix["names"][start:end], "named": matrix["named"], "unit": matrix["unit"], "width": upper - lower,
        "removed": [[position - lower, name] for position, name in matrix["removed"] if lower <= position < upper],
    }
    return [(source, training[source], part)]


def _number(name: str) -> float | None:
    """Read a band name that is a number, as a spectral axis has."""
    try:
        value = float(name)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _labelled_number(name: str) -> float | None:
    """Read also the only number of a name such as ``X1000`` or ``1000 nm``."""
    value = _number(name)
    if value is None and (match := re.fullmatch(r"\D*?(\d+(?:[.,]\d+)?)\s*(?:cm-1|cm\^-1|\D*)", name.strip())):
        value = float(match[1].replace(",", "."))
    return value


def _axes(first: SourceBands, other: SourceBands, read: Callable[[str], float | None]) -> list[tuple[list[float | None], list[float | None], float]]:
    """Read the bands of both sources, the kept ones before the removed ones, as numbers of one unit.

    Each result ends with a quarter of the smallest distance between two bands: names closer than
    that mean one band. Sources declared in nm and in cm-1 give one result for each unit, because
    the names can be rounded in either.
    """
    left, right = ([read(name) for name in (*bands["names"], *(name for _, name in bands["removed"]))] for bands in (first, other))
    pairs = [(left, right)]
    if {first["unit"], other["unit"]} == {"nm", "cm-1"}:
        pairs = [(left, _converted(right)), (_converted(left), right)]
    return [(*pair, min(_smallest_step(axis) for axis in pair) / 4) for pair in pairs]


def _converted(axis: list[float | None]) -> list[float | None]:
    return [1e7 / value if value else None for value in axis]


def _smallest_step(axis: list[float | None]) -> float:
    values = sorted(value for value in axis if value is not None)
    steps = [right - left for left, right in zip(values, values[1:], strict=False) if right > left]
    return min(steps, default=1e-5 * abs(values[0]) if values else 0.0)


def _differences(first: SourceBands, other: SourceBands, read: Callable[[str], float | None] = _number, rounding: float = 0.5) -> list[int]:
    """The positions whose names mean different bands. Both sources have the same number of columns.

    Numbers may differ by a quarter of the distance between bands, and by no more than ``rounding``.
    """
    axes = _axes(first, other, read)
    positions = []
    for index, (left, right) in enumerate(zip(first["names"], other["names"], strict=True)):
        if left.strip() == right.strip() and (len(axes) == 1 or read(left) is None):
            continue
        numbers = [(lefts[index], rights[index], min(tolerance, rounding)) for lefts, rights, tolerance in axes]
        if not any(a is not None and b is not None and abs(a - b) <= tolerance for a, b, tolerance in numbers):
            positions.append(index)
    return positions


def _holds(axis: list[float], value: float | None, tolerance: float) -> bool:
    """Whether a sorted axis has a band at ``value``."""
    if value is None:
        return False
    index = bisect_left(axis, value - tolerance)
    return index < len(axis) and axis[index] <= value + tolerance


def _moved(first: SourceBands, other: SourceBands, positions: list[int]) -> list[int]:
    """Those of the different ``positions`` whose band stands at another position of the other source, or was removed there."""
    lefts, rights = ({name.strip() for name in (*bands["names"], *(name for _, name in bands["removed"]))} for bands in (first, other))
    axes = [
        (left, right, sorted(value for value in left if value is not None), sorted(value for value in right if value is not None), tolerance)
        for left, right, tolerance in _axes(first, other, _labelled_number)
    ]
    return [
        index for index in positions
        if (_labelled_number(other["names"][index]) is None and other["names"][index].strip() in lefts)
        or (_labelled_number(first["names"][index]) is None and first["names"][index].strip() in rights)
        or any(_holds(all_left, right[index], tolerance) or _holds(all_right, left[index], tolerance) for left, right, all_left, all_right, tolerance in axes)
    ]


def _compare(first: SourceBands, other: SourceBands) -> tuple[str | None, list[int]]:
    """Compare the columns of two sources and list the positions that differ.

    Returns:
        ``None`` if they match or if nothing speaks against it; ``"different"`` if a missing-value
        policy left other bands; ``"unknown"`` if it removed bands and one side has no band names;
        ``"renamed"`` if the names differ, but do not show that a column holds another band.
    """
    policy = bool(first["removed"] or other["removed"])
    if len(first["names"]) != len(other["names"]):
        return ("different" if policy else None), []
    left, right = _kept_positions(first), _kept_positions(other)
    same_width = first["width"] == other["width"]
    if not (first["named"] and other["named"]):
        if not policy or (same_width and left == right):
            return None, []
        return ("different", [index for index, pair in enumerate(zip(left, right, strict=True)) if pair[0] != pair[1]]) if same_width else ("unknown", [])
    renamed = _differences(first, other)
    if renamed and policy and not (same_width and left == right):
        # Names such as "1000" and "X1000" mean one band. The removal shifts names by a whole band.
        shifted = _differences(first, other, _labelled_number, math.inf)
        if not same_width:
            shifted = _moved(first, other, shifted)
        if shifted:
            return "different", shifted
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


def _removals(first_label: str, first: SourceBands, other_label: str, other: SourceBands) -> str:
    lost = [f"{label}: {_shown([name for _, name in bands['removed']])}" for label, bands in ((first_label, first), (other_label, other))]
    return f"Removed bands, {'; '.join(lost)}."


def _difference_text(first_label: str, first: SourceBands, other_label: str, other: SourceBands, positions: list[int]) -> str:
    """Name what was removed on each side and the first column that holds two bands."""
    text = _removals(first_label, first, other_label, other)
    if not positions:
        return f"{text} The {first_label} data keeps {len(first['names'])} columns and the {other_label} data {len(other['names'])}."
    index = positions[0]
    return f"{text} Column {index + 1} is {_band(first, index, other)} in the {first_label} data and {_band(other, index, first)} in the {other_label} data."


def check_partition_bands(partitions: dict[str, list[SourceBands]]) -> None:
    """Refuse partitions that lost different bands, and warn about headers that differ.

    Partitions with another number of sources or columns are left to the loader, which refuses them.

    Raises:
        ValueError: If a missing-value policy left different bands in two partitions.
    """
    if not partitions:
        return
    (first_part, first_sources), *others = partitions.items()
    unnamed, renamed = [], []
    for part, sources in others:
        for source, (first, other) in enumerate(zip(first_sources, sources, strict=False)):
            if len(first["names"]) != len(other["names"]):
                continue
            verdict, positions = _compare(first, other)
            if verdict == "different":
                raise ValueError(
                    f"na_policy 'remove_feature' left different bands in the {first_part} and {part} data of source {source}. "
                    f"{_difference_text(first_part, first, part, other, positions)} {_ADVICE}"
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


def check_transfer_bands(dataset: Any) -> None:
    """Refuse training data whose bands are not those of the frozen preprocessing of a transfer."""
    if (frozen := _FROZEN_BANDS.get()) is not None:
        check_prediction_bands(frozen[0], dataset)


def source_read(manifest: dict[str, Any], output: str | None = None) -> int | None:
    """The only source that an archived model or its named ``output`` reads, or ``None`` if it reads all of them."""
    entry = manifest.get("dagml_selected_source")
    if entry is None and output is not None:
        topology = manifest.get("dagml_independent_output_topology") or {}
        outputs = [*topology.get("outputs", ()), *topology.get("ranked_outputs", ())]
        entry = next((item for item in outputs if item.get("output_binding_id") == output), None)
    return None if entry is None else entry.get("source_index", entry.get("index"))


def check_prediction_bands(training: list[SourceBands] | None, dataset: Any, source: int | None = None) -> None:
    """Refuse data that lost other bands than the model, and warn about band names that differ.

    Args:
        training: The ``training_bands`` stored with the model. Models saved before
            nirs4all 1.11 have none.
        dataset: The loaded data that the model reads.
        source: The only training source that the model reads (see :func:`source_read`).

    Raises:
        ValueError: If a missing-value policy left other bands than those of the model.
    """
    new = _MATRIX_BANDS.get() or dataset_bands(dataset)
    if new is None:
        return
    if training is None:
        if lost := [name for bands in new for _, name in bands["removed"]]:
            warnings.warn(
                f"na_policy 'remove_feature' removed bands from the new data ({_shown(lost)}). The bands of the training data are not recorded, so nirs4all cannot "
                "check that the remaining columns are those of the training data. Columns are matched by position.",
                UserWarning, stacklevel=3,
            )
        return
    renamed = []
    for index, first, other in _matched_sources(training, new, source):
        verdict, positions = _compare(first, other)
        if verdict == "different":
            raise ValueError(
                f"The new data does not hold the bands of the model in source {index}. {_difference_text('training', first, 'new', other, positions)} "
                "The new data must hold exactly the bands that the model was trained on, in the same order."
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
