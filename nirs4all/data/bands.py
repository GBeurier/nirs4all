"""Match the spectral bands of data that a model reads by column position.

``na_policy="remove_feature"`` drops columns on the evidence of one file. Two
files that lost different bands can keep the same number of columns, so the
count alone does not show that column 3 holds another band. This module keeps
what each source lost and compares it.
"""

import warnings
from collections.abc import Iterator, Sequence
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
        bands = {
            "names": names, "named": not _made_up(names), "width": width, "removed": [],
            "unit": str(dataset.header_unit(source)) if dataset.header_unit_recorded(source) else None,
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
    return {
        "names": [name for source in sources for name in source["names"]], "named": all(source["named"] for source in sources),
        "unit": sources[0]["unit"], "width": width, "removed": removed,
    }


def _number(name: str) -> float | None:
    try:
        return float(name)
    except ValueError:
        return None


def _same_band(left: str, right: str, convert: bool) -> bool:
    """Compare two column names. Numbers use the tolerance of ``np.allclose``, as other wavelength axes do."""
    if left == right and not convert:
        return True
    first, second = _number(left), _number(right)
    if first is None or second is None:
        return left.strip() == right.strip()
    if convert:
        if not second:
            return False
        second = 1e7 / second
    return abs(first - second) <= 1e-8 + 1e-5 * abs(second)


def _differences(first: SourceBands, other: SourceBands) -> list[int]:
    """The positions that hold different bands. Both sources have the same number of columns."""
    convert = {first["unit"], other["unit"]} == {"nm", "cm-1"}
    return [index for index, (left, right) in enumerate(zip(first["names"], other["names"], strict=True)) if not _same_band(left, right, convert)]


def _shown(names: Sequence[str]) -> str:
    return ", ".join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else "") if names else "none"


def _mismatch(first: SourceBands, other: SourceBands, *, by_name: bool) -> str | None:
    """Say why the columns of two sources do not match after the removal of bands.

    Sources that lost the same positions of the same number of columns match. With
    ``by_name``, this needs one side without band names: known names must agree.

    ``"unknown"`` is the answer for an array without band names that lost nothing: its
    columns are matched by position, as those of every array.
    """
    same_width = len(first["names"]) == len(other["names"])
    if same_width and not _differences(first, other):
        return None
    comparable = by_name and first["named"] and other["named"]
    if not comparable and first["width"] == other["width"] and [position for position, _ in first["removed"]] == [position for position, _ in other["removed"]]:
        return None
    if same_width and any(not source["named"] and not source["removed"] for source in (first, other)):
        return "unknown"
    return "different"


def _removals(first_label: str, first: SourceBands, other_label: str, other: SourceBands) -> str:
    lost = [f"{label}: {_shown([name for _, name in bands['removed']])}" for label, bands in ((first_label, first), (other_label, other))]
    return f"Removed bands, {'; '.join(lost)}."


def _difference_text(first_label: str, first: SourceBands, other_label: str, other: SourceBands) -> str:
    """Name what was removed on each side and the first column that holds two bands."""
    text = _removals(first_label, first, other_label, other)
    if len(first["names"]) != len(other["names"]):
        return f"{text} The {first_label} data keeps {len(first['names'])} columns and the {other_label} data {len(other['names'])}."
    index = _differences(first, other)[0]
    return f"{text} Column {index + 1} is {first['names'][index]} in the {first_label} data and {other['names'][index]} in the {other_label} data."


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
            if first["removed"] or other["removed"]:
                reason = _mismatch(first, other, by_name=False)
                if reason == "different":
                    raise ValueError(
                        f"na_policy 'remove_feature' left different bands in the {first_part} and {part} data of source {source}. "
                        f"{_difference_text(first_part, first, part, other)} {_ADVICE}"
                    )
                if reason == "unknown":
                    unnamed.append(f"Source {source}: {_removals(first_part, first, part, other)}")
            if first["named"] and other["named"] and (positions := _differences(first, other)):
                pairs = [f"{first['names'][position]} / {other['names'][position]}" for position in positions]
                renamed.append(f"Source {source}, {first_part} / {part}, {len(positions)} of {len(first['names'])} columns: {_shown(pairs)}.")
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


def check_prediction_bands(training: list[SourceBands] | None, dataset: Any) -> None:
    """Refuse data whose bands are not those of the model, when either side lost bands.

    Args:
        training: The ``training_bands`` stored with the model. Models saved before
            nirs4all 1.11 have none.
        dataset: The loaded data that the model reads.

    Raises:
        ValueError: If a missing-value policy left other bands than those of the model.
    """
    sources = _MATRIX_BANDS.get() or dataset_bands(dataset)
    if sources is None:
        return
    lost = any(source["removed"] for source in sources)
    if training is None:
        if lost:
            warnings.warn(
                "na_policy 'remove_feature' removed bands from the new data "
                f"({_shown([name for source in sources for _, name in source['removed']])}). The bands of the training data are not recorded, so nirs4all cannot check "
                "that the remaining columns are those of the training data. Columns are matched by position.",
                UserWarning, stacklevel=3,
            )
        return
    if not lost and not any(source["removed"] for source in training):
        return
    if len(training) != len(sources):
        training, sources = [_joined(training)], [_joined(sources)]
    for source, (first, other) in enumerate(zip(training, sources, strict=True)):
        reason = _mismatch(first, other, by_name=True)
        if reason == "different":
            raise ValueError(
                f"The new data does not hold the bands of the model in source {source}. {_difference_text('training', first, 'new', other)} "
                "The new data must hold exactly the bands that the model was trained on, in the same order."
            )
        if reason == "unknown":
            warnings.warn(
                f"nirs4all cannot check the bands of source {source}, because the training data or the new data has no band names. "
                f"{_removals('training', first, 'new', other)} "
                "Columns are matched by position.",
                UserWarning, stacklevel=3,
            )
