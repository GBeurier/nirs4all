"""Give data the spectral bands that a model was trained on.

A model reads its columns by position, and the number of columns does not show which bands they
hold. The training data decides the bands. Other data is projected on them by band name if both
sides have names, otherwise by the column position in the file.
"""

import math
import warnings
from collections.abc import Sequence
from typing import Any, TypeAlias

import numpy as np

# One source, as JSON values: ``names`` of the kept columns or ``None``, their positions ``kept``
# in the file, the ``width`` of the file, the declared ``unit`` of the names, and whether the
# names can be a ``sample`` that was read as the header row. Data of IO adds the id of the ``source``.
SourceBands: TypeAlias = dict[str, Any]

_OTHER_SOURCES = "The new data holds the bands of the training data in another order and in other sources."
_BY_POSITION = "Columns are matched by position. Check that each column holds the same band."


def _own_names(names: Sequence[Any] | None, positions: Sequence[int]) -> list[str] | None:
    """Return the names, unless a loader made them up from the positions of columns without a header."""
    texts = [str(name) for name in names or ()]
    made_up = all(name in (f"feature_{position}", str(position)) for name, position in zip(texts, positions, strict=False))
    return None if made_up else texts


def loaded_bands(full: dict[str, Any], part: str, source: int) -> SourceBands:
    """Describe one source of a partition that IO has read.

    Args:
        full: The result of IO, with its ``findings`` on the columns that a missing-value policy removed.
        part: The partition.
        source: Position of the source in the partition.
    """
    block = full["blocks"][part]
    found = full.get("findings", {}).get(block["source_ids"][source], {})
    removed = {position for position, _ in found.get("removed_columns", ())}
    names = block["feature_headers"][source]
    kept = [position for position in range(found.get("width", len(names))) if position not in removed]
    declared = any(axis.get("unit") is not None for axis in block["feature_axes"][source])
    # IO names the columns of a file without a header 0, 1, 2... A target taken out of the file leaves a gap.
    others = [*block["y_headers"], *(column["name"] for column in (block["metadata"] or {}).get("columns", ()))]
    numbers = {str(name) for name in (*names, *(name for _, name in found.get("removed_columns", ())))}
    made_up = all(name.isdecimal() for name in numbers) and {str(number) for number in range(max(map(int, numbers), default=0))} <= numbers.union(others)
    # A first row that looks like a sample names no bands, unless the user declares that it does.
    sample = found.get("first_row_looks_like_a_sample")
    return {
        "names": None if made_up or sample and not sample["declared"] else [str(name) for name in names],
        "kept": kept, "width": found.get("width", len(names)), "unit": block["header_units"][source] if declared else None,
        "sample": sample is not None,
    }


def dataset_bands(dataset: Any) -> list[SourceBands]:
    """Describe the sources of a loaded dataset."""
    sources = dataset._features.sources
    recorded = dataset._removed_bands
    ids = [{"source": name} for name in dataset.source_ids] if len(dataset.source_ids) == len(sources) else [{}] * len(sources)
    if recorded is not None and [len(bands["kept"]) for bands in recorded] == [source.num_features for source in sources]:
        return [{**bands, **name} for bands, name in zip(recorded, ids, strict=True)]
    described = []
    for index, source in enumerate(sources):
        names, width = source.headers, source.num_features
        declared = dataset.header_unit_recorded(index) and not source._header_mgr.header_unit_assumed
        described.append({
            "names": _own_names(names, range(width)) if names and len(names) == width else None,
            "kept": list(range(width)), "width": width, "unit": str(dataset.header_unit(index)) if declared else None, "sample": False, **ids[index],
        })
    return described


def _joined(sources: list[SourceBands]) -> SourceBands:
    """Describe the sources as the one matrix that holds them side by side."""
    starts = [sum(bands["width"] for bands in sources[:index]) for index in range(len(sources))]
    units = {bands["unit"] for bands in sources}
    return {
        "names": [name for bands in sources for name in bands["names"]] if all(bands["names"] for bands in sources) else None,
        "kept": [start + position for start, bands in zip(starts, sources, strict=True) for position in bands["kept"]],
        "width": sum(bands["width"] for bands in sources),
        "unit": units.pop() if len(units) == 1 else None, "sample": any(bands["sample"] for bands in sources),
    }


def _key(name: str) -> float | str:
    """Read a plain number as a number, so that ``1000`` and ``1000.0`` are one name."""
    try:
        value = float(name)
    except ValueError:
        return name
    return value if math.isfinite(value) else name


def _other_band(training: SourceBands, other: SourceBands, keys: list[Any], others: list[Any], positions: list[int]) -> int | None:
    """Find a column whose number lies half a band step or more from its training band.

    Only numbers of one unit can tell. Column counts from 1 and samples read as a header row are no bands.
    """
    if training["unit"] != other["unit"] or training["sample"] or other["sample"] or not all(isinstance(key, float) for key in keys + others):
        return None
    if any(numbers == [position + 1 for position in kept] for numbers, kept in ((keys, training["kept"]), (others, positions))):
        return None
    axis = np.array(keys)
    steps = np.concatenate(([np.inf], np.abs(np.diff(axis)), [np.inf]))
    apart = np.abs(axis - np.array(others)) >= np.minimum(steps[:-1], steps[1:]) * (0.5 - 1e-9)
    # Two equal names have no step.
    apart &= axis != np.array(others)
    return int(np.argmax(apart)) if apart.any() else None


def project(training: SourceBands, other: SourceBands, label: str) -> list[int]:
    """Find the columns of ``other`` that hold the training bands, in their order.

    If the numbers of columns differ and no band is known to be missing, every column is returned
    for the reader of the data to refuse.

    Args:
        training: The source that a model was, or will be, trained on.
        other: The source to read.
        label: Name of the other data in messages.

    Raises:
        ValueError: If a training band is missing or if a column holds another band.
    """
    names, other_names = training["names"], other["names"]
    named = bool(names and other_names)
    keys, others = [_key(name) for name in names or ()], [_key(name) for name in other_names or ()]
    # IO records "text" for names without a unit.
    contradictory = not {None, "text"} & {training["unit"], other["unit"]} and training["unit"] != other["unit"]
    if named and not contradictory and len(set(keys)) == len(keys) and len(set(others)) == len(others) and set(keys) <= set(others):
        found = {key: column for column, key in enumerate(others)}
        return [found[key] for key in keys]
    columns = list(range(len(other["kept"])))
    if training["width"] == other["width"]:
        at = {position: column for column, position in enumerate(other["kept"])}
        missing = [names[index] if names else f"column {position + 1}" for index, position in enumerate(training["kept"]) if position not in at]
        if missing:
            raise ValueError(
                f"The {label} lacks bands of the training data, because its na_policy removed them: {', '.join(missing[:5])}{' and more' if len(missing) > 5 else ''}. "
                "Use another na_policy, for example 'remove_sample' or 'replace', or remove these bands from the training data too."
            )
        columns = [at[position] for position in training["kept"]]
    elif len(training["kept"]) != len(columns):
        return columns
    elif not named:
        warnings.warn(f"nirs4all cannot check the bands that na_policy removed, because the {label} or the training data has no band names. {_BY_POSITION}", UserWarning, stacklevel=4)
    if named:
        read = [others[column] for column in columns]
        if (index := _other_band(training, other, keys, read, [other["kept"][column] for column in columns])) is not None:
            raise ValueError(
                f"The {label} holds other bands than the training data: column {columns[index] + 1} is {other_names[columns[index]]} and not {names[index]}. "
                "If a file has no row of band names, declare has_header: false for it."
            )
        if (index := next((index for index, pair in enumerate(zip(keys, read, strict=True)) if pair[0] != pair[1]), None)) is not None or contradictory:
            index = index or 0
            shown = [f"{text}{' ' + bands['unit'] if contradictory else ''}" for text, bands in ((names[index], training), (other_names[columns[index]], other))]
            warnings.warn(f"The band names of the {label} differ from those of the training data, for example {shown[1]} and {shown[0]}. {_BY_POSITION}", UserWarning, stacklevel=4)
    return columns


def align_new_data(training: list[SourceBands], dataset: Any) -> Any:
    """Return new data with the bands of the training data, or refuse other bands.

    Args:
        training: The bands of the training data, from :func:`dataset_bands`.
        dataset: The loaded data that the model reads. It is not changed.

    Returns:
        ``dataset``, or a copy of it if its columns had to change.

    Raises:
        ValueError: If the new data holds other bands than the model.
    """
    new = dataset_bands(dataset)
    names, given = [bands.get("source") for bands in training], [bands.get("source") for bands in new]
    if len(names) > 1 and len(given) == len(names) and None not in names + given and given != names:
        if set(given) == set(names):
            order = [given.index(name) for name in names]
            dataset, new = dataset.with_sources(order), [new[index] for index in order]
        else:  # IO names the sources of files without an `id`, such as `train_x_0` and `test_x_0`: names that share nothing say nothing.
            differ = f"The model was trained on the sources {names}, and the new data has {given}."
            if any(name in names and name != there for name, there in zip(given, names, strict=True)):
                raise ValueError(f"{differ} Give the same sources in the same order, with the same `id`.")
            if set(given) & set(names):
                warnings.warn(f"{differ} The sources are read by position. If one of them is another measurement, the predictions are wrong.", UserWarning, stacklevel=3)
    if len(training) != len(new):
        training, new = [_joined(training)], [_joined(new)]
    columns = [project(first, other, f"new data of source {index}") for index, (first, other) in enumerate(zip(training, new, strict=True))]
    if all(part == list(range(len(bands["kept"]))) for part, bands in zip(columns, new, strict=True)):
        return dataset
    if len(columns) != dataset.n_sources:
        raise ValueError(_OTHER_SOURCES)
    return dataset.with_bands(columns, training)
