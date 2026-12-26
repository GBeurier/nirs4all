"""Read dataset configurations with nirs4all-io.

IO reads the files, finds their roles and aligns their rows. This module gives its result to the
``SpectroDataset`` of the SDK. It is the only place that does so.
"""

import json
import re
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple

import nirs4all_io as nio
import numpy as np
import pandas as pd
import yaml

from nirs4all.data.dataset import SpectroDataset

_SETTINGS = ("task_type", "aggregate", "aggregate_method", "aggregate_exclude_outliers", "repetition")
# Notes for the reader of a configuration.
_NOTES = {"version", "id", "title", "tags"}


class DatasetDescription(NamedTuple):
    """What a configuration declares: the specification that IO loads, the name, and the settings that the SDK applies."""

    spec: dict[str, Any]
    name: str
    settings: dict[str, Any]


def describe(config: Any, *, name: str | None = None, conventions: list[str] | None = None, base_dir: str | Path | None = None) -> DatasetDescription:
    """Translate a dataset configuration without reading its data.

    Args:
        config: A folder, a table, a JSON or YAML file, a mapping, or an IO specification or plan.
        name: Name of the dataset. By default, the declared name or one from the paths.
        conventions: Profiles of file names that IO uses to scan a folder.
        base_dir: Folder of the relative paths.

    Raises:
        ValueError: If the configuration is not valid.
    """
    written = _written(config)
    if declared := next((key for key in ("repetition_spec", "relations") if written.get(key)), None):
        raise ValueError(f"`{declared}` relates sources with different rows, and a dataset pairs its sources by row. Give the sources with their sample names to `nirs4all_io.MultimodalDataset`.")
    names = nio.canonical_keys(written)
    unknown = [key for key, value in written.items() if value is not None and names[str(key)] is None and key not in _NOTES and not str(key).startswith("_")]
    if unknown:
        warnings.warn(f"The dataset key(s) {unknown} have no effect. Settings of a dataset are for example 'global_params', 'train_x_params', "
                      "'repetition', 'task_type' and 'signal_type'.", UserWarning, stacklevel=4)
    if not _reads_group_by(written, names):
        written = {key: value for key, value in written.items() if not _is_group_by(key)}
        if isinstance(config, (str, Path)):
            base_dir, name = base_dir or Path(config).parent, name or written.get("name") or Path(config).stem
        config = written
    # A canonical name wins over the other names of its key.
    keys: dict[Any, Any] = {**{names[str(key)]: value for key, value in reversed(written.items())}, **{key: value for key, value in written.items() if value is not None}}
    spec = dict(nio.to_spec(config, conventions, base_dir=base_dir, resolve=True))
    if not spec.get("sources"):
        raise ValueError("The dataset configuration names no data: declare for example 'train_x', 'test_x', 'sources' or 'folder'")
    _refuse_incomplete_validation(spec)
    settings = {key: keys.get(key) for key in _SETTINGS}
    block = settings["aggregate"]
    if isinstance(block, Mapping):
        if block.get("exclude_outliers") and block.get("outlier_threshold", 0.95) != 0.95:
            raise ValueError(f"aggregate.outlier_threshold: {block['outlier_threshold']} is not supported; the scores per sample always use 0.95")
        settings.update(aggregate=block.get("by", True), aggregate_method=block.get("method", "mean"), aggregate_exclude_outliers=block.get("exclude_outliers"))
    elif settings["repetition"] is None and isinstance(block, str) and block != "y":
        settings["repetition"] = block
    # The SDK applies these settings itself, because its own arguments can replace them.
    for key in ("task_type", "aggregate", "repetition"):
        spec.pop(key, None)
    if (spec.get("sample_index") or {}).get("repetition_id") == settings["repetition"]:
        spec["sample_index"] = {key: value for key, value in (spec.get("sample_index") or {}).items() if key != "repetition_id"}
    return DatasetDescription(spec, name or _name(config, keys, spec), settings)


def _is_group_by(key: Any) -> bool:
    return str(key).lower().replace("_", "") == "groupby"


def _reads_group_by(written: dict[str, Any], names: dict[str, str | None]) -> bool:
    """Say what the key ``group_by`` does, because in a split step the same word names the groups that the folds keep together."""
    group_key = next((key for key, value in written.items() if _is_group_by(key) and value), None)
    if group_key is None:
        return True
    column = written[group_key]
    others = [value for key, value in written.items() if names[str(key)] == "aggregate" and key != group_key and value is not None]
    read = isinstance(column, str) and all(value == column for value in others)
    if read:
        effect = (f"is read as 'aggregate': the rows '_agg' of the results give scores after the predictions of all rows with the same {column!r} are combined. "
                  "No spectrum is averaged. The folds keep these rows together only if the dataset has no other 'repetition'")
    else:
        effect = "is not used: it is another name of 'aggregate', which takes one column"
    warnings.warn(f"The dataset key {group_key!r} {effect}. To keep groups together in the folds, write {{'split': <splitter>, 'group_by': {column!r}}} in the pipeline.",
                  UserWarning, stacklevel=5)
    return read


def _written(config: Any) -> dict[str, Any]:
    """Return the keys that the user wrote. A folder and a table have none."""
    if isinstance(config, (str, Path)) and Path(config).suffix.lower() in {".json", ".yaml", ".yml"}:
        text = Path(config).read_text(encoding="utf-8")
        config = json.loads(text) if Path(config).suffix.lower() == ".json" else yaml.safe_load(text)
    if not isinstance(config, Mapping):
        return {}
    return dict(config.get("resolved_spec") or config)


def _name(config: Any, keys: dict[str, Any], spec: dict[str, Any]) -> str:
    """Name a dataset after its declaration, its configuration file, its folder or its first file of spectra."""
    if keys.get("name"):
        return str(keys["name"])
    folder = keys.get("folder") if isinstance(config, Mapping) else config
    if isinstance(folder, (str, Path)):
        if Path(folder).suffix.lower() in {".json", ".yaml", ".yml"}:
            return Path(folder).stem
        if Path(folder).is_dir():
            parts = ("".join(letter if letter.isalnum() else "_" for letter in part).lower() for part in reversed(Path(folder).parts))
            return next(filter(None, parts), "Unknown_dataset")
    for source in spec["sources"]:
        first = source["input"][0] if isinstance(source["input"], list) and source["input"] else source["input"]
        if source["role"] in {"features", "mixed"} and isinstance(first, str):
            return f"{Path(first).parent.name}_{Path(first).stem}"
    return "array_dataset"


def read(spec: Any, name: str | None = None, *, limits: Any = "unlimited") -> SpectroDataset:
    """Load a specification, or another input of ``nirs4all_io.load``, as a ``SpectroDataset``.

    Validation and test spectra take the bands of the training spectra, by the rule that IO has for new rows.
    ``limits`` are the ``LoadLimits`` of IO; ``None`` gives its defaults.

    Raises:
        ValueError: If the files do not give one dataset with aligned rows and bands.
    """
    package = nio.load(spec, target="dataset_package", name=name, limits=limits)
    for source in _sources_with(spec, "features"):
        text = package.findings.get(source["id"], {}).get("text_in_features")
        if text and _policy(spec, source) in {"auto", "abort"}:
            raise ValueError(
                f"{source['input']} has text among the spectra: column {text['column']!r}, row {text['row'] + 1}: {text['text']!r}. "
                "Remove this column, name it in 'train_group' or as a target, or declare an na_policy that reads text as a missing value."
            )
    dataset: SpectroDataset = nio.load(package, target="spectrodataset")
    if all(re.fullmatch(r"(train|val|test)_x(_\d+)?", source) for source in dataset.source_ids):
        dataset.source_ids = []  # IO made these names from the keys of the configuration.
    if any(_policy(spec, source) == "abort" for source in _sources_with(spec, "targets")):
        dataset.refuse_missing_targets()
    return dataset


def _refuse_incomplete_validation(spec: dict[str, Any]) -> None:
    """Refuse validation spectra without targets beside training rows, and validation targets without spectra."""
    held = {role: {source.get("partition") for source in _sources_with(spec, role)} for role in ("features", "targets")}
    beside_training = "val" not in held["features"] or "train" in held["features"]
    if beside_training and ("val" in held["features"]) != ("val" in held["targets"]):
        raise ValueError("A declared validation partition requires both val_x and val_y (or val_y_filter for embedded targets)")


def _sources_with(spec: Any, role: str) -> list[dict[str, Any]]:
    """Return the sources of a specification that hold ``role``."""
    def held(source: dict[str, Any]) -> set[str]:
        columns = source.get("columns") or ()  # A mapping of roles, or a list of selections.
        return {source["role"], *(columns if isinstance(columns, Mapping) else (column["role"] for column in columns))}

    sources = spec.get("sources", []) if isinstance(spec, Mapping) else []
    return [source for source in sources if role in held(source)]


def _policy(spec: dict[str, Any], source: dict[str, Any]) -> str:
    """Return the policy for missing values of one source."""
    own, shared = (str(((block.get("params") or {}).get("na") or {}).get("policy", "auto")) for block in (source, spec))
    return shared if own == "auto" else own


def is_array_input(config: Any) -> bool:
    """Whether IO takes the input as arrays in memory, without a specification."""
    if isinstance(config, Mapping):
        return any(isinstance(config.get(key), (np.ndarray, pd.DataFrame)) for key in ("X", "x"))
    return not isinstance(config, (str, Path, list))
