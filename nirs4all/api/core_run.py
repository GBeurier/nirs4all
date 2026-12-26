"""Run recipes on datasets with Core.

This module writes the two things that Core reads: the recipe in the language of DAG-ML, and the dataset as the
record of IO. Core does the rest: folds, variants, fits, selection, refit, scores and results. What Core does not
run yet raises `UnsupportedRecipe`; an error in the request raises its own error.
"""

from __future__ import annotations

import json
import os
import re
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any
from weakref import WeakValueDictionary

import n4m
import numpy as np
import pandas as pd
from nirs4all_core import NativePipeline, RunResult, native_workspace, run_pipelines
from nirs4all_core import dataset as io_dataset
from nirs4all_core.methods import UnsupportedRecipe

from nirs4all.core.logging import get_logger
from nirs4all.data import DatasetConfigs
from nirs4all.data.dataset import SpectroDataset
from nirs4all.hosts import PythonHost
from nirs4all.operators._removed_names import current_step
from nirs4all.pipeline.config.pipeline_config import PipelineConfigs

if TYPE_CHECKING:
    from polars import DataFrame

logger = get_logger(__name__)

SCHEMA = "dag-ml.pipeline-dsl.v1"
CHART = re.compile(r"^(chart_|2d_|3d_|fold_|.*chart|y_chart|spectra_dist|augment_.*_chart)")
#: Names that a record of IO gives to its own columns.
RESERVED = {
    "sample_id", "observation_id", "origin_id", "input_origin_id", "group_id", "independent_unit_id", "repetition_id",
    "partition", "fold_id",
}
#: The runs of this process that somebody still holds, by the `run_id` of their rows.
RUNS: WeakValueDictionary[str, NativePipeline] = WeakValueDictionary()


def methods_library() -> str:
    """The library of Methods: the one that the environment names, or the one of the package `n4m`."""
    return os.environ.get("N4M_LIBRARY_PATH") or str(n4m.library_path())


def run_on_core(
    pipelines: Sequence[Any],
    datasets: Sequence[Any],
    options: Mapping[str, Any] | None = None,
    *,
    name: str = "",
    random_state: int | None = None,
    refit: Any = True,
    charts: bool = True,
    workspace: Path | None = None,
) -> RunResult:
    """Run each recipe on each dataset, and save the runs in `workspace` when one is given.

    Raises:
        UnsupportedRecipe: Core does not run this request yet.
    """
    options = dict(options or {})
    tuning = options.pop("tuning", None)
    if asked := [option for option, value in options.items() if value is not None]:
        raise UnsupportedRecipe(f"Core does not take the option `{asked[0]}` of `run` yet.")
    search = None
    if tuning is not None:
        from .core_tuning import Tuning

        if len(pipelines) != 1 or len(datasets) != 1:
            raise UnsupportedRecipe("`tuning` takes one recipe and one dataset.")
        search = Tuning(pipelines[0], datasets[0], tuning)
        pipelines = [search.steps]
    host = PythonHost()
    recipes = [recipe_of(pipeline, host, name=name, random_state=random_state, refit=refit, charts=charts) for pipeline in pipelines]
    if search is not None:
        recipes[0] |= host.recipe({"tuning": search.options()})
        records = [search.record()]
    else:
        text = json.dumps(recipes)
        records = [{"dataset": record_of(one, text)} for data in datasets for one in _each(data)]
    for position, record in enumerate(records):  # The results name a dataset, so two datasets have two names.
        inner = record["dataset"]["dataset"]
        if any(inner["name"] == other["dataset"]["dataset"]["name"] for other in records[:position]):
            inner["name"] += f"_{position + 1}"
    runs = run_pipelines(records, recipes, host=host, methods_library_path=methods_library())
    for run in runs:
        manifest = run._record["results"]["manifest"]
        RUNS[manifest["run_id"]] = run
        for found in manifest["run"]["searches"] if search is not None else []:
            search.rename(found)
    result = RunResult(runs)
    for warning in result.warnings:
        warnings.warn(warning, UserWarning, stacklevel=2)
    for notice in result.notices:
        logger.info(notice)
    if workspace is not None:
        _save(result, workspace)
    return result


def _each(data: Any) -> list[Any]:
    """The datasets of a configuration, which can name several."""
    if isinstance(data, DatasetConfigs) and len(data.configs) > 1:
        return [data.get_dataset_at(position) for position in range(len(data.configs))]
    return [data]


def recipe_of(pipeline: Any, host: Any, *, name: str = "", random_state: int | None = None, refit: Any = True, charts: bool = True) -> dict[str, Any]:
    """Write a recipe of the user in the language of DAG-ML."""
    if refit not in (True, False, None):
        raise UnsupportedRecipe("The options of `refit` are not in the recipe language yet.")
    root = {key: value for key, value in pipeline.items() if key not in ("pipeline", "steps", "name")} if isinstance(pipeline, Mapping) else {}
    seed = root.pop("random_state", None) if random_state is None else random_state
    steps = pipeline.original_template if isinstance(pipeline, PipelineConfigs) else PipelineConfigs._load_steps(str(pipeline) if isinstance(pipeline, Path) else pipeline)
    kept = [step for step in steps if step is not None and not _is_chart(step)]
    if charts and len(kept) < sum(step is not None for step in steps):
        raise UnsupportedRecipe("A step that draws a chart needs `save_charts=False`: Core draws charts from the result.")
    dsl = {**host.recipe(root), "pipeline": host.recipe(_current(kept))}
    dsl |= {"id": name} if name else {}
    dsl |= {"root_seed": seed} if seed is not None else {}
    return {"schema": SCHEMA, "dsl": dsl, "refit": refit is not False}


def _current(recipe: Any) -> Any:
    """The recipe, with the step of today for each class that a stored recipe names and that left nirs4all."""
    if isinstance(recipe, Mapping):
        written = {key: _current(value) for key, value in recipe.items()}
        if isinstance(name := recipe.get("class"), str) and (step := current_step(name, written.get("params") or {})) is not None:
            return written | step
        return written
    if isinstance(recipe, (list, tuple)):
        items = [current_step(item, {}) or item if isinstance(item, str) else _current(item) for item in recipe]
        return tuple(items) if isinstance(recipe, tuple) else items
    return recipe


def _is_chart(step: Any) -> bool:
    keys = [step] if isinstance(step, str) else list(step) if isinstance(step, Mapping) else []
    return any(isinstance(key, str) and CHART.match(key) for key in keys)


def record_of(data: Any, recipe: str) -> dict[str, Any]:
    """Write a dataset of the user as the record of IO. `recipe` is the text of the recipes that read it."""
    from nirs4all.pipeline.dagml.dataset import _materialize_dataset

    if not isinstance(data, (str, Path, Mapping, tuple, np.ndarray, SpectroDataset, DatasetConfigs)):
        raise UnsupportedRecipe(f"Core does not read a `{type(data).__name__}` yet.")
    data = _materialize_dataset(str(data) if isinstance(data, Path) else data)
    if type(data) is not SpectroDataset or data.features_sources() != 1:
        raise UnsupportedRecipe("Core does not take several sources from Python yet.")
    if data.aggregate or data.num_folds:
        raise UnsupportedRecipe("The aggregation and the folds of a dataset do not reach Core yet.")
    if len(data.features_processings(0)) > 1:
        raise UnsupportedRecipe("Core reads the raw features only.")
    samples = {part: ids for part, ids in data._partition_samples().items() if len(ids)}
    if not set(samples) <= {"train", "test"}:
        raise UnsupportedRecipe(f"Core does not read the partitions {', '.join(sorted(samples))} yet.")
    # The rows keep the order in which the user gave them.
    parts = sorted(samples)
    order = np.argsort(np.concatenate([samples[part] for part in parts]))
    rows = [len(samples[part]) for part in parts]
    tables = [data.metadata({"partition": part}) for part in parts]
    y, task = _targets(data, parts, rows)
    ids, columns = _sample_ids(data, _metadata(tables, order), len(order), recipe)
    options: dict[str, Any] = {"partitions": np.repeat(parts, rows)[order].tolist()}
    if (repetition := data.repetition) is not None:
        names = _column(tables, repetition, order)
        options["origin_ids"] = _labels(names, repetition, options["partitions"], alone=ids)
        if any(map(is_empty, names)) and data._groups_column is None:  # They can be scans of one sample.
            options["groups"] = [f"no {repetition}" if is_empty(name) else str(name) for name in names]
    if data._groups_column is not None:
        options["groups"] = _labels(_column(tables, data._groups_column, order), data._groups_column, options["partitions"])
    if y is not None:
        options |= {**target_values(y[order], task == "classification"), **({"task_type": task} if task else {})}
    x, axis = _spectra(data, parts, order)
    built = io_dataset({"spectra": x}, sample_ids=ids, name=data.name, metadata=columns or None, representations={"spectra": "tabular_numeric"}, **axis, **options)
    return dict(built.to_dict())


def _spectra(data: SpectroDataset, parts: list[str], order: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """The features, with their positions and unit when the user gave them."""
    blocks = [np.asarray(data.x({"partition": part}, layout="2d", concat_source=True), dtype=float) for part in parts]
    if sum(map(len, blocks)) != len(order):
        raise UnsupportedRecipe("Core does not read a dataset that already has augmented or excluded rows.")
    x = finite(np.concatenate(blocks)[order])
    unit, headers = str(data.header_unit(0)), data.headers(0) or []
    if unit not in ("nm", "cm-1") or not data.header_unit_recorded(0) or len(headers) != x.shape[1]:
        return x, {}
    try:
        positions = [float(header) for header in headers]
    except ValueError:  # Names, and not positions.
        return x, {}
    return x, {"axis_units": {"spectra": {"feature": unit}}, "axis_coordinates": {"spectra": {"feature": positions}}}


def finite(x: np.ndarray) -> np.ndarray:
    if not np.isfinite(x).all():
        raise UnsupportedRecipe("Core does not read features with missing values yet.")
    return x


def _targets(data: SpectroDataset, parts: list[str], rows: list[int]) -> tuple[Any, str | None]:
    """The targets as the user gave them, and the task that he declared: without one, the models of the recipe decide."""
    task = ("classification" if data.is_classification else "regression") if data._targets.task_type_forced else None
    blocks = [np.asarray(data.y({"partition": part, "y": "numeric" if task == "regression" else "raw"})) for part in parts]
    if not any(len(block) for block in blocks):
        return None, task
    if [len(block) for block in blocks] != rows:
        raise UnsupportedRecipe("Core does not read a partition without targets yet.")
    if task is None and data._targets.refuse_missing:
        data._targets.refuse_unread()
    return np.concatenate(blocks), task


def target_values(y: np.ndarray, classification: bool) -> dict[str, Any]:
    """The targets as numbers or text, with the mask of the measured ones. Declared class labels are whole numbers or text."""
    y = y[:, 0] if y.ndim == 2 and y.shape[1] == 1 else y
    missing = pd.isna(y)
    y = np.asarray(np.where(missing, y[~missing][0] if not missing.all() else 0, y).tolist())
    names = {"target_names": ["y"] if y.ndim == 1 else [f"y{column}" for column in range(y.shape[1])]}
    mask = {"target_mask": ~missing} if missing.any() else {}
    if not classification and y.dtype.kind in "biuf":
        return {"y": y.astype(float), **names, **mask}
    numbers = y.dtype.kind in "biuf" and bool((y == np.round(y)).all())
    return {"y": y.astype(int) if numbers else np.asarray(y.tolist(), dtype=str), **names, **mask}


def _column(tables: list[DataFrame], name: str, order: np.ndarray) -> list[Any]:
    values = [value for table in tables for value in table[name].to_list()]
    return [values[row] for row in order]


def is_empty(value: Any) -> bool:
    """Whether a metadata cell has no value: pandas writes an empty cell of a text column as NaN."""
    return value is None or value != value or (isinstance(value, str) and not value.strip())


def _labels(values: list[Any], column: str, parts: list[str], alone: Sequence[str] | None = None) -> list[str]:
    """The sample or the group of each row. The rows without a label are one group, or the samples that `alone` names."""
    empty = [is_empty(value) for value in values]
    if missing := sum(one and part == "train" for one, part in zip(empty, parts, strict=True)):
        warnings.warn(
            f"{missing} of {parts.count('train')} training rows have no label in {column!r}, so their sample or group is unknown. A splitter "
            "keeps them together, but a fold can separate one of them from labelled rows of the same sample. Scores can then be too good. Fill in "
            "the labels.",
            UserWarning, stacklevel=2,
        )
    return [f"no {column}{'' if alone is None else f': {alone[row]}'}" if empty[row] else str(value) for row, value in enumerate(values)]


def _metadata(tables: list[DataFrame], order: np.ndarray) -> dict[str, list[Any]]:
    """The metadata columns. A cell is a number, a truth value, a text or None."""
    if sum(len(table) for table in tables) != len(order):
        return {}
    names = [name for name in tables[0].columns if all(name in table.columns for table in tables)]
    columns = {str(name): _column(tables, name, order) for name in names}
    return {name: [None if is_empty(value) else value if isinstance(value, (str, int, float)) else str(value) for value in values] for name, values in columns.items()}


def _sample_ids(data: SpectroDataset, columns: dict[str, list[Any]], rows: int, recipe: str) -> tuple[list[str], dict[str, list[Any]]]:
    """The names of the samples: those of the user when they are unique, else their numbers."""
    ids = [f"s{row}" for row in range(rows)]
    for name in (data.identity_columns.get("observation_id"), data.identity_columns.get("sample_id"), "sample_id"):
        values = columns.get(name or "", [])
        if values and None not in values and len(set(values)) == rows:
            ids = [str(value) for value in values]
            break
    reserved = [name for name in columns if name in RESERVED or name.startswith("io.")]
    if read := [name for name in reserved if json.dumps(name) in recipe]:
        raise UnsupportedRecipe(f"The recipe reads the metadata column `{read[0]}`, a name that the dataset of IO keeps for itself.")
    return ids, {name: values for name, values in columns.items() if name not in reserved}


def _save(result: RunResult, workspace: Path) -> None:
    """Store every run in the workspace, which this call creates when it does not exist."""
    import tempfile

    from nirs4all.workspace._project import ensure_project

    ensure_project(workspace)
    for run in result.pipelines:
        with tempfile.TemporaryDirectory(prefix="nirs4all-run-") as directory:
            saved = RunResult(run).save(Path(directory) / "experiment")
            native_workspace(workspace, "import_experiment", artifact=saved["path"])
    result.artifacts_path = Path(workspace)
