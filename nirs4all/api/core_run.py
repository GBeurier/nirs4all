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
from weakref import WeakKeyDictionary, WeakValueDictionary

import n4m
import numpy as np
from nirs4all_core import NativePipeline, RunResult, native_workspace, run_pipelines
from nirs4all_core import dataset as io_dataset
from nirs4all_core.methods import UnsupportedRecipe

from nirs4all.core.logging import get_logger
from nirs4all.data import DatasetConfigs
from nirs4all.data.dataset import SpectroDataset
from nirs4all.hosts import PythonHost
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
#: The name of a row that the user gave no name.
GENERATED = "s{}"
NUMBERED = re.compile(GENERATED.format(r"\d+"))
#: The runs of this process that somebody still holds, by the `run_id` of their rows.
RUNS: WeakValueDictionary[str, NativePipeline] = WeakValueDictionary()
#: The content of the dataset that trained each of these runs.
CONTENTS: WeakKeyDictionary[NativePipeline, str] = WeakKeyDictionary()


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
    computing = {key: options.pop(key, None) for key in ("n_jobs", "checkpoint", "progress")}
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
    contents: list[str] = []
    recipes = [recipe_of(pipeline, host, name=name, random_state=random_state, refit=refit, charts=charts) for pipeline in pipelines]
    if search is not None:
        recipes[0] |= host.recipe({"tuning": search.options()})
        records = [search.record()]
    else:
        text = json.dumps(recipes)
        sources = [materialized(one) for data in datasets for one in _each(data)]
        records = [{"dataset": record_of(source, text)} for source in sources]
        contents = [source.content_hash() for source in sources]
    for position, record in enumerate(records):  # The results name a dataset, so two datasets have two names.
        inner = record["dataset"]["dataset"]
        if any(inner["name"] == other["dataset"]["dataset"]["name"] for other in records[:position]):
            inner["name"] += f"_{position + 1}"
    runs = run_pipelines(records, recipes, host=host, methods_library_path=methods_library(), **computing)
    for position, run in enumerate(runs):  # Every recipe on the first dataset, then on the next one.
        manifest = run._record["results"]["manifest"]
        RUNS[manifest["run_id"]] = run
        if contents:
            CONTENTS[run] = contents[position // len(recipes)]
        if search is not None:
            for found in manifest["run"]["searches"]:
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
    dsl = {**host.recipe(root), "pipeline": host.recipe(kept)}
    dsl |= {"id": name} if name else {}
    dsl |= {"root_seed": seed} if seed is not None else {}
    return {"schema": SCHEMA, "dsl": dsl, "refit": refit is not False}


def _is_chart(step: Any) -> bool:
    keys = [step] if isinstance(step, str) else list(step) if isinstance(step, Mapping) else []
    return any(isinstance(key, str) and CHART.match(key) for key in keys)


def materialized(data: Any) -> SpectroDataset:
    """Read a dataset of the user."""
    from nirs4all.pipeline.dagml.dataset import _materialize_dataset

    if not isinstance(data, (str, Path, Mapping, tuple, np.ndarray, SpectroDataset, DatasetConfigs)):
        raise UnsupportedRecipe(f"Core does not read a `{type(data).__name__}` yet.")
    data = _materialize_dataset(str(data) if isinstance(data, Path) else data)
    if type(data) is not SpectroDataset or data.features_sources() != 1:
        raise UnsupportedRecipe("Core does not take several sources from Python yet.")
    return data


def names_in(run: NativePipeline, data: SpectroDataset) -> dict[int, str] | None:
    """The name that `run` has for each sample of `data`, or None when nobody can know them.

    A name of the user is the same sample in every dataset. A run without names numbered its rows, so
    it knows the rows of a dataset with the same content only.
    """
    samples = data._partition_samples()
    parts = sorted(part for part, ids in samples.items() if len(ids))
    numbers = np.concatenate([samples[part] for part in parts])
    order = np.argsort(numbers)
    generated = [GENERATED.format(row) for row in range(len(order))]
    if training_samples(run) <= set(generated):
        names = generated if CONTENTS.get(run) == data.content_hash() else None
    else:
        names, _ = _sample_ids(data, _metadata([data.metadata({"partition": part}) for part in parts], order), len(order), "")
        names = None if names == generated else names
    return None if names is None else {int(number): name for number, name in zip(numbers[order], names, strict=True)}


def training_samples(run: NativePipeline) -> set[str]:
    """The names of the samples that trained or chose the model of a run."""
    entries = run._record["training_outcome"]["training_influence"]["entries"]
    return {name for entry in entries for name in entry["physical_sample_ids"]}


def record_of(data: Any, recipe: str) -> dict[str, Any]:
    """Write a dataset of the user as the record of IO. `recipe` is the text of the recipes that read it."""
    data = materialized(data)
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
        options["origin_ids"] = [str(value) for value in _column(tables, repetition, order)]
    if data._groups_column is not None:
        options["groups"] = [str(value) for value in _column(tables, data._groups_column, order)]
    if y is not None:
        options |= {"y": y[order], "task_type": task, "target_names": ["y"] if y.ndim == 1 else [f"y{column}" for column in range(y.shape[1])]}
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


def _targets(data: SpectroDataset, parts: list[str], rows: list[int]) -> tuple[Any, str]:
    task = "classification" if data.is_classification else "regression"
    blocks = [np.asarray(data.y({"partition": part, "y": "raw" if data.is_classification else "numeric"})) for part in parts]
    if not any(len(block) for block in blocks):
        return None, task
    if [len(block) for block in blocks] != rows:
        raise UnsupportedRecipe("Core does not read a partition without targets yet.")
    return target_values(np.concatenate(blocks), data.is_classification), task


def target_values(y: np.ndarray, classification: bool) -> np.ndarray:
    """The targets as numbers, or the class labels as whole numbers or text."""
    y = y[:, 0] if y.ndim == 2 and y.shape[1] == 1 else y
    if y.dtype.kind == "f" and not np.isfinite(y).all():
        raise UnsupportedRecipe("Core does not read missing targets from Python yet.")
    if not classification:
        return y.astype(float)
    numbers = y.dtype.kind in "biuf" and bool((y == np.round(y)).all())
    return y.astype(int) if numbers else np.asarray(y.tolist(), dtype=str)


def _column(tables: list[DataFrame], name: str, order: np.ndarray) -> list[Any]:
    values = [value for table in tables for value in table[name].to_list()]
    return [values[row] for row in order]


def _metadata(tables: list[DataFrame], order: np.ndarray) -> dict[str, list[str | None]]:
    """The metadata columns as text, the form of a recipe that names a value."""
    if sum(len(table) for table in tables) != len(order):
        return {}
    names = [name for name in tables[0].columns if all(name in table.columns for table in tables)]
    columns = {str(name): _column(tables, name, order) for name in names}
    return {name: [None if value is None else str(value) for value in values] for name, values in columns.items()}


def _sample_ids(data: SpectroDataset, columns: dict[str, list[str | None]], rows: int, recipe: str) -> tuple[list[str], dict[str, list[str | None]]]:
    """The names of the samples: those of the user when they are unique, else their numbers."""
    ids = [GENERATED.format(row) for row in range(rows)]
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
