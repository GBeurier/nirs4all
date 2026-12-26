"""Run recipes on datasets with Core.

This module writes the two things that Core reads: the recipe in the language of DAG-ML, and the dataset as the
record of IO. Core does the rest: folds, variants, fits, selection, refit, scores and results. What Core does not
run yet raises `UnsupportedRecipe`; an error in the request raises its own error.
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any
from weakref import WeakKeyDictionary

import n4m
import numpy as np
import pandas as pd
from nirs4all_core import NativePipeline, RunResult, recipe_makes_folds, run_pipelines
from nirs4all_core import dataset as io_dataset
from nirs4all_core.methods import UnsupportedRecipe
from nirs4all_io import MultimodalDataset, name_samples
from nirs4all_io.multimodal import RaggedSeriesSource

from nirs4all.core.logging import get_logger
from nirs4all.data import DatasetConfigs
from nirs4all.data.dataset import SpectroDataset
from nirs4all.hosts import PythonHost
from nirs4all.pipeline.config.pipeline_config import PipelineConfigs

if TYPE_CHECKING:
    from polars import DataFrame

logger = get_logger(__name__)

SCHEMA = "dag-ml.pipeline-dsl.v1"
#: The content of the dataset that trained each run of this process that somebody still holds.
CONTENTS: WeakKeyDictionary[NativePipeline, str | None] = WeakKeyDictionary()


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
    visible: bool = False,
    workspace: Path | None = None,
) -> RunResult:
    """Run each recipe on each dataset, and save the runs in `workspace` when one is given.

    Args:
        pipelines: The recipes.
        datasets: The datasets.
        options: The other options of `nirs4all.run`: `tuning`, and `results_path`, a folder that gets one folder with
            the scores, the predictions and the model of each run.
        name: The name of the recipes.
        random_state: The seed of the runs.
        refit: `True`, `False`, or what the final models are, as `{"top_k": 3}`.
        charts: Whether the chart steps draw. Their pictures go to `charts/` of the workspace.
        visible: Whether they also open a window.
        workspace: The folder that keeps the runs.

    Raises:
        UnsupportedRecipe: Core does not run this request yet.
    """
    options = dict(options or {})
    tuning, results_path = options.pop("tuning", None), options.pop("results_path", None)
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
    recipes = [recipe_of(pipeline, host, name=name, random_state=random_state, refit=refit) for pipeline in pipelines]
    if search is not None:
        recipes[0] |= host.recipe({"tuning": search.options})
    if search is not None and search.rows is not None:
        records = [search.rows]
    else:
        splits = {recipe_makes_folds(recipe, methods_library_path=methods_library(), host=host) for recipe in recipes}
        records = [item_of(one, splits) for data in datasets for one in _each(data)]
    contents = [record.pop("content", None) for record in records]
    records = [{**record, "charts": charts, **(search.checkpoint if search is not None else {})} for record in records]
    runs = run_pipelines(records, recipes, source_id="", host=host, methods_library_path=methods_library(), workspace=workspace, results_path=results_path, **computing)
    for position, run in enumerate(runs):  # Every recipe on the first dataset, then on the next one.
        CONTENTS[run] = contents[position // len(recipes)]
    result = RunResult(runs)
    if search is not None:
        search.check(result.best_score)
    for warning in result.warnings:
        warnings.warn(warning, UserWarning, stacklevel=2)
    for notice in result.notices:
        logger.info(notice)
    result.artifacts_path = workspace
    for position, run in enumerate(runs):
        _draw(run, records[position // len(recipes)]["dataset"], workspace, visible)
    return result


def _folder(run: NativePipeline) -> str:
    """The identifier of a run as the name of a folder."""
    return str(run._record["results"]["manifest"]["run_id"]).replace(":", "-")


def _draw(run: NativePipeline, record: dict[str, Any], workspace: Path | None, visible: bool) -> None:
    """Draw the chart steps of a recipe in `charts/<run>/` of the workspace, and in windows when they are visible."""
    from nirs4all_core import chart

    from nirs4all.data.core_record import _array
    from nirs4all.visualization.core_charts import Chart
    from nirs4all.visualization.display import keep_or_close_figures

    for number, step in enumerate(run._record["results"]["manifest"]["run"].get("charts", []), start=1):
        keyword, column = step["keyword"], step["column"]
        shown = {**record, "dataset": {**record["dataset"], "sources": [
            {**source, "array": {**source["array"], "values": np.asarray(source["array"]["values"]).tolist()}} for source in record["dataset"]["sources"]]}}
        if column is not None:  # This metadata column gives the colours.
            inner = shown["dataset"]
            shown = {**record, "dataset": {**inner, "y": _array([[str(value)] for value in inner["metadata"][column]]), "target_names": [column], "task_type": "classification", "target_mask": None}}
        picture = Chart(chart(step["chart"], run, shown))
        file = None if workspace is None else Path(workspace) / "charts" / _folder(run) / f"{number:02d}_{keyword}.png"
        if visible or "3d" in keyword:  # Core has no drawing in three dimensions.
            figure = picture.figure(projection="3d" if "3d" in keyword else None)
            if file is not None:
                file.parent.mkdir(parents=True, exist_ok=True)
                figure.savefig(file, dpi=150, bbox_inches="tight")
            keep_or_close_figures(figure, visible=visible, figure_refs=[])
        elif file is not None:
            picture.save(file)


def _each(data: Any) -> list[Any]:
    """The datasets of a configuration, which can name several."""
    if isinstance(data, DatasetConfigs) and len(data.configs) > 1:
        return [data.get_dataset_at(position) for position in range(len(data.configs))]
    return [data]


def steps_of(pipeline: Any) -> list[Any]:
    """The steps of a recipe as the user wrote them."""
    if isinstance(pipeline, Mapping) and {"steps", "pipeline"} <= pipeline.keys():
        raise ValueError("A recipe has either 'steps' or 'pipeline', not both.")
    steps = pipeline.original_template if isinstance(pipeline, PipelineConfigs) else PipelineConfigs._load_steps(str(pipeline) if isinstance(pipeline, Path) else pipeline)
    return [step for step in steps if step is not None]


def recipe_of(pipeline: Any, host: Any, *, name: str = "", random_state: int | None = None, refit: Any = True) -> dict[str, Any]:
    """Write a recipe of the user in the language of DAG-ML."""
    root = {key: value for key, value in pipeline.items() if key not in ("pipeline", "steps", "name")} if isinstance(pipeline, Mapping) else {}
    seed = root.pop("random_state", None) if random_state is None else random_state
    dsl = {**host.recipe(root), "pipeline": host.recipe(steps_of(pipeline))}
    dsl |= {"id": name} if name else {}
    dsl |= {"root_seed": seed} if seed is not None else {}
    return {"schema": SCHEMA, "dsl": dsl, "refit": refit or False}


def names_in(run: NativePipeline, data: SpectroDataset) -> dict[int, str] | None:
    """The name that `run` has for each sample of `data`, or None when nobody can know them.

    A name of the user is the same sample in every dataset. A run without names numbered its rows, so
    it knows the rows of a dataset with the same content only.
    """
    samples = data._partition_samples()
    parts = sorted(part for part, ids in samples.items() if len(ids))
    numbers = np.concatenate([samples[part] for part in parts])
    order = np.argsort(numbers)
    generated, _ = name_samples({}, [], len(order))
    if training_samples(run) <= set(generated):
        names = generated if CONTENTS.get(run) == data.content_hash() else None
    else:
        columns = _metadata([data.metadata({"partition": part}) for part in parts], [len(samples[part]) for part in parts], order)
        names, _ = _named(data, columns, len(order))
        names = None if names == generated else names
    return None if names is None else {int(number): name for number, name in zip(numbers[order], names, strict=True)}


def training_samples(run: NativePipeline) -> set[str]:
    """The names of the samples that trained or chose the model of a run."""
    entries = run._record["training_outcome"]["training_influence"]["entries"]
    return {name for entry in entries for name in entry["physical_sample_ids"]}


def record_of(data: Any) -> dict[str, Any]:
    """Write a dataset of the user as the record of IO."""
    record = item_of(data)["dataset"]
    for source in record["dataset"]["sources"]:
        source["array"]["values"] = np.asarray(source["array"]["values"]).tolist()
    return dict(record)


def item_of(data: Any, splits: Collection[bool] = (False,)) -> dict[str, Any]:
    """Write a dataset for a run: its record, and the folds and the aggregation that it declares.

    Args:
        data: The dataset, or what makes one.
        splits: Whether each of these recipes has a splitter, which wins over the folds of the dataset.
    """
    if isinstance(data, MultimodalDataset):
        return {"dataset": _multimodal(data)}
    data = materialized(data)
    samples = {part: ids for part, ids in data._partition_samples().items() if len(ids)}
    if unknown := sorted(set(samples) - {"train", "val", "test", "predict"}):
        raise UnsupportedRecipe(f"Core reads the partitions `train`, `val`, `test` and `predict`, and not `{unknown[0]}`.")
    folds = [fold for fold in data.folds if len(fold[1])]
    if len(set(splits)) == 2 and (folds or "val" in samples):
        raise UnsupportedRecipe("The dataset has its own folds or validation rows, and only some of the recipes have a splitter: run these recipes apart.")
    if True in splits and "val" in samples:  # The splitter makes the validation rows.
        held = samples.pop("val")
        if "test" in samples:
            warnings.warn(f"The {len(held)} rows of the partition `val` are not used: the splitter of the pipeline decides.", UserWarning, stacklevel=2)
        else:
            samples["test"] = held
    if any(len(data.features_processings(source)) > 1 for source in range(data.features_sources())):
        raise UnsupportedRecipe("Core reads the raw features only.")
    # The rows keep the order in which the user gave them.
    parts = sorted(samples)
    rows = np.concatenate([samples[part] for part in parts])
    order, counts = np.argsort(rows), [len(samples[part]) for part in parts]
    columns = _metadata([data.metadata({"partition": part}) for part in parts], counts, order)
    ids, metadata = _named(data, columns, len(order))
    options: dict[str, Any] = {"partitions": np.repeat(["train" if part == "val" else part for part in parts], counts)[order].tolist()}
    if (repetition := data.repetition) is not None:
        options["origin_ids"] = _column(columns, repetition)
    if data._groups_column is not None:
        options["groups"] = _column(columns, data._groups_column)
    options |= _targets(data, parts, counts, order)
    sources, axes = _sources(data, parts, order)
    built = io_dataset(sources, sample_ids=ids, name=data.name, metadata=metadata or None, representations=dict.fromkeys(sources, "tabular_numeric"), **axes, **options)
    item: dict[str, Any] = {"dataset": dict(built.to_dict()), "content": data.content_hash()}
    for source in item["dataset"]["dataset"]["sources"]:  # A matrix goes to Core as it is, and not as text.
        source["array"]["values"] = np.ascontiguousarray(sources[source["name"]])
    if data.aggregate:
        item["aggregate"] = _aggregate(data)
    names = dict(zip(rows[order].tolist(), ids, strict=True))
    if folds and (True in splits or "val" in samples):
        winner = "the splitter of the pipeline" if True in splits else "the declared validation partition"
        warnings.warn(f"The {len(folds)} folds attached to the dataset with set_folds are not used: {winner} decides.", UserWarning, stacklevel=2)
        folds = []
    if "val" in samples:  # One fixed holdout, which the final model does not learn from either.
        folds, item["refit_scope"] = [(samples["train"], samples["val"])], "holdout_train"
    if folds:
        item["folds"] = [
            {"fold_id": f"fold{number}", "train_sample_ids": [names[int(row)] for row in train], "validation_sample_ids": [names[int(row)] for row in validation]}
            for number, (train, validation) in enumerate(folds)
        ]
    return item


def _multimodal(data: MultimodalDataset) -> dict[str, Any]:
    """The record of a dataset of IO, which already has names, sources and identities."""
    for name, source in data.sources.items():
        if isinstance(source, RaggedSeriesSource) or source.values.ndim != 2 or source.values.dtype.kind not in "fiu" or not np.all(source.presence_mask):
            raise UnsupportedRecipe(f"Core trains on sources with one full row of numbers for each sample, and the source `{name}` has none.")
        finite(source.values)
    return dict(io_dataset(data).to_dict())


def materialized(data: Any) -> SpectroDataset:
    """Read a dataset of the user."""
    from nirs4all.pipeline.dagml.dataset import _materialize_dataset

    if isinstance(data, SpectroDataset):
        data.check_row_counts()
    elif isinstance(data, (str, Path, Mapping, tuple, np.ndarray, DatasetConfigs)):
        data = _materialize_dataset(str(data) if isinstance(data, Path) else data)
    if type(data) is not SpectroDataset:
        raise UnsupportedRecipe(f"Core does not read a `{type(data).__name__}` yet.")
    return data


def _aggregate(data: SpectroDataset) -> dict[str, Any]:
    if data.aggregate == "y":
        raise UnsupportedRecipe("Core joins the predictions of a sample by a metadata column, and not by the target: give the name of the column.")
    method = data.aggregate_method or ("vote" if data.is_classification else "mean")
    return {"column": data.aggregate, "method": method, "exclude_outliers": bool(data.aggregate_exclude_outliers)}


def _sources(data: SpectroDataset, parts: list[str], order: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """The features of each source, with their positions and unit when the user gave them."""
    blocks = [data.x({"partition": part}, layout="2d", concat_source=False) for part in parts]
    blocks = [block if isinstance(block, list) else [block] for block in blocks]
    names = ["spectra"] if len(blocks[0]) == 1 else [f"source_{number}" for number in range(len(blocks[0]))]
    sources, units, coordinates = {}, {}, {}
    for number, name in enumerate(names):
        x = np.concatenate([np.asarray(block[number], dtype=float) for block in blocks])
        if len(x) != len(order):
            raise UnsupportedRecipe("Core does not read a dataset that already has augmented or excluded rows.")
        sources[name] = finite(x[order])
        unit, headers = str(data.header_unit(number)), data.headers(number) or []
        if unit in ("nm", "cm-1") and data.header_unit_recorded(number) and len(headers) == x.shape[1]:
            try:
                coordinates[name] = {"feature": [float(header) for header in headers]}
            except ValueError:  # Names, and not positions.
                continue
            units[name] = {"feature": unit}
    return sources, {"axis_units": units, "axis_coordinates": coordinates}


def finite(x: np.ndarray) -> np.ndarray:
    if not np.isfinite(x).all():
        raise UnsupportedRecipe("Core does not read features with missing values yet.")
    return x


def _targets(data: SpectroDataset, parts: list[str], counts: list[int], order: np.ndarray) -> dict[str, Any]:
    """The targets and the task. A partition can have no target at all."""
    classes = data.is_classification
    task = {"task_type": "classification" if classes else "regression"}
    blocks = [np.asarray(data.y({"partition": part, "y": "raw" if classes else "numeric"})) for part in parts]
    if not (known := [block for block in blocks if len(block)]):
        return task
    if any(len(block) not in (0, count) for block, count in zip(blocks, counts, strict=True)):
        raise UnsupportedRecipe("Core does not read a dataset that already has augmented or excluded rows.")
    blocks = [block if len(block) else np.full((count, *known[0].shape[1:]), None) for block, count in zip(blocks, counts, strict=True)]
    return task | target_values(np.concatenate(blocks)[order], classes)


def target_values(y: np.ndarray, classification: bool) -> dict[str, Any]:
    """The targets as numbers, or the class labels as whole numbers or text, with the mask of the measured ones."""
    y = y[:, 0] if y.ndim == 2 and y.shape[1] == 1 else y
    missing = pd.isna(y)
    if missing.any():
        y = np.where(missing, y[~missing][0] if not missing.all() else 0, y)
        y = np.asarray(y.tolist())
    names = {"target_names": ["y"] if y.ndim == 1 else [f"y{column}" for column in range(y.shape[1])]}
    mask = {"target_mask": ~missing} if missing.any() else {}
    if not classification:
        return {"y": y.astype(float), **names, **mask}
    numbers = y.dtype.kind in "biuf" and bool((y == np.round(y)).all())
    return {"y": y.astype(int) if numbers else np.asarray(y.tolist(), dtype=str), **names, **mask}


def _column(columns: dict[str, list[str | None]], name: str) -> list[str]:
    if name not in columns:
        raise ValueError(f"The dataset has no metadata column `{name}`. Its columns: {', '.join(columns) or 'none'}.")
    return [str(value) for value in columns[name]]


def _metadata(tables: list[DataFrame], counts: list[int], order: np.ndarray) -> dict[str, list[str | None]]:
    """The metadata columns as text, the form of a recipe that names a value. A partition can have none."""
    columns: dict[str, list[str | None]] = {}
    for name in dict.fromkeys(name for table in tables for name in table.columns):
        cells = [table[name].to_list() if name in table.columns and len(table) else [None] * count for table, count in zip(tables, counts, strict=True)]
        values = [value for part in cells for value in part]
        columns[str(name)] = [None if (value := values[row]) is None or value != value or str(value).strip() == "" else str(value) for row in order]
    return columns


def _named(data: SpectroDataset, columns: dict[str, list[str | None]], rows: int) -> tuple[list[str], dict[str, list[str | None]]]:
    """The names of the samples, and the metadata columns of the record. IO gives both."""
    identity = [data.identity_columns.get("observation_id"), data.identity_columns.get("sample_id"), "sample_id"]
    return name_samples(columns, [name for name in identity if name], rows)
