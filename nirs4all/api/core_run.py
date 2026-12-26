"""Run recipes on datasets with Core.

This module writes the two things that Core reads: the recipe in the language of DAG-ML, and the dataset as the
record of IO. Core does the rest: folds, variants, fits, selection, refit, scores and results. What Core does not
run yet raises `UnsupportedRecipe`; an error in the request raises its own error.
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Collection, Mapping, Sequence
from datetime import date
from itertools import pairwise, product
from pathlib import Path
from typing import TYPE_CHECKING, Any

import n4m
import numpy as np
import pandas as pd
from nirs4all_core import NativePipeline, RunResult, load_pipeline_definition, run_pipelines
from nirs4all_core import dataset as io_dataset
from nirs4all_core.methods import UnsupportedRecipe
from nirs4all_io import DataProvider, MultimodalDataset, band_positions, is_row_number, metadata_cells, name_samples
from nirs4all_io.multimodal import RaggedSeriesSource
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from nirs4all.core.logging import get_logger
from nirs4all.data import DatasetConfigs
from nirs4all.data.dataset import SpectroDataset
from nirs4all.data.inputs import read_dataset
from nirs4all.hosts import PythonHost

logger = get_logger(__name__)

SCHEMA = "dag-ml.pipeline-dsl.v1"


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
        options: The other options of `nirs4all.run`: `tuning`, `selection`, and `results_path`, a folder that gets one
            folder with the scores, the predictions and the model of each run.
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
    selection = options.pop("selection", None)
    computing = {key: options.pop(key, None) for key in ("n_jobs", "checkpoint", "progress")}
    if asked := [option for option, value in options.items() if value is not None]:
        raise UnsupportedRecipe(f"Core does not take the option `{asked[0]}` of `run`.")
    search = None
    if any(isinstance(data, DataProvider) and data._generate_view is not None for data in datasets):
        raise UnsupportedRecipe("Core reads the rows that a `DataProvider` makes once, and not other rows in each fold: remove `generate_view`.")
    datasets = [data.materialize() if isinstance(data, DataProvider) else data for data in datasets]
    pipelines = [read_recipe(pipeline) for pipeline in pipelines]
    if tuning is not None:
        from .core_tuning import Tuning

        if len(pipelines) != 1 or len(datasets) != 1:
            raise UnsupportedRecipe("`tuning` takes one recipe and one dataset.")
        search = Tuning(pipelines[0], datasets[0], tuning)
        pipelines = [{**_root(pipelines[0]), "pipeline": search.steps}]
    host = PythonHost()
    if any(isinstance(data, MultimodalDataset) for data in datasets):
        pipelines = [{**_root(pipeline), "pipeline": _named_columns(steps_of(pipeline), datasets)} for pipeline in pipelines]
    recipes = [recipe_of(pipeline, host, name=name, random_state=random_state, refit=refit, selection=selection) for pipeline in pipelines]
    if search is not None:
        recipes[0] |= host.recipe({"tuning": search.options})
    if search is not None and search.rows is not None:
        records = [search.rows]
    else:
        records = [item_of(one) for data in datasets for one in _each(data)]
    records = [{**record, "charts": charts, **(search.checkpoint if search is not None else {})} for record in records]
    try:
        runs = run_pipelines(records, recipes, source_id="", host=host, methods_library_path=methods_library(), workspace=workspace, results_path=results_path, trials=None if search is None else search.follow, **computing)
    except ValueError as error:
        if "could not convert string to float" in str(error) and (words := _words(datasets)):
            raise ValueError(f"{error}\n{words}") from error
        raise
    result = RunResult(runs)
    if search is not None:
        search.check(result.best_score)
    for warning in result.warnings:
        warnings.warn(warning, UserWarning, stacklevel=3)
    for notice in result.notices:
        logger.info(notice)
    result.artifacts_path = workspace
    for run in runs:
        _draw(run, workspace, visible)
    return result


def _folder(run: NativePipeline) -> str:
    """The identifier of a run as the name of a folder."""
    return str(run._record["results"]["manifest"]["run_id"]).replace(":", "-")


def _draw(run: NativePipeline, workspace: Path | None, visible: bool) -> None:
    """Draw the chart steps of a recipe in `charts/<run>/` of the workspace, and in windows when they are visible."""
    from nirs4all.visualization.core_charts import Chart
    from nirs4all.visualization.display import keep_or_close_figures

    for number, step in enumerate(run._record.get("charts", []), start=1):
        keyword, picture = step["keyword"], Chart(step["description"])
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


def read_recipe(pipeline: Any) -> Any:
    """The recipe of a JSON or YAML file, or of such a text, and the one that a workspace keeps. Another recipe comes back as it is."""
    if isinstance(pipeline, Mapping) and "dsl" in pipeline:
        if (schema := pipeline.get("schema", SCHEMA)) != SCHEMA:
            raise ValueError(f"The recipe has the schema {schema!r}, and this version reads {SCHEMA!r}.")
        beside = {key: value for key, value in pipeline.items() if key not in ("schema", "dsl")}
        return {**_root(pipeline["dsl"]), "pipeline": steps_of(pipeline["dsl"]), **beside}
    if not isinstance(pipeline, (str, Path)):
        return pipeline
    read = load_pipeline_definition(pipeline)
    if not isinstance(read.source, dict):
        return read.pipeline
    if "dsl" in read.source:
        return read_recipe(read.source)
    root = {key: value for key, value in read.source.items() if key != "_comment"}
    return {**root, "pipeline" if "pipeline" in root else "steps": read.pipeline}


def steps_of(pipeline: Any) -> list[Any]:
    """The steps of a recipe as the user wrote them."""
    if isinstance(pipeline, Mapping):
        if {"pipeline", "steps"} <= pipeline.keys():
            raise ValueError("A recipe has either 'steps' or 'pipeline', not both: they hold the same list of steps.")
        steps = pipeline.get("pipeline", pipeline.get("steps"))
    else:
        steps = [step for _, step in pipeline.steps] if isinstance(pipeline, Pipeline) else pipeline
    if not isinstance(steps, (list, tuple)):
        raise ValueError("A recipe is a list of steps, a mapping that has this list under `pipeline` or `steps`, or the path of a JSON or YAML file.")
    return [step for step in steps if step is not None]


def _root(pipeline: Any) -> dict[str, Any]:
    """What a recipe says beside its steps."""
    return {key: value for key, value in pipeline.items() if key not in ("pipeline", "steps", "name")} if isinstance(pipeline, Mapping) else {}


def _has_splitter(recipe: Any) -> bool:
    """Whether a recipe has a splitter at any level, for example inside a branch."""
    if isinstance(recipe, Mapping):
        return "split" in recipe or any(map(_has_splitter, recipe.values()))
    if isinstance(recipe, (list, tuple)):
        return any(map(_has_splitter, recipe))
    return not isinstance(recipe, (str, bytes)) and hasattr(recipe, "split") and not hasattr(recipe, "transform")


def recipe_of(pipeline: Any, host: Any, *, name: str = "", random_state: int | None = None, refit: Any = True, selection: Any = None) -> dict[str, Any]:
    """Write a recipe of the user in the language of DAG-ML."""
    root = _root(pipeline)
    written, own = root.pop("random_state", None), root.pop("selection", None)
    beside = {key: root.pop(key) for key in ("tuning", "generation") if root.get(key) is not None}
    kept = root.pop("refit", None)
    refit = kept if refit is True and kept is not None else refit
    selection = own if selection is None else selection
    seed = written if random_state is None else random_state
    dsl = {**host.recipe(root), "pipeline": host.recipe(steps_of(pipeline))}
    dsl |= {"id": name} if name else {}
    dsl |= {"root_seed": seed} if seed is not None else {}
    ranking = {} if selection is None else {"selection": dict(selection)}
    return {"schema": SCHEMA, "dsl": dsl, "refit": refit or False, **ranking, **host.recipe(beside)}


def names_in(run: NativePipeline, data: SpectroDataset) -> dict[Any, str] | None:
    """The name that `run` has for each sample of `data`, or None when nobody can know them.

    A name of the user is the same sample in every dataset. A run without names numbered its rows, so
    it knows the rows of a dataset with the same content only.
    """
    names, of_the_user = sample_names(data)
    if all(map(is_row_number, training_samples(run))):
        rows, _ = name_samples({}, [], len(names))
        try:
            same = run.trained_on(record_of(data))
        except UnsupportedRecipe:  # Core reads no such dataset, so it trained on another one.
            same = False
        return dict(zip(names, rows, strict=True)) if same else None
    return names if of_the_user else None


def sample_names(data: SpectroDataset) -> tuple[dict[Any, str], bool]:
    """The name that a run gives to each sample id of `data`, and whether the user gave these names. The others are numbers of rows."""
    names, _ = _named(data, _metadata(data.metadata(include_augmented=False)))
    return dict(zip(data.index_column("sample"), names, strict=False)), not all(map(is_row_number, names))


def training_samples(run: NativePipeline) -> set[str]:
    """The names of the samples that trained or chose the model of a run."""
    entries = run._record["training_outcome"]["training_influence"]["entries"]
    return {name for entry in entries for name in entry["physical_sample_ids"]}


def record_of(data: Any) -> dict[str, Any]:
    """Write a dataset of the user as the record of IO."""
    return in_text(item_of(data)["dataset"])


def in_text(record: dict[str, Any]) -> dict[str, Any]:
    """The same record without NumPy, for the functions of Core that take it as JSON."""
    inner = record["dataset"]
    return {**record, "dataset": {**inner, "sources": [{**source, "array": {**source["array"], "values": cells(source["array"]["values"])}} for source in inner["sources"]]}}


def cells(x: Any) -> list[Any]:
    """The rows of a matrix as a record has them, where None is a missing value."""
    x = np.asarray(x)
    if x.dtype.kind == "f" and np.isnan(x).any():
        x = np.where(np.isnan(x), None, x)
    return list(x.tolist())


def item_of(data: Any) -> dict[str, Any]:
    """Write a dataset for a run: its record, and the folds and the aggregation that it declares."""
    if isinstance(data, MultimodalDataset):
        return {"dataset": _multimodal(data)}
    data = materialized(data)
    copied = data.copied_rows
    rows = data.num_samples - len(copied)
    partitions = data.index_column("partition")[:rows]
    columns = _metadata(data.metadata(include_augmented=False))
    ids, metadata = _named(data, columns)
    options: dict[str, Any] = {"partitions": partitions, **_targets(data, rows)}
    blocks = ["train" if part == "val" else part for part in partitions]  # A sample can have rows in both.
    if (repetition := data.repetition) is not None:
        options["origin_ids"] = [f"{row} without {repetition}" if name is None else str(name) for name, row in zip(_column(columns, repetition), ids, strict=True)]
    elif (names := data.sample_name_column) is not None:
        _warn_about_shared_names(names, columns[names], partitions)
    if data.groups_column is not None:
        options["groups"] = _labels(columns, data.groups_column, blocks)
    if data.independent_unit_ids is not None:
        options["independent_unit_ids"] = _labels(columns, data.independent_unit_ids, blocks, alone=ids)
    # A transfer method names the rows of another partition with `target_partition`. No fold and no score has them.
    apart = sorted(set(partitions) - {"train", "val", "test", "predict"})
    kept = np.flatnonzero(~np.isin(partitions, apart))
    if apart:
        ids = [ids[row] for row in kept]
        metadata, options = _at(metadata, kept), _at(options, kept)
        copied = np.searchsorted(kept, copied)
    if len(copied):
        ids = _add_copies(copied, ids, metadata, options)
    if data.independent_unit_ids is not None:
        options["repetition_ids"] = ids
    described = source_bands(data)
    kept = np.concatenate([kept, np.arange(rows, data.num_samples)])
    spectra = data.x(concat_source=False)
    spectra = [block[kept] if apart else block for block in (spectra if isinstance(spectra, list) else [spectra])]
    sources = dict(zip((bands["name"] for bands in described), spectra, strict=True))
    built = io_dataset(sources, sample_ids=ids, name=data.name, metadata=metadata or None, representations=dict.fromkeys(sources, "tabular_numeric"), **bands_of(described), **options)
    item: dict[str, Any] = {"dataset": dict(built.to_dict())}
    for source in item["dataset"]["dataset"]["sources"]:  # A matrix goes to Core as it is, and not as text.
        source["array"]["values"] = sources[source["name"]]
    if apart:
        item["operands"] = {"domains": {part: {"mode": "partition", "rows": _rows_apart(data, part)} for part in apart}}
    if repetition is not None:
        item["repetition"] = repetition
    if data.aggregate:
        item["aggregate"] = _aggregate(data)
    if folds := [fold for fold in data.folds if len(fold[1])]:
        names = dict(zip(np.asarray(data.index_column("sample"))[kept].tolist(), ids, strict=True))
        if unknown := next(((number, lost) for number, fold in enumerate(folds) if (lost := {row for part in fold for row in part} - names.keys())), None):
            raise ValueError(f"The fold {unknown[0]} attached to the dataset has {len(unknown[1])} rows that the dataset does not have, as {next(iter(unknown[1]))}: `set_folds` takes the sample numbers of the dataset.")
        item["folds"] = [
            {"fold_id": f"fold{number}", "train_sample_ids": [names[row] for row in train], "validation_sample_ids": [names[row] for row in validation]}
            for number, (train, validation) in enumerate(folds)
        ]
    return item


def _at(columns: dict[str, Any], rows: np.ndarray) -> dict[str, Any]:
    """These rows of the columns of a record. The names of the targets and the task are no columns."""
    return {name: column[rows] if isinstance(column, np.ndarray) else [column[row] for row in rows] if isinstance(column, list) and name != "target_names" else column
            for name, column in columns.items()}


def _rows_apart(data: SpectroDataset, part: str) -> dict[str, list[float]]:
    x = np.asarray(data.x({"partition": part}, layout="2d", include_augmented=False), dtype=float)
    return {f"{part}:{row}": cells for row, cells in enumerate(x.tolist())}


def _named_columns(steps: list[Any], datasets: Sequence[Any]) -> list[Any]:
    """The recipe with the positions of the columns that a first `ColumnTransformer` names: a step reads no names."""
    tables = [{name: list(map(str, source.feature_names or [])) for name, source in data.sources.items()} for data in datasets if isinstance(data, MultimodalDataset)]
    if not tables or any(table != tables[0] for table in tables):
        return steps
    if len(tables[0]) == 1:
        (headers,) = tables[0].values()
        steps = _columns_by_position(steps, headers)
    for position, step in enumerate(steps):
        branch = step.get("branch") if isinstance(step, Mapping) else None
        if isinstance(branch, Mapping) and branch.get("by_source"):
            lanes = branch.get("steps")
            if isinstance(lanes, Mapping):
                lanes = {name: _columns_by_position(lane, tables[0].get(name, [])) if isinstance(lane, list) else lane for name, lane in lanes.items()}
            elif isinstance(lanes, list) and len(tables[0]) == 1:
                lanes = _columns_by_position(lanes, headers)
            steps = [*steps[:position], {**step, "branch": {**branch, "steps": lanes}}, *steps[position + 1 :]]
    return steps


def _columns_by_position(steps: list[Any], headers: Sequence[str]) -> list[Any]:
    """These steps, with the columns of a first `ColumnTransformer` by their positions."""
    first = 1 if steps and _has_splitter(steps[0]) else 0
    if len(steps) <= first or type(steps[first]) is not ColumnTransformer or not headers:
        return steps
    selector, names = steps[first], list(headers)

    def positions(columns: Any) -> Any:
        listed = [columns] if isinstance(columns, str) else list(columns) if isinstance(columns, (list, tuple)) else []
        if not listed or not all(isinstance(name, str) for name in listed):
            return columns
        if unknown := [name for name in listed if names.count(name) != 1]:
            raise ValueError(f"The ColumnTransformer names the columns {unknown}, which are not in the data once. Its columns are: {', '.join(names)}")
        return names.index(columns) if isinstance(columns, str) else [names.index(name) for name in listed]

    transformers = [(name, step, positions(columns)) for name, step, columns in selector.transformers]
    return [*steps[:first], clone(selector).set_params(transformers=transformers), *steps[first + 1 :]]


def _words(datasets: Sequence[Any]) -> str:
    """Which columns of the sources have words, for a step that needs numbers."""
    found = []
    for name, source in ((name, source) for data in datasets if isinstance(data, MultimodalDataset) for name, source in data.sources.items()):
        if not isinstance(source, RaggedSeriesSource) and source.values.dtype.kind in "UO":
            columns = [column for column, cells in enumerate(source.values.T) if any(isinstance(cell, str) for cell in cells)]
            found.append(f"{name!r} in the columns {', '.join(repr(source.feature_names[column] if source.feature_names else column) for column in columns)}")
    return f"Sources with words: {'; '.join(found)}. Turn them into numbers before this step, for example with a `ColumnTransformer` that holds a `OneHotEncoder`." if found else ""


def _multimodal(data: MultimodalDataset) -> dict[str, Any]:
    """The record of a dataset of IO, which already has names, sources and identities."""

    for name, source in data.sources.items():
        if isinstance(source, RaggedSeriesSource):
            raise UnsupportedRecipe(f"Core trains on sources with the same shape for each sample, and the series of the source `{name}` have different lengths. "
                                    "Give their summary as the source: `TensorSource(RaggedSeriesEncoder(roles.RaggedSummary(include_duration=False, include_presence=False)).fit_transform(source.values), "
                                    "source.sample_ids, representation_id=\"tabular_numeric\")`. It summarizes each series alone, so no fold learns from another.")
    record = dict(io_dataset(data).to_dict())
    if record["dataset"]["task_type"] == "classification" and data.y is not None and data.y.dtype.kind == "f":
        record["dataset"]["y"] = _array(target_values(data.y, True)["y"].reshape(data.y.shape))
    return record


def _array(values: Any) -> dict[str, Any]:
    """Whole numbers or texts as an array of the record."""
    array = np.asarray(values)
    return {"dtype": "int64" if array.dtype.kind in "iu" else array.dtype.str, "shape": list(array.shape), "values": array.tolist()}


def materialized(data: Any) -> SpectroDataset:
    """Read a dataset of the user."""
    if not isinstance(data, (SpectroDataset, str, Path, Mapping, tuple, np.ndarray, DatasetConfigs)):
        raise UnsupportedRecipe(f"Core does not read a `{type(data).__name__}` as a dataset.")
    return read_dataset(data)


def _aggregate(data: SpectroDataset) -> dict[str, Any]:
    if data.aggregate == "y":
        raise UnsupportedRecipe("Core joins the predictions of a sample by a metadata column, and not by the target: give the name of the column.")
    method = data.aggregate_method or ("vote" if data.is_classification else "mean")
    return {"column": data.aggregate, "method": method, "exclude_outliers": bool(data.aggregate_exclude_outliers)}


def source_bands(data: SpectroDataset) -> list[dict[str, Any]]:
    """The sources of a dataset without their values: the positions of their columns in a declared unit, or their names."""
    described, count = [], data.n_sources
    names = ["spectra"] if count == 1 else data.source_ids if len(data.source_ids) == count else [f"source_{number}" for number in range(count)]
    for number, name in enumerate(names):
        headers, unit = data.headers(number), data.header_unit(number)
        positions = band_positions(headers or []) if unit in ("nm", "cm-1") else None
        named = headers if positions is None and headers and all(headers) and len(set(headers)) == len(headers) else None
        described.append({
            "name": name, "axes": ["sample", "feature"], "shape": [None, int(np.atleast_1d(data.num_features)[number])], "feature_names": named,
            "axis_units": {"feature": unit} if positions else {}, "axis_coordinates": {"feature": positions} if positions else {},
        })
    return described


def bands_of(described: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The options that give the bands of these sources to a dataset of IO."""
    return {key: {source["name"]: source[key] for source in described if source[key]} for key in ("feature_names", "axis_units", "axis_coordinates")}


def take_columns(source: Mapping[str, Any], columns: np.ndarray) -> dict[str, Any]:
    """The bands of a source that keeps these columns."""
    names, positions = source["feature_names"], source["axis_coordinates"].get("feature")
    return {
        **source, "shape": [None, len(columns)], "feature_names": names and [names[column] for column in columns],
        "axis_coordinates": {"feature": [positions[column] for column in columns]} if positions else source["axis_coordinates"],
    }


def _add_copies(copied: np.ndarray, ids: list[str], metadata: dict[str, list[Any]], options: dict[str, Any]) -> list[str]:
    """The names of the rows with those of the copies after them. A copy has the target, the metadata and the group of its row."""
    columns: dict[str, Any]
    for columns in (metadata, options):
        for name, column in columns.items():
            if isinstance(column, np.ndarray):
                columns[name] = np.concatenate([column, column[copied]])
            elif isinstance(column, list) and name != "target_names":
                columns[name] = column + [column[row] for row in copied]
    options["copy_of"] = [None] * len(ids) + [ids[row] for row in copied]
    made = [f"{ids[row]}:copy{number}" for number, row in enumerate(copied)]
    if both := set(made) & set(ids):
        raise ValueError(f"The sample name {min(both)!r} is the one that a copy of a row gets: write another one.")
    return ids + made


def _targets(data: SpectroDataset, rows: int) -> dict[str, Any]:
    """The targets, and the task that the user declared: without one, the models of the recipe decide. The last rows can have no target."""
    classes = data.is_classification if data.task_type_declared else None
    task = {} if classes is None else {"task_type": "classification" if classes else "regression"}
    y = data.y({"y": "numeric" if classes is False else "raw"}, include_augmented=False)
    if not len(y):
        return task
    if len(y) < rows:
        y = np.concatenate([y.astype(object), np.full((rows - len(y), y.shape[1]), None)])
    return task | target_values(y, classes)


def target_values(y: np.ndarray, classification: bool | None) -> dict[str, Any]:
    """The targets as numbers or text, with the mask of the measured ones. Declared class labels are whole numbers or text, and None declares nothing."""
    y = y[:, 0] if y.ndim == 2 and y.shape[1] == 1 else y
    if y.dtype.kind == "M" or y.dtype == object and any(isinstance(cell, date) for cell in y.flat):  # Classes that are dates have a text.
        y = np.array(metadata_cells(list(y.flat)), dtype=object).reshape(y.shape)
    missing = pd.isna(y)
    if missing.any():
        y = np.where(missing, y[~missing][0] if not missing.all() else 0, y)
    y = np.asarray(y.tolist())
    names = {"target_names": ["y"] if y.ndim == 1 else [f"y{column}" for column in range(y.shape[1])]}
    mask = {"target_mask": ~missing} if missing.any() else {}
    numbers = y.dtype.kind in "biuf"
    whole = y.dtype.kind in "iu" or classification and numbers and bool((y == np.round(y)).all())
    if classification is not False and whole and y.size and np.abs(y.astype(float)).max() > 2**53:
        raise ValueError("A class label beyond 2**53 loses digits in a 64-bit number. Give the labels as text, and measured values as float.")
    if classification is False or classification is None and numbers:
        return {"y": y.astype(float), **names, **mask}
    return {"y": y.astype(int) if whole else np.asarray(y.tolist(), dtype=str), **names, **mask}


def _column(columns: dict[str, list[Any]], name: str) -> list[Any]:
    if name not in columns:
        raise ValueError(f"The dataset has no metadata column `{name}`. Its columns: {', '.join(columns) or 'none'}.")
    return columns[name]


def _unknown(name: str, partition: str) -> str:
    """The group of the rows of a partition that have no label."""
    return f"{partition} rows without {name}"


def _warn_about_shared_names(column: str, names: list[Any], partitions: list[str]) -> None:
    """Each row is a sample of its own when no partition has a name twice, and the same name can still be in two of them."""
    parts = {side: {name for name, part in zip(names, partitions, strict=True) if name is not None and (part == "train") == side} for side in (True, False)}
    if shared := parts[True] & parts[False]:
        warnings.warn(
            f"{len(shared)} name(s) of {column!r} are in the training data and in the test or validation data. If they are the same samples, "
            "the scores are too good. If the numbers restart in each file, the scores are right.",
            UserWarning, stacklevel=3,
        )


def _labels(columns: dict[str, list[Any]], name: str, partitions: list[str], alone: Sequence[str] | None = None) -> list[str]:
    """The sample or the group of each row. The rows of a partition without a label are one group, or the samples that `alone` names, and a warning says so."""
    cells = list(zip(_column(columns, name), partitions, strict=True))
    training = [value is None for value, part in cells if part == "train"]
    if any(training):
        warnings.warn(
            f"{sum(training)} of {len(training)} training rows have no label in {name!r}, so their sample or group is unknown. The folds keep them "
            "together as one block, but can separate them from labelled rows of the same sample or group. Fill in the labels, or remove these rows.",
            UserWarning, stacklevel=3,
        )
    if alone is not None:
        return [f"{row} without {name}" if value is None else str(value) for (value, _), row in zip(cells, alone, strict=True)]
    return [_unknown(name, part) if value is None else str(value) for value, part in cells]


def read_cells(cells: Any) -> list[Any]:
    """The cells of a metadata column, or class names: a number, a truth value, a text or None. NumPy writes a missing text as "nan"."""
    return [None if cell in ("nan", "NaN") else cell for cell in metadata_cells(cells)]


def _metadata(table: pd.DataFrame) -> dict[str, list[Any]]:
    """The metadata columns of a record."""
    return {str(name): read_cells(cells.tolist()) for name, cells in table.items()}


def _named(data: SpectroDataset, columns: dict[str, list[Any]]) -> tuple[list[str], dict[str, list[Any]]]:
    """The names of the rows without the copies, and the metadata columns of the record. IO gives both, unless the user gave sample ids."""
    own = data.index_column("sample")[: data.num_samples - len(data.copied_rows)]
    identity = [data.identity_columns.get("observation_id"), data.identity_columns.get("sample_id"), "sample_id"]
    names, metadata = name_samples(columns, [name for name in identity if name], len(own))
    return names if own == list(range(len(own))) else [str(name) for name in own], metadata
