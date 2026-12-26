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
from nirs4all_io import DataProvider, MultimodalDataset, is_row_number, metadata_cells, name_samples
from nirs4all_io.multimodal import RaggedSeriesSource
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from nirs4all.core.logging import get_logger
from nirs4all.data import DatasetConfigs
from nirs4all.data.dataset import SpectroDataset
from nirs4all.data.inputs import read_dataset
from nirs4all.hosts import PythonHost

if TYPE_CHECKING:
    from polars import DataFrame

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
    written = [steps_of(pipeline) for pipeline in pipelines]
    for data in datasets:
        if isinstance(data, MultimodalDataset):
            _refuse_sources(data, written)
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
    failed = {(entry["dataset"], entry["pipeline"]) for entry in runs.failed}
    places = [place for place in product(range(len(records)), range(len(recipes))) if place not in failed]
    for (position, _), run in zip(places, runs, strict=True):
        _draw(run, records[position]["dataset"], workspace, visible)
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
            {**source, "array": {**source["array"], "values": cells(source["array"]["values"])}} for source in record["dataset"]["sources"]]}}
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


def read_recipe(pipeline: Any) -> Any:
    """The recipe of a JSON or YAML file, or of such a text. Another recipe comes back as it is."""
    if not isinstance(pipeline, (str, Path)):
        return pipeline
    read = load_pipeline_definition(pipeline)
    if not isinstance(read.source, dict):
        return read.pipeline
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
    selection = own if selection is None else selection
    seed = written if random_state is None else random_state
    dsl = {**host.recipe(root), "pipeline": host.recipe(steps_of(pipeline))}
    dsl |= {"id": name} if name else {}
    dsl |= {"root_seed": seed} if seed is not None else {}
    ranking = {} if selection is None else {"selection": dict(selection)}
    return {"schema": SCHEMA, "dsl": dsl, "refit": refit or False, **ranking}


def names_in(run: NativePipeline, data: SpectroDataset) -> dict[int, str] | None:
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


def sample_names(data: SpectroDataset) -> tuple[dict[int, str], bool]:
    """The name that a run gives to each sample of `data`, and whether the user gave these names. The others are numbers of rows."""
    samples = data._partition_samples()
    parts = sorted(part for part, ids in samples.items() if len(ids))
    numbers = np.concatenate([samples[part] for part in parts])
    order = np.argsort(numbers)
    columns = _metadata([data.metadata({"partition": part}, include_augmented=False) for part in parts], [len(samples[part]) for part in parts], order)
    names, _ = _named(data, columns, len(order))
    return {int(number): name for number, name in zip(numbers[order], names, strict=True)}, not all(map(is_row_number, names))


def training_samples(run: NativePipeline) -> set[str]:
    """The names of the samples that trained or chose the model of a run."""
    entries = run._record["training_outcome"]["training_influence"]["entries"]
    return {name for entry in entries for name in entry["physical_sample_ids"]}


def record_of(data: Any, *, new_rows: bool = False) -> dict[str, Any]:
    """Write a dataset of the user as the record of IO. The bands of `new_rows` are those of `source_bands`."""
    data = data if isinstance(data, MultimodalDataset) else materialized(data)
    record = item_of(data)["dataset"]
    if new_rows and isinstance(data, SpectroDataset):
        for source, bands in zip(record["dataset"]["sources"], source_bands(data, new_rows=True), strict=True):
            source["axis_units"] = bands["axis_units"]
    for source in record["dataset"]["sources"]:
        source["array"]["values"] = cells(source["array"]["values"])
    return dict(record)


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
    samples = {part: ids for part, ids in data._partition_samples().items() if len(ids)}
    apart = {part: samples.pop(part) for part in sorted(set(samples) - {"train", "val", "test", "predict"})}
    if any(len(data.features_processings(source)) > 1 for source in range(data.features_sources())):
        raise UnsupportedRecipe("Core reads the raw features only.")
    # The rows keep the order in which the user gave them.
    parts = sorted(samples)
    rows = np.concatenate([samples[part] for part in parts])
    order, counts = np.argsort(rows), [len(samples[part]) for part in parts]
    columns = _metadata([data.metadata({"partition": part}, include_augmented=False) for part in parts], counts, order)
    for name in {data.repetition, data.groups_column} & set(columns):  # NumPy writes a missing name of a text array as "nan".
        columns[name] = [None if value in ("nan", "NaN") else value for value in columns[name]]
    ids, metadata = _named(data, columns, len(order))
    options: dict[str, Any] = {"partitions": np.repeat(parts, counts)[order].tolist()}
    blocks = ["train" if part == "val" else part for part in options["partitions"]]  # A sample can have rows in both.
    if (repetition := data.repetition) is not None:
        options["origin_ids"] = _labels(columns, repetition, blocks, alone=ids)
        if None in columns[repetition] and data.groups_column is None:  # They can be scans of one sample.
            options["groups"] = [_unknown(repetition, part) if name is None else str(name) for name, part in zip(columns[repetition], blocks, strict=True)]
    if data.groups_column is not None:
        options["groups"] = _labels(columns, data.groups_column, blocks)
    options |= _targets(data, parts, counts, order)
    sources, axes = _sources(data, parts, order)
    names = dict(zip(rows[order].tolist(), ids, strict=True))
    ids = [*ids, *_add_copies(data, names, metadata, options, sources)]
    built = io_dataset(sources, sample_ids=ids, name=data.name, metadata=metadata or None, representations=dict.fromkeys(sources, "tabular_numeric"), **axes, **options)
    item: dict[str, Any] = {"dataset": dict(built.to_dict())}
    for source in item["dataset"]["dataset"]["sources"]:  # A matrix goes to Core as it is, and not as text.
        source["array"]["values"] = np.ascontiguousarray(sources[source["name"]])
    if apart:  # A transfer method names these rows with `target_partition`. No fold and no score has them.
        item["operands"] = {"domains": {part: {"mode": "partition", "rows": _rows_apart(data, part)} for part in apart}}
    if data.aggregate:
        item["aggregate"] = _aggregate(data)
    if folds := [fold for fold in data.folds if len(fold[1])]:
        if unknown := next(((number, lost) for number, fold in enumerate(folds) if (lost := sorted({int(row) for part in fold for row in part} - names.keys()))), None):
            raise ValueError(f"The fold {unknown[0]} attached to the dataset has {len(unknown[1])} rows that the dataset does not have, as {unknown[1][0]}: `set_folds` takes the sample numbers of the dataset.")
        item["folds"] = [
            {"fold_id": f"fold{number}", "train_sample_ids": [names[int(row)] for row in train], "validation_sample_ids": [names[int(row)] for row in validation]}
            for number, (train, validation) in enumerate(folds)
        ]
    return item


def _rows_apart(data: SpectroDataset, part: str) -> dict[str, list[float]]:
    x = np.asarray(data.x({"partition": part}, layout="2d", include_augmented=False), dtype=float)
    return {f"{part}:{row}": cells for row, cells in enumerate(x.tolist())}


def _refuse_sources(data: MultimodalDataset, recipes: Sequence[Sequence[Any]]) -> None:
    """Refuse what recipes ask of named sources and Core does not do yet."""
    observed = data.target_mask
    if observed is not None and observed.ndim == 2 and np.any(observed.any(axis=1) != observed.all(axis=1)):
        raise UnsupportedRecipe("Core trains one model on all the targets, and some samples have a part of them only: run each target apart.")
    for steps in recipes:
        if data.groups is not None and not _has_splitter(steps):
            raise UnsupportedRecipe("The samples have groups: give a splitter that keeps each group in one fold, as `GroupKFold`.")
        for step, after in pairwise(steps):
            branch = step.get("branch") if isinstance(step, Mapping) else None
            if isinstance(branch, Mapping) and branch.get("missing_source_policy") == "zero_with_indicator" and isinstance(after, Mapping) and after.get("merge") == "predictions":
                raise UnsupportedRecipe("Core has no prediction of a model for a sample without its source: join the features of the sources, with one model after them.")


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
    from nirs4all.data.core_record import _array

    if getattr(data, "_generated_view_store", None) is not None:
        raise UnsupportedRecipe("Core reads the rows that a `DataProvider` makes once, and not other rows in each fold.")
    for name, source in data.sources.items():
        if isinstance(source, RaggedSeriesSource):
            raise UnsupportedRecipe(f"Core trains on sources with the same shape for each sample, and the series of the source `{name}` have different lengths. "
                                    "Give their summary as the source: `TensorSource(RaggedSeriesEncoder(roles.RaggedSummary(include_duration=False)).fit_transform(source.values), "
                                    "source.sample_ids, representation_id=\"tabular_numeric\")`. It summarizes each series alone, so no fold learns from another.")
    record = dict(io_dataset(data).to_dict())
    if record["dataset"]["task_type"] == "classification" and data.y is not None and data.y.dtype.kind == "f":
        record["dataset"]["y"] = _array(target_values(data.y, True)["y"].reshape(data.y.shape))
    return record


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


def _sources(data: SpectroDataset, parts: list[str], order: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """The features of each source, with their positions and unit when the user gave them."""
    blocks = [data.x({"partition": part}, layout="2d", concat_source=False, include_augmented=False) for part in parts]
    blocks = [block if isinstance(block, list) else [block] for block in blocks]
    described, sources = source_bands(data), {}
    for number, bands in enumerate(described):
        x = np.concatenate([np.asarray(block[number], dtype=float) for block in blocks])
        if len(x) != len(order):
            raise UnsupportedRecipe("Core does not read a dataset that already has excluded rows: write the filter in the recipe, with `exclude`.")
        sources[bands["name"]] = x[order]
    return sources, bands_of(described)


def source_bands(data: SpectroDataset, *, new_rows: bool = False) -> list[dict[str, Any]]:
    """The sources of a dataset without their values: the positions of their columns and the unit, or their names.

    A file that declares no unit is read as cm-1, so a unit of the training may be a guess. The numbers of `new_rows`
    are compared alone, without their unit.
    """
    from nirs4all.data.bands import dataset_bands

    known, described, count = dataset_bands(data) or [], [], len(data._features.sources)
    names = ["spectra"] if count == 1 else data.source_ids if len(data.source_ids) == count else [f"source_{number}" for number in range(count)]
    for number, source in enumerate(data._features.sources):
        width, unit, headers = source.num_features, str(data.header_unit(number)), data.headers(number) or []
        bands: dict[str, Any] = {
            "name": names[number], "axes": ["sample", "feature"], "shape": [None, width],
            "feature_names": None, "axis_units": {}, "axis_coordinates": {},
        }
        described.append(bands)
        if len(headers) != width:
            continue
        try:
            coordinates = [float(header) for header in headers]
        except ValueError:  # Names, and not positions.
            coordinates = []
        if coordinates and unit in ("nm", "cm-1") and data.header_unit_recorded(number):
            bands["axis_coordinates"] = {"feature": coordinates}
            bands["axis_units"] = {} if new_rows else {"feature": unit}
        elif known and known[number]["names"] and all(headers) and len(set(headers)) == width:
            bands["feature_names"] = [str(header) for header in headers]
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


def _add_copies(data: SpectroDataset, names: dict[int, str], metadata: dict[str, list[Any]], options: dict[str, Any], sources: dict[str, np.ndarray]) -> list[str]:
    """Add the rows of `augment_samples` after the others and name them. Each one has the target, the metadata and the group of the row that it copies."""
    copies = data._indexer.get_augmented_for_origins(list(names)).tolist()
    if not copies:
        return []
    places = {row: place for place, row in enumerate(names)}
    copied = [places[row] for row in data._indexer.get_origins_for_samples(copies)]
    spectra = data.x_rows(copies, layout="2d", concat_source=False)
    for name, x in zip(sources, spectra if isinstance(spectra, list) else [spectra], strict=True):
        sources[name] = np.concatenate([sources[name], np.asarray(x, dtype=float)])
    for columns in (metadata, options):
        for name, cells in columns.items():
            if isinstance(cells, np.ndarray):
                columns[name] = np.concatenate([cells, cells[copied]])
            elif isinstance(cells, list) and name != "target_names":
                columns[name] = cells + [cells[place] for place in copied]
    ids = list(names.values())
    options["copy_of"] = [None] * len(ids) + [ids[place] for place in copied]
    made = [f"{ids[place]}:copy{number}" for number, place in enumerate(copied)]
    if both := set(made) & set(ids):
        raise ValueError(f"The sample name {min(both)!r} is the one that a copy of a row gets: write another one.")
    return made


def _targets(data: SpectroDataset, parts: list[str], counts: list[int], order: np.ndarray) -> dict[str, Any]:
    """The targets, and the task that the user declared: without one, the models of the recipe decide. A partition can have no target at all."""
    classes = data.is_classification if data._targets._task_type_forced else None
    task = {} if classes is None else {"task_type": "classification" if classes else "regression"}
    blocks = [np.asarray(data.y({"partition": part, "y": "raw"}, include_augmented=False)) for part in parts]
    if not (known := [block for block in blocks if len(block)]):
        return task
    if any(len(block) not in (0, count) for block, count in zip(blocks, counts, strict=True)):
        raise UnsupportedRecipe("Core does not read a dataset that already has excluded rows: write the filter in the recipe, with `exclude`.")
    if classes is None and data._targets.refuse_missing:
        data._targets.refuse_unread()
    if classes is False:  # Numbers written as text. A warning names each cell that is no number.
        before = {"test": counts[parts.index("train")] if "train" in parts else 0}
        blocks = [data._targets._read_measurements(block, before.get(part, 0)) if len(block) else block for part, block in zip(parts, blocks, strict=True)]
    blocks = [block if len(block) else np.full((count, *known[0].shape[1:]), None) for block, count in zip(blocks, counts, strict=True)]
    return task | target_values(np.concatenate(blocks)[order], classes)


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


def _unknown(name: str, partition: str) -> str:
    """The group of the rows of a partition that have no label."""
    return f"{partition} rows without {name}"


def _labels(columns: dict[str, list[Any]], name: str, partitions: list[str], alone: Sequence[str] | None = None) -> list[str]:
    """The sample or the group of each row. The rows of a partition without a label are one group, or the samples that `alone` names, and a warning says so."""
    if name not in columns:
        raise ValueError(f"The dataset has no metadata column `{name}`. Its columns: {', '.join(columns) or 'none'}.")
    cells = list(zip(columns[name], partitions, strict=True))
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
    return [None if cell == "nan" else cell for cell in metadata_cells(cells)]


def _metadata(tables: list[DataFrame], counts: list[int], order: np.ndarray) -> dict[str, list[Any]]:
    """The metadata columns. A cell is a number, a truth value, a text or None. A partition can have no column."""
    columns: dict[str, list[Any]] = {}
    for name in dict.fromkeys(name for table in tables for name in table.columns):
        cells = [table[name].to_list() if name in table.columns and len(table) else [None] * count for table, count in zip(tables, counts, strict=True)]
        values = [value for part in cells for value in part]
        kept = read_cells(values)
        columns[str(name)] = [kept[row] for row in order]
    return columns


def _named(data: SpectroDataset, columns: dict[str, list[str | None]], rows: int) -> tuple[list[str], dict[str, list[str | None]]]:
    """The names of the samples, and the metadata columns of the record. IO gives both."""
    identity = [data.identity_columns.get("observation_id"), data.identity_columns.get("sample_id"), "sample_id"]
    return name_samples(columns, [name for name in identity if name], rows)
