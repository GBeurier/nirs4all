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

import n4m
import numpy as np
from nirs4all_core import NativePipeline, RunResult, load_pipeline_definition, run_pipelines, training_columns
from nirs4all_core import dataset as io_dataset
from nirs4all_core.methods import UnsupportedRecipe
from nirs4all_io import DataProvider, MultimodalDataset, class_labels, dataset_item, is_row_number, name_samples, row_names, source_bands
from nirs4all_io.multimodal import RaggedSeriesSource
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from nirs4all.core.logging import get_logger
from nirs4all.data import DatasetConfigs
from nirs4all.data.dataset import Rows, SpectroDataset
from nirs4all.data.inputs import rows_of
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
        records = [item for data in datasets for item in items_of(data)]
    records = [{**record, "charts": charts, **(search.checkpoint if search is not None else {})} for record in records]
    try:
        runs = run_pipelines(records, recipes, source_id="", host=host, methods_library_path=methods_library(), workspace=workspace, results_path=results_path, trials=None if search is None else search.follow, **computing)
    except ValueError as error:
        if "could not convert string to float" in str(error) and (words := _words(datasets)):
            raise ValueError(f"{error}\n{words}") from error
        raise
    result = RunResult(runs)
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
    if has_unnamed_samples(run):
        rows, _ = name_samples({}, [], len(names))
        try:
            same = run.trained_on(record_of(data))
        except UnsupportedRecipe:  # Core reads no such dataset, so it trained on another one.
            same = False
        return dict(zip(names, rows, strict=True)) if same else None
    return names if of_the_user else None


def sample_names(data: SpectroDataset) -> tuple[dict[Any, str], bool]:
    """The name that a run gives to each sample id of `data`, and whether the user gave these names. The others are numbers of rows."""
    names = row_names(data.declared()[0])
    return dict(zip(data.index_column("sample"), names, strict=False)), not all(map(is_row_number, names))


def training_samples(run: NativePipeline) -> set[str]:
    """The names of the samples that trained or chose the model of a run."""
    entries = run._record["training_outcome"]["training_influence"]["entries"]
    return {name for entry in entries for name in entry["physical_sample_ids"]}


def has_unnamed_samples(run: NativePipeline) -> bool:
    """Whether some samples that trained or chose the model have no name but a number, such as `s0`, or `score:s0` in a search."""
    return any(is_row_number(name.rpartition(":")[2]) for name in training_samples(run))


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


def items_of(data: Any) -> list[dict[str, Any]]:
    """Write the datasets that a user gives in one place for a run: a configuration can name several."""
    if not isinstance(data, DatasetConfigs):
        return [item_of(data)]
    return [_item(data.rows_at(place), "_preloaded_dataset" in config) for place, (config, _) in enumerate(data.configs)]


def item_of(data: Any) -> dict[str, Any]:
    """Write a dataset for a run: its record, and the folds and the aggregation that it declares."""
    if isinstance(data, MultimodalDataset):
        return {"dataset": _multimodal(data)}
    if isinstance(data, DatasetConfigs):
        return items_of(data)[0]
    if not isinstance(data, (SpectroDataset, str, Path, Mapping, tuple, np.ndarray)):
        raise UnsupportedRecipe(f"Core does not read a `{type(data).__name__}` as a dataset.")
    return _item(rows_of(data), isinstance(data, SpectroDataset))


def _item(rows: Rows, targets_read: bool) -> dict[str, Any]:
    declared, matrices = rows
    if (declared.get("aggregate") or {}).get("column") == "y":
        raise UnsupportedRecipe("Core joins the predictions of a sample by a metadata column, and not by the target: give the name of the column.")
    item: dict[str, Any] = dataset_item(declared, matrices, targets_read=targets_read)
    return item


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
    inner = record["dataset"]
    if inner["y"] is not None:
        inner["y"] = class_labels({key: inner.get(key) for key in ("task_type", "y", "target_mask")})
    return record


def bands_in(rows: Rows, run: NativePipeline) -> Rows:
    """These rows with the columns that hold the bands of a run of Core, in its order."""
    declared, matrices = rows
    kept = training_columns(source_bands(declared), run)
    sources = [
        {**source, "shape": [source["shape"][0], len(columns)], "headers": source["headers"] and [source["headers"][column] for column in columns]}
        for source, columns in zip(declared["sources"], kept, strict=True)
    ]
    return {**declared, "sources": sources}, [matrix[:, columns] for matrix, columns in zip(matrices, kept, strict=True)]
