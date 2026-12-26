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
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any
from weakref import WeakKeyDictionary, WeakValueDictionary

import n4m
import numpy as np
import pandas as pd
import yaml
from nirs4all_core import NativePipeline, RunResult, run_pipelines
from nirs4all_core import dataset as io_dataset
from nirs4all_core.methods import UnsupportedRecipe
from nirs4all_io import MultimodalDataset
from nirs4all_io.multimodal import RaggedSeriesSource

from nirs4all.core.logging import get_logger
from nirs4all.data import DatasetConfigs
from nirs4all.data.dataset import SpectroDataset
from nirs4all.hosts import PythonHost
from nirs4all.operators._removed_names import current_step
from nirs4all.pipeline.config.pipeline_config import PipelineConfigs
from nirs4all.pipeline.dagml.folds import _contains_split_step

if TYPE_CHECKING:
    from polars import DataFrame

logger = get_logger(__name__)

SCHEMA = "dag-ml.pipeline-dsl.v1"
CHART = re.compile(r"^(chart_|2d_|3d_|fold_|.*chart|y_chart|spectra_dist|augment_.*_chart)")
#: The charts of Core for the chart steps. `fold_<column>` shows the folds with the colours of a metadata column.
CHARTS = {
    "chart_2d": "spectra", "2d_chart": "spectra", "chart_3d": "spectra", "3d_chart": "spectra",
    "fold_chart": "folds", "chart_fold": "folds", "y_chart": "targets", "chart_y": "targets",
}
#: Names that a record of IO gives to its own columns.
RESERVED = {
    "origin_id", "input_origin_id", "group_id", "independent_unit_id", "repetition_id", "partition", "fold_id",
}
#: The name of a row that the user gave no name.
GENERATED = "s{}"
NUMBERED = re.compile(GENERATED.format(r"\d+"))
#: The runs of this process that somebody still holds, by the `run_id` of their rows.
RUNS: WeakValueDictionary[str, NativePipeline] = WeakValueDictionary()
#: The content of the dataset that trained each of these runs.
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
        from .core_tuning import SourcesTuning, Tuning

        if len(pipelines) != 1 or len(datasets) != 1:
            raise UnsupportedRecipe("`tuning` takes one recipe and one dataset.")
        search = (SourcesTuning if isinstance(datasets[0], MultimodalDataset) else Tuning)(pipelines[0], datasets[0], tuning)
        pipelines = [search.steps]
    host = PythonHost()
    if any(isinstance(data, MultimodalDataset) for data in datasets):
        pipelines = [{**_root(pipeline), "pipeline": _named_columns(steps_of(pipeline), datasets)} for pipeline in pipelines]
    written = [steps_of(pipeline) for pipeline in pipelines]
    _refuse_branches(written)
    for data in datasets:
        if isinstance(data, MultimodalDataset):
            _refuse_sources(data, written)
    drawn = [chart_steps(steps) if charts else [] for steps in written]
    recipes = [recipe_of(pipeline, host, name=name, random_state=random_state, refit=refit) for pipeline in pipelines]
    if search is not None:
        recipes[0] |= host.recipe({"tuning": search.options()})
        records = [search.record()]
    else:
        text, splits = json.dumps(recipes), {_contains_split_step(steps) for steps in written}
        records = [item_of(one, text, splits) for data in datasets for one in _each(data)]
    contents = [record.pop("content", None) for record in records]
    for position, record in enumerate(records):  # The results name a dataset, so two datasets have two names.
        inner = record["dataset"]["dataset"]
        if any(inner["name"] == other["dataset"]["dataset"]["name"] for other in records[:position]):
            inner["name"] += f"_{position + 1}"
    try:
        runs = run_pipelines(records, recipes, source_id="", host=host, methods_library_path=methods_library(), workspace=workspace, trials=search and search.follow, **computing)
    except ValueError as error:
        if "could not convert string to float" in str(error) and (words := _words(datasets)):
            raise ValueError(f"{error}\n{words}") from error
        raise
    for position, run in enumerate(runs):  # Every recipe on the first dataset, then on the next one.
        manifest = run._record["results"]["manifest"]
        RUNS[manifest["run_id"]] = run
        CONTENTS[run] = contents[position // len(recipes)]
        for found in manifest["run"]["searches"] if search is not None else []:
            search.rename(found)
    result = RunResult(runs)
    if search is not None:
        search.check(result.best_score)
    for warning in result.warnings:
        warnings.warn(warning, UserWarning, stacklevel=2)
    for notice in result.notices:
        logger.info(notice)
    for run in runs if results_path is not None else []:
        RunResult(run).save(Path(results_path) / _folder(run))
    result.artifacts_path = workspace
    if any(drawn):
        for position, run in enumerate(runs):
            _draw(run, records[position // len(recipes)]["dataset"], drawn[position % len(recipes)], workspace, visible)
    return result


def _folder(run: NativePipeline) -> str:
    """The identifier of a run as the name of a folder."""
    return str(run._record["results"]["manifest"]["run_id"]).replace(":", "-")


def _draw(run: NativePipeline, record: dict[str, Any], charts: list[tuple[str, str, str | None]], workspace: Path | None, visible: bool) -> None:
    """Draw the chart steps of a recipe in `charts/<run>/` of the workspace, and in windows when they are visible."""
    from nirs4all_core import chart

    from nirs4all.data.core_record import _array
    from nirs4all.visualization.core_charts import Chart
    from nirs4all.visualization.display import keep_or_close_figures

    for number, (keyword, name, column) in enumerate(charts, start=1):
        shown = {**record, "dataset": {**record["dataset"], "sources": [
            {**source, "array": {**source["array"], "values": np.asarray(source["array"]["values"]).tolist()}} for source in record["dataset"]["sources"]]}}
        if column is not None:  # This metadata column gives the colours.
            inner = shown["dataset"]
            if column not in (inner["metadata"] or {}):
                raise ValueError(f"The dataset has no metadata column `{column}` for the chart `{keyword}`.")
            shown = {**record, "dataset": {**inner, "y": _array([[str(value)] for value in inner["metadata"][column]]), "target_names": [column], "task_type": "classification", "target_mask": None}}
        picture = Chart(chart(name, run, shown))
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
    steps = pipeline.original_template if isinstance(pipeline, PipelineConfigs) else PipelineConfigs._load_steps(str(pipeline) if isinstance(pipeline, Path) else pipeline)
    return [step for step in steps if step is not None]


def _root(pipeline: Any) -> dict[str, Any]:
    """What a recipe says beside its steps. `steps_of` checks a recipe in a file or in a text."""
    if isinstance(pipeline, (str, Path)):
        text = Path(pipeline).read_text(encoding="utf-8") if str(pipeline).lower().endswith((".json", ".yaml", ".yml")) else str(pipeline)
        pipeline = yaml.safe_load(text)
    if not isinstance(pipeline, Mapping):
        return {}
    if {"pipeline", "steps"} <= pipeline.keys():
        raise ValueError("A recipe has either 'steps' or 'pipeline', not both: they hold the same list of steps.")
    return {key: value for key, value in pipeline.items() if key not in ("pipeline", "steps", "name")}


def recipe_of(pipeline: Any, host: Any, *, name: str = "", random_state: int | None = None, refit: Any = True) -> dict[str, Any]:
    """Write a recipe of the user in the language of DAG-ML."""
    root = _root(pipeline)
    written = root.pop("random_state", None)
    seed = written if random_state is None else random_state
    dsl = {**host.recipe(root), "pipeline": host.recipe(_current([step for step in steps_of(pipeline) if not _is_chart(step)]))}
    dsl |= {"id": name} if name else {}
    dsl |= {"root_seed": seed} if seed is not None else {}
    return {"schema": SCHEMA, "dsl": dsl, "refit": refit or False}


def chart_steps(steps: Sequence[Any]) -> list[tuple[str, str, str | None]]:
    """The charts of a recipe: the word of each step, the chart of Core, and the metadata column of its colours.

    They show the rows of the dataset, so no step before them changes what they show.
    """
    charts, changed = [], set()
    for step in steps:
        if not _is_chart(step):
            if not _contains_split_step(step):
                on_rows = isinstance(step, Mapping) and not {"preprocessing", "model", "transform"} & set(step)
                changed |= {"spectra", "folds", "targets"} if on_rows else {"spectra"}
            continue
        keyword = step if isinstance(step, str) else next(key for key in step if CHART.match(key))
        column = keyword.removeprefix("fold_") if keyword.startswith("fold_") and keyword not in CHARTS else None
        name = CHARTS.get(keyword) or ("folds" if column else None)
        if name is None or isinstance(step, Mapping) and isinstance(step[keyword], Mapping) and step[keyword]:
            raise UnsupportedRecipe(f"Core has no chart for the step `{keyword}` with these options.")
        if name in changed:
            raise UnsupportedRecipe(f"Core draws the rows of the dataset, and a step changes them before `{keyword}`: write the chart first, or `save_charts=False`.")
        charts.append((keyword, name, column))
    return charts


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
        columns = _metadata([data.metadata({"partition": part}) for part in parts], [len(samples[part]) for part in parts], order)
        names, _ = _sample_ids(data, columns, len(order), "")
        names = None if names == generated else names
    return None if names is None else {int(number): name for number, name in zip(numbers[order], names, strict=True)}


def training_samples(run: NativePipeline) -> set[str]:
    """The names of the samples that trained or chose the model of a run."""
    entries = run._record["training_outcome"]["training_influence"]["entries"]
    return {name for entry in entries for name in entry["physical_sample_ids"]}


def record_of(data: Any, recipe: str) -> dict[str, Any]:
    """Write a dataset of the user as the record of IO. `recipe` is the text of the recipes that read it."""
    record = item_of(data, recipe)["dataset"]
    for source in record["dataset"]["sources"]:
        source["array"]["values"] = np.asarray(source["array"]["values"]).tolist()
    return dict(record)


def item_of(data: Any, recipe: str, splits: Collection[bool] = (False,)) -> dict[str, Any]:
    """Write a dataset for a run: its record, and the folds and the aggregation that it declares.

    Args:
        data: The dataset, or what makes one.
        recipe: The text of the recipes that read it.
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
    for name in {data.repetition, data._groups_column} & set(columns):  # NumPy writes a missing name of a text array as "nan".
        columns[name] = [None if value in ("nan", "NaN") else value for value in columns[name]]
    ids, metadata = _sample_ids(data, columns, len(order), recipe)
    options: dict[str, Any] = {"partitions": np.repeat(["train" if part == "val" else part for part in parts], counts)[order].tolist()}
    if (repetition := data.repetition) is not None:
        options["origin_ids"] = _labels(columns, repetition, options["partitions"], alone=ids)
        if None in columns[repetition] and data._groups_column is None:  # They can be scans of one sample.
            options["groups"] = [_unknown(repetition, part) if name is None else str(name) for name, part in zip(columns[repetition], options["partitions"], strict=True)]
    if data._groups_column is not None:
        options["groups"] = _labels(columns, data._groups_column, options["partitions"])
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


def _refuse_sources(data: MultimodalDataset, recipes: Sequence[Sequence[Any]]) -> None:
    """Refuse what recipes ask of named sources and Core does not do yet."""
    observed = data.target_mask
    if observed is not None and observed.ndim == 2 and np.any(observed.any(axis=1) != observed.all(axis=1)):
        raise UnsupportedRecipe("Core trains one model on all the targets, and some samples have a part of them only: run each target apart.")
    units = data.independent_unit_ids
    for steps in recipes:
        if data.groups is not None and not _contains_split_step(steps):
            raise UnsupportedRecipe("The samples have groups: give a splitter that keeps each group in one fold, as `GroupKFold`.")
        if units is not None and len(set(units)) < len(units) and not any(isinstance(step, Mapping) and {"rep_to_sources", "rep_to_pp"} & set(step) for step in steps):
            raise UnsupportedRecipe("Core counts each row once, and `independent_unit_ids` asks to count each unit once.")


def _refuse_branches(recipes: Sequence[Sequence[Any]]) -> None:
    """Refuse the branches by source that Core does not run yet."""
    for steps in recipes:
        for step, after in zip(steps, [*steps[1:], {}], strict=True):
            step = step if isinstance(step, Mapping) else {"model": step}
            if getattr(step.get("model"), "backend", None) == "methods":
                raise UnsupportedRecipe("Core runs the steps of Methods itself: write them in a branch by source, and not `backend='methods'`.")
            branch, merge = step.get("branch"), after if isinstance(after, Mapping) else {}
            if not isinstance(branch, Mapping) or not branch.get("by_source"):
                continue
            if not {"merge", "merge_sources"} & set(merge):
                raise UnsupportedRecipe("A branch by source needs a merge after it.")
            joins = merge.get("merge", "features")
            if (joins in ("auto", "concat", "features") or isinstance(joins, Mapping) and "sources" in joins) and _lane_models(branch):
                raise UnsupportedRecipe("The sources have their own models, and the merge joins features: write `{'merge': 'mean'}` for the mean of the models.")
            if merge.get("merge") == "predictions" and branch.get("missing_source_policy") == "zero_with_indicator":
                raise UnsupportedRecipe("Core has no prediction of a model for a sample without its source: join the features of the sources, with one model after them.")


def _lane_models(branch: Mapping[str, Any]) -> bool:
    """Whether a source ends with its own model."""
    lanes = branch.get("steps") or []
    lanes = lanes.values() if isinstance(lanes, Mapping) else [lanes]
    lasts = [lane[-1] if isinstance(lane, (list, tuple)) and lane else lane for lane in lanes]
    return any(isinstance(last, Mapping) and "model" in last or hasattr(last, "predict") for last in lasts)


def _named_columns(steps: list[Any], datasets: Sequence[Any]) -> list[Any]:
    """The recipe with the positions of the columns that a first `ColumnTransformer` names: a step reads no names."""
    from nirs4all.pipeline.dagml.envelope import _columns_by_position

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
                lanes = {name: _columns_by_position(lane, tables[0].get(name)) if isinstance(lane, list) else lane for name, lane in lanes.items()}
            elif isinstance(lanes, list) and len(tables[0]) == 1:
                lanes = _columns_by_position(lanes, headers)
            steps = [*steps[:position], {**step, "branch": {**branch, "steps": lanes}}, *steps[position + 1 :]]
    return steps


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
            raise UnsupportedRecipe(f"Core trains on sources with the same shape for each sample, and the series of the source `{name}` have different lengths.")
        if source.values.dtype.kind in "fiu":
            finite(source.values[np.asarray(source.presence_mask)])
    record = dict(io_dataset(data).to_dict())
    if record["dataset"]["task_type"] == "classification" and data.y is not None and data.y.dtype.kind == "f":
        record["dataset"]["y"] = _array(target_values(data.y, True)["y"].reshape(data.y.shape))
    return record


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
    """The targets, and the task that the user declared: without one, the models of the recipe decide. A partition can have no target at all."""
    classes = data.is_classification if data._targets.task_type_forced else None
    task = {} if classes is None else {"task_type": "classification" if classes else "regression"}
    blocks = [np.asarray(data.y({"partition": part, "y": "raw"})) for part in parts]
    if not (known := [block for block in blocks if len(block)]):
        return task
    if any(len(block) not in (0, count) for block, count in zip(blocks, counts, strict=True)):
        raise UnsupportedRecipe("Core does not read a dataset that already has augmented or excluded rows.")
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


def is_empty(value: Any) -> bool:
    """Whether a metadata cell has no value: pandas writes an empty cell of a text column as NaN."""
    return value is None or value != value or (isinstance(value, str) and not value.strip())


def _metadata(tables: list[DataFrame], counts: list[int], order: np.ndarray) -> dict[str, list[Any]]:
    """The metadata columns. A cell is a number, a truth value, a text or None. A partition can have no column."""
    columns: dict[str, list[Any]] = {}
    for name in dict.fromkeys(name for table in tables for name in table.columns):
        cells = [table[name].to_list() if name in table.columns and len(table) else [None] * count for table, count in zip(tables, counts, strict=True)]
        values = [value for part in cells for value in part]
        kept = [None if is_empty(value) else value if isinstance(value, (str, int, float)) else str(value) for value in values]
        columns[str(name)] = [kept[row] for row in order]
    return columns


def _sample_ids(data: SpectroDataset, columns: dict[str, list[Any]], rows: int, recipe: str) -> tuple[list[str], dict[str, list[Any]]]:
    """The names of the samples: those of the user when they are unique, else their numbers."""
    ids = [GENERATED.format(row) for row in range(rows)]
    for name in (data.identity_columns.get("observation_id"), data.identity_columns.get("sample_id"), "sample_id"):
        values = columns.get(name or "", [])
        if values and None not in values and len(set(values)) == rows:
            ids = [str(value) for value in values]
            break
    reserved = [name for name in columns if name in RESERVED or name.startswith("io.")]
    if read := [name for name in reserved if json.dumps(name) in recipe]:
        raise UnsupportedRecipe(f"The recipe reads the metadata column `{read[0]}`, a name that the dataset of IO keeps for itself: rename the column.")
    return ids, {name: values for name, values in columns.items() if name not in reserved}
