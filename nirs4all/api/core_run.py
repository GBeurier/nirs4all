"""Run recipes on datasets with Core.

Core reads the recipe as the user wrote it, and the dataset as the record of IO, which this module makes. Core does
the rest: folds, variants, fits, selection, refit, scores and results. What Core does not run yet raises
`UnsupportedRecipe`; an error in the request raises its own error.
"""

from __future__ import annotations

import json
import os
import re
import warnings
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

import n4m
import numpy as np
import pandas as pd
from nirs4all_core._dataset import dataset as io_dataset
from nirs4all_core._native import UnsupportedRecipe
from nirs4all_core._native_pipeline import NativePipeline, run_pipelines
from nirs4all_core._run_result import RunResult
from nirs4all_io import DataProvider, Dataset, MultimodalDataset, class_labels, dataset_item
from nirs4all_io.multimodal import RaggedSeriesSource
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from nirs4all.core.logging import get_logger
from nirs4all.data import DatasetConfigs
from nirs4all.data.dataset import Rows, SpectroDataset
from nirs4all.data.inputs import CatalogDataset, rows_of
from nirs4all.hosts import PythonHost

logger = get_logger(__name__)


def methods_library() -> str:
    """The library of Methods: the one that the environment names, or the one of the package `n4m`."""
    return os.environ.get("N4M_LIBRARY_PATH") or str(n4m.library_path())


def run_on_core(
    pipelines: Sequence[Any],
    datasets: Sequence[Any],
    options: Mapping[str, Any] | None = None,
    *,
    name: str = "",
    prediction_names: list[str] | None = None,
    random_state: int | None = None,
    refit: Any = None,
    charts: bool = True,
    visible: bool = False,
    workspace: Path | None = None,
) -> RunResult | list[NativePipeline]:
    """Run each recipe on each dataset, and save the runs in `workspace` when one is given.

    Args:
        pipelines: The recipes.
        datasets: The datasets.
        options: The other options of `nirs4all.run`: `tuning`, `selection`, and `results_path`, a folder that gets one
            folder with the scores, the predictions and the model of each run.
        name: The name of the recipes.
        prediction_names: Names of the outputs of a model that no target scores.
        random_state: The seed of the runs.
        refit: `True`, `False`, or what the final models are, as `{"top_k": 3}`. None: what the recipe says, or `True`.
        charts: Whether the chart steps draw.
        visible: Whether they also open a window.
        workspace: The folder that keeps the runs.

    Raises:
        UnsupportedRecipe: Core does not run this request yet.
    """
    options = dict(options or {})
    tuning, results_path = options.pop("tuning", None), options.pop("results_path", None)
    beside = {"prediction_names": prediction_names, "name": name, "random_state": random_state, "refit": refit, "selection": options.pop("selection", None)}
    test = options.pop("test_data", None)
    computing = {key: options.pop(key, None) for key in ("n_jobs", "checkpoint", "progress")}
    computing["source_id"] = options.pop("source_id", None) or ""
    if asked := [option for option, value in options.items() if value is not None]:
        files = " Call `nirs4all.core.logging.configure_logging(log_file=\"run.log\")` before the runs." if asked[0].startswith("log_") else ""
        raise UnsupportedRecipe(f"Core does not take the option `{asked[0]}` of `run`.{files}")
    search = None
    if any(isinstance(data, DataProvider) and data._generate_view is not None for data in datasets):
        raise UnsupportedRecipe("Core reads the rows that a `DataProvider` makes once, and not other rows in each fold: remove `generate_view`.")
    datasets = [data.materialize() if isinstance(data, DataProvider) else data for data in datasets]
    pipelines = [_as_written(pipeline, named=tuning is not None) for pipeline in pipelines]
    if tuning is not None:
        from .core_tuning import Tuning, searched_steps

        search = Tuning(tuning)
        beside["tuning"] = search.options
        pipelines = [_with_steps(pipeline, searched_steps) for pipeline in pipelines]
    records = [item for data in datasets for item in items_of(data)]
    tables = [_column_names(item["dataset"]["dataset"]["sources"]) for item in records]
    pipelines = [_with_steps(pipeline, lambda steps: _named_columns(steps, tables)) for pipeline in pipelines]
    beside.update(save_charts=charts, plots_visible=visible)
    if test is not None:
        beside["test_data"] = record_of(test)
    if search is not None:
        beside.update(search.rows_beside())
    try:
        runs = run_pipelines(records, pipelines, options=beside, host=PythonHost(), methods_library_path=methods_library(), workspace=workspace, results_path=results_path, trials=None if search is None else search.follow, **computing)
    except ValueError as error:
        if "could not convert string to float" in str(error) and (words := _words([data.multimodal if isinstance(data, Dataset) else data for data in datasets])):
            raise ValueError(f"{error}\n{words}") from error
        if "columns using strings is only supported" in str(error):
            raise ValueError(f"{error}\nOnly a first step can name its columns, and every dataset needs the same columns: use their positions here.") from error
        raise
    if all("blocks" in run._record for run in runs):
        for run in runs:
            for warning in run._record["warnings"]:
                warnings.warn(warning, UserWarning, stacklevel=3)
            for notice in run._record["notices"]:
                logger.info(notice)
            _draw_all(run, workspace if charts else None, visible)
        return runs
    result = RunResult(runs)
    for warning in result.warnings:
        warnings.warn(warning, UserWarning, stacklevel=3)
    for notice in result.notices:
        logger.info(notice)
    result.artifacts_path = workspace
    row: Mapping[str, Any] = {}
    with suppress(ValueError):  # Recipes with other metrics or classes have no common best one: a notice says it.
        row = result.cv_best
    if row.get("rank_score") is not None:
        logger.info(f"The best model in validation is {row['model_name']}: {row['rank_metric']} = {row['rank_score']:.4g}")
    for run in runs:
        _draw_all(run, workspace if charts else None, visible)
    return result


def _draw_all(run: NativePipeline, pictures: Path | None, visible: bool) -> None:
    """Draw the chart steps of a recipe."""
    for number, step in enumerate(run._record.get("charts", []), start=1):
        try:
            _draw(run, number, step, pictures, visible)
        except Exception as error:  # The run is complete without this picture.
            warnings.warn(f"The chart `{step['keyword']}` (number {number}) is not drawn: {error}", UserWarning, stacklevel=4)


def _folder(run: NativePipeline) -> str:
    """The identifier of a run as the name of a folder."""
    record = run._record
    return str(record["run_id"] if "blocks" in record else record["results"]["manifest"]["run_id"]).replace(":", "-")


def _draw(run: NativePipeline, number: int, step: Mapping[str, Any], pictures: Path | None, visible: bool) -> None:
    """Draw one chart step of a recipe in `charts/<run>/` of this folder, and in a window when it is visible."""
    from nirs4all.visualization.core_charts import Chart
    from nirs4all.visualization.display import keep_or_close_figures

    keyword, description = step["keyword"], step["description"]
    file = None if pictures is None else pictures / "charts" / _folder(run) / f"{number:02d}_{keyword}.png"
    if file is not None:
        file.parent.mkdir(parents=True, exist_ok=True)
    if "renderer" not in description and (visible or "3d" in keyword):
        figure = Chart(description).figure(projection="3d" if "3d" in keyword else None)
        if file is not None:
            figure.savefig(file, dpi=150, bbox_inches="tight")
        keep_or_close_figures(figure, visible=visible, figure_refs=[])
        return

    from nirs4all_core._charts import draw_chart

    kind, content = draw_chart(description, None, host=run._hosts)
    if file is not None:
        file = file.with_suffix(f".{kind}")
        file.write_bytes(content)
    if visible:
        import webbrowser
        from tempfile import NamedTemporaryFile

        if file is None:
            with NamedTemporaryFile(suffix=f".{kind}", delete=False) as shown:
                shown.write(content)
                file = Path(shown.name)
        webbrowser.open(file.resolve().as_uri())


def _as_written(pipeline: Any, named: bool) -> Any:
    """A recipe as its author wrote it, for Core: the content of a file or of a text, the name of a class, and the steps of a scikit-learn `Pipeline`, `named` or not."""
    one_name = isinstance(pipeline, str) and re.fullmatch(r"\w+(\.\w+)+", pipeline) and not pipeline.endswith((".yaml", ".yml", ".json"))
    if one_name or named and isinstance(pipeline, tuple) and len(pipeline) == 2 and isinstance(pipeline[0], str):
        return [pipeline]  # The name of a class, or one named step.
    if isinstance(pipeline, (str, Path)):
        from nirs4all_core._native import recipe_source
        from nirs4all_core._pipeline import recipe_text

        return recipe_source(recipe_text(pipeline))
    if isinstance(pipeline, np.ndarray):
        return pipeline.tolist()
    if isinstance(pipeline, Pipeline):
        return [(name, step) if named else step for name, step in pipeline.steps]
    return pipeline if isinstance(pipeline, (list, tuple, Mapping)) else [pipeline]


def _with_steps(pipeline: Any, change: Callable[[list[Any]], list[Any]]) -> Any:
    """The same recipe with other steps, wherever it holds their list."""
    if isinstance(pipeline, Mapping):
        return {key: _with_steps(part, change) if key in ("dsl", "pipeline", "steps") else part for key, part in pipeline.items()}
    return change(list(pipeline)) if isinstance(pipeline, (list, tuple)) else pipeline


def _has_splitter(recipe: Any) -> bool:
    """Whether a recipe has a splitter at any level, for example inside a branch."""
    if isinstance(recipe, Mapping):
        return "split" in recipe or any(map(_has_splitter, recipe.values()))
    if isinstance(recipe, (list, tuple)):
        return any(map(_has_splitter, recipe))
    return not isinstance(recipe, (str, bytes)) and hasattr(recipe, "split") and not hasattr(recipe, "transform")


def record_of(data: Any) -> dict[str, Any]:
    """Write a dataset of the user as the record of IO."""
    return in_text(item_of(data)["dataset"])


def in_text(record: dict[str, Any]) -> dict[str, Any]:
    """The same record without NumPy, for the functions of Core that take it as JSON."""
    inner = record["dataset"]
    sources = [
        {name: {**part, "values": cells(part["values"])} if isinstance(part, Mapping) and "values" in part else part for name, part in source.items()}
        for source in inner["sources"]
    ]
    return {**record, "dataset": {**inner, "sources": sources}}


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
    return [_item(data.rows_at(place), config.get("_preloaded_dataset")) for place, (config, _) in enumerate(data.configs)]


def item_of(data: Any) -> dict[str, Any]:
    """Write a dataset for a run: its record, and the folds and the aggregation that it declares."""
    if isinstance(data, (Dataset, MultimodalDataset)):
        return {"dataset": _multimodal(data)}
    if not isinstance(data, (DatasetConfigs, SpectroDataset, str, Path, Mapping, tuple, list, np.ndarray, pd.DataFrame, CatalogDataset)):
        raise UnsupportedRecipe(f"Core does not read a `{type(data).__name__}` as a dataset.")
    rows = rows_of(data)
    given = data.configs[0][0].get("_preloaded_dataset") if isinstance(data, DatasetConfigs) else data
    return _item(rows, given if isinstance(given, SpectroDataset) else None)


def _item(rows: Rows, given: SpectroDataset | None) -> dict[str, Any]:
    item: dict[str, Any] = dataset_item(*rows, targets_read=given is not None)
    if given is not None and given.operands:
        from nirs4all_core._native import dataset_operands

        item["operands"] = json.loads(dataset_operands(json.dumps(item.get("operands")), json.dumps(given.operands)))
    return item


def _column_names(sources: list[dict[str, Any]]) -> dict[str, list[str]]:
    """The names of the columns of each source. A band has the text of its position, and a series of other lengths has none."""
    names = {}
    for source in sources:
        bands = (source.get("axis_coordinates") or {}).get("feature") or []
        names[source["name"]] = list(map(str, source.get("feature_names") or [])) or [f"{band:.15g}" for band in bands]
    return names


def _named_columns(steps: list[Any], tables: list[dict[str, list[str]]]) -> list[Any]:
    """The recipe with the positions of the columns that a first `ColumnTransformer` names: a step reads no names."""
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
    if len(steps) <= first or not headers:
        return steps
    selector = steps[first]
    if type(selector) is ColumnTransformer:
        original = selector.transformers
    elif isinstance(selector, Mapping) and selector.get("class") == "sklearn.compose.ColumnTransformer":
        params = selector.get("params")
        if not isinstance(params, Mapping) or not isinstance(params.get("transformers"), (list, tuple)):
            return steps
        original = params["transformers"]
    else:
        return steps
    names = list(headers)

    def positions(columns: Any) -> Any:
        listed = [columns] if isinstance(columns, str) else list(columns) if isinstance(columns, (list, tuple)) else []
        if not listed or not all(isinstance(name, str) for name in listed):
            return columns
        if unknown := [name for name in listed if names.count(name) != 1]:
            raise ValueError(f"The ColumnTransformer names the columns {unknown}, which are not in the data once. Its columns are: {', '.join(names)}")
        return names.index(columns) if isinstance(columns, str) else [names.index(name) for name in listed]

    transformers = [(name, step, positions(columns)) for name, step, columns in original]
    if isinstance(selector, Mapping):
        resolved = {**selector, "params": {**selector["params"], "transformers": transformers}}
    else:
        resolved = clone(selector).set_params(transformers=transformers)
    return [*steps[:first], resolved, *steps[first + 1 :]]


def _words(datasets: Sequence[Any]) -> str:
    """Which columns of the sources have words, for a step that needs numbers."""
    found = []
    for name, source in ((name, source) for data in datasets if isinstance(data, MultimodalDataset) for name, source in data.sources.items()):
        if not isinstance(source, RaggedSeriesSource) and source.values.dtype.kind in "UO":
            columns = [column for column, cells in enumerate(source.values.T) if any(isinstance(cell, str) for cell in cells)]
            found.append(f"{name!r} in the columns {', '.join(repr(source.feature_names[column] if source.feature_names else column) for column in columns)}")
    return f"Sources with words: {'; '.join(found)}. Turn them into numbers before this step, for example with a `ColumnTransformer` that holds a `OneHotEncoder`." if found else ""


def _multimodal(data: Dataset | MultimodalDataset) -> dict[str, Any]:
    """The record of a dataset of IO, which already has names, sources and identities."""
    record = dict(io_dataset(data).to_dict())
    inner = record["dataset"]
    if inner["y"] is not None:
        inner["y"] = class_labels({key: inner.get(key) for key in ("task_type", "y", "target_mask")})
    return record
