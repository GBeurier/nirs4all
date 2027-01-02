"""Train recipes on datasets."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeAlias, TypedDict, TypeGuard, Unpack, overload

import numpy as np
import pandas as pd
from nirs4all_core._native_pipeline import NativePipeline
from nirs4all_core._run_result import RunResult
from nirs4all_io import DataProvider, Dataset, MultimodalDataset

from nirs4all import get_active_workspace
from nirs4all.core.logging import configure_run_logging
from nirs4all.data import DatasetConfigs
from nirs4all.data.dataset import SpectroDataset
from nirs4all.data.inputs import CatalogDataset

from .core_run import run_on_core

if TYPE_CHECKING:
    from .session import Session

Recipe: TypeAlias = list[Any] | Mapping[str, Any] | str | Path
Data: TypeAlias = str | Path | np.ndarray | pd.DataFrame | tuple[Any, ...] | Mapping[str, Any] | SpectroDataset | DatasetConfigs | Dataset | MultimodalDataset | DataProvider | CatalogDataset


class RunOptions(TypedDict, total=False):
    """The options of :func:`run`, which a session can hold."""

    verbose: int
    save_artifacts: bool
    save_charts: bool
    plots_visible: bool
    source_id: str | None
    test_data: Data
    random_state: int | None
    refit: bool | Mapping[str, Any] | list[Mapping[str, Any]] | None
    tuning: Mapping[str, Any] | None
    selection: Mapping[str, Any] | None
    workspace_path: str | Path | None
    results_path: str | Path | None
    n_jobs: int | None
    checkpoint: str | Path | None
    progress: Callable[[dict[str, Any]], None] | None


@overload
def run(pipeline: Recipe | list[Recipe], dataset: Data | list[Data], *, name: str = "", session: Session | None = None, prediction_names: list[str], **options: Unpack[RunOptions]) -> list[NativePipeline]: ...


@overload
def run(pipeline: Recipe | list[Recipe], dataset: Data | list[Data], *, name: str = "", session: Session | None = None, prediction_names: None = None, **options: Unpack[RunOptions]) -> RunResult: ...


def run(pipeline: Recipe | list[Recipe], dataset: Data | list[Data], *, name: str = "", session: Session | None = None, prediction_names: list[str] | None = None, **options: Unpack[RunOptions]) -> RunResult | list[NativePipeline]:
    """Train a recipe on a dataset: folds, variants, selection, final model and scores.

    Args:
        pipeline: The recipe: a list of steps, a mapping that has this list under ``pipeline`` or ``steps``, or the path
            of a JSON or YAML file. A list of recipes runs each of them on each dataset.
        dataset: The data: a folder or a configuration file, a configuration, ``(X, y)``, ``{"X": X, "y": y, "metadata": columns}``,
            a ``SpectroDataset``, a ``DatasetConfigs``, a dataset of nirs4all-datasets, a multimodal dataset of IO or a
            ``DataProvider`` that makes one. A list gives several datasets.
        name: A name for the recipe, in the results.
        session: A session, whose options apply unless they are given here.
        prediction_names: Names of the outputs of one fixed model that no target scores, as ``["risk"]`` for a survival model. Returns the runs in dataset order, without scores.
            Use ``save_artifacts=False`` and read each run's ``to_dict()["blocks"]``.
        **options: More options.

            - ``verbose``: 0 prints warnings only, 1 what Core reports of the run too (default), and 2 the details.
            - ``save_artifacts``: keep the scores, the predictions and the models in the workspace (default: True).
            - ``workspace_path``: the folder of the workspace. By default the active one, see :func:`nirs4all.get_active_workspace`.
            - ``save_charts``: draw the chart steps of the recipe, in ``charts/`` of the workspace when saving artifacts (default: True).
            - ``plots_visible``: also show these charts in windows.
            - ``random_state``: the seed. By default the one of the recipe, or else one that Core sets.
              ``result.random_state`` has it, and the model file too.
            - ``refit``: train the final model on all the training rows (default: what the recipe says, or True). ``{"top_k": 3}`` makes one for
              each of the three best variants, and ``False`` none. ``ranking`` says what ranks them: ``"rmsecv"``, the score over the
              validation rows of all the folds together (default), or ``"mean_val"``, the mean of the scores of the folds. ``metric`` names
              another metric than ``selection``. A list has several criteria: the first one gives the best model.
            - ``selection``: the metric of the validation rows that chooses the variant, as ``{"metric": "r2"}``. By default
              ``rmse``, or ``balanced_accuracy`` for classes.
            - ``tuning``: a search of the parameters of named steps, with ``space``, ``metric``, ``n_trials`` and the other
              options of the guide on hyperparameters.
            - ``source_id``: read only this source.
            - ``test_data``: a separate test dataset.
            - ``n_jobs``: how many folds train at the same time, and -1 for one per processor. The scores do not depend on it.
            - ``checkpoint``: a file that keeps each finished fold. The same call with the same file goes on after a stop.
            - ``progress``: a function that receives each finished task as a dictionary. An error that it raises stops the run.
            - ``results_path``: a folder that gets one folder with the scores, the predictions and the model of each run.

    Returns:
        A recipe without a model gives the list of its runs, one for each dataset. ``blocks[0]`` of a run has the spectra after
        the last step: ``values``, ``sample_ids`` and ``sources``. Such a recipe also runs on ``X`` alone, without ``y``.
        Every other recipe gives the result of Core: ``best``, ``best_score``, ``top(n)``, ``predictions``, ``predict(X)`` and ``export("model.n4a")``.

    Raises:
        UnsupportedRecipe: Core does not run this recipe, this dataset or this option. The text says what to change.
        ValueError: The recipe or the dataset has an error.
        FileNotFoundError: A file does not exist.

    Example:
        >>> import nirs4all
        >>> from n4m import roles
        >>> from sklearn.cross_decomposition import PLSRegression
        >>> from sklearn.model_selection import ShuffleSplit
        >>> result = nirs4all.run([roles.SNV(), ShuffleSplit(n_splits=3), PLSRegression(10)], "sample_data/regression.yaml")
        >>> print(result.best_rmse)
        >>> result.export("model.n4a")
    """
    if session is not None:
        session.check_open()
    given: dict[str, Any] = {**(session.options if session is not None else {}), **options}
    configure_run_logging(given.pop("verbose", 1))
    workspace, keep = given.pop("workspace_path", None), given.pop("save_artifacts", True)
    visible, charts = given.pop("plots_visible", False), given.pop("save_charts", True)
    folder = Path(workspace or get_active_workspace()) if keep else None
    if "refit" in given and not isinstance(given["refit"], list):
        given["refit"] = given["refit"] or False
    result = run_on_core(
        list(pipeline) if _are_recipes(pipeline) else [pipeline],
        list(dataset) if _are_datasets(dataset) else [dataset],
        given, prediction_names=prediction_names, name=name, random_state=given.pop("random_state", None), refit=given.pop("refit", None),
        charts=charts, visible=visible, workspace=folder,
    )
    if visible:
        from matplotlib import pyplot

        from nirs4all.visualization.display import show_figures

        show_figures([pyplot.figure(number) for number in pyplot.get_fignums()], block=False)
    return result


def _are_recipes(pipeline: Any) -> TypeGuard[list[Any]]:
    """Whether each item of a list is a complete recipe. A list of steps can hold a list too, next to other steps."""
    from nirs4all_core._native import is_recipe_list

    def shape(item: Any) -> Any:
        if isinstance(item, Mapping):
            return dict.fromkeys(item)
        if isinstance(item, (list, Path)) or isinstance(item, str) and Path(item).suffix in (".json", ".yaml", ".yml"):
            return []
        return item if isinstance(item, str) else None

    return isinstance(pipeline, list) and bool(is_recipe_list([shape(item) for item in pipeline]))


def _are_datasets(dataset: Any) -> TypeGuard[list[Any]]:
    return isinstance(dataset, list) and bool(dataset) and all(isinstance(item, (str, Path, np.ndarray, pd.DataFrame, tuple, Mapping, SpectroDataset, DatasetConfigs, Dataset, MultimodalDataset, DataProvider, CatalogDataset)) for item in dataset)
