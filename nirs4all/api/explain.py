"""Explain the predictions of a fitted model: how much each column, or group of columns, moves them.

Core explains the complete fitted recipe with the explainers of nirs4all-methods, whoever its operators
belong to. ``engine="shap"`` and ``engine="lime"`` use these Python packages in their place.
"""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
from nirs4all_core._native_pipeline import NativePipeline
from nirs4all_core._run_result import RunResult

from .core_model import _given, core_model
from .results import ExplainResult
from .run import Data

FIGURES = ("spectral", "summary", "waterfall", "force", "beeswarm")
_ONE_SOURCE = "{} reads one source, and this data has several. Leave it out: the default engine and `output_dir` give the values of every source."


def explain(
    model: RunResult | Mapping[str, Any] | str | Path,
    data: Data,
    *,
    method: str = "auto",
    n_background: int = 100,
    background_indices: Sequence[int] | None = None,
    sample_indices: Sequence[int] | None = None,
    output: int | str | None = None,
    feature_names: Sequence[str] | None = None,
    group_width: int | None = None,
    group_ranges: Sequence[Sequence[int]] | None = None,
    baseline: str = "background",
    n_permutations: int | None = None,
    n_coalitions: int | None = None,
    lime_kernel_width: float | None = None,
    lime_ridge: float | None = None,
    random_state: int | None = None,
    engine: str = "n4m",
    include_rows: bool = False,
    sample_ids: Sequence[str] | None = None,
    name: str = "explain_dataset",
    verbose: int = 1,
    plots_visible: bool = True,
    visualizations: Sequence[str] | None = None,
    output_dir: str | Path | None = None,
    **layout: Any,
) -> ExplainResult:
    """Explain the predictions of a model that ``nirs4all.run`` fitted.

    The columns are those of the data that you give: the explanation goes through every step of the recipe.
    A regression model is explained in the unit of its target, a classifier by the probability of each class.
    Nothing is fitted, and no target is read.

    Args:
        model: The result of ``nirs4all.run``, a row such as ``result.best``, or a ``.n4a`` file. A ``.n4a``
            with Python operators loads their fitted objects, which can run code: open only a file you trust.

        data: The rows to explain: a path, an array, ``{"X": X, "metadata": columns}``, a ``SpectroDataset``
            or a ``DatasetConfigs``. Several sources are explained together: the name of a column has the one
            of its source. The background is drawn from these rows; see ``background_indices``.

        name: A name for the data, in the printed text.

        verbose: 0 prints nothing.

        plots_visible: Show the figures of ``visualizations``.

        n_background: Rows of the background, 100 by default. A value is a difference with their mean prediction.

        method: Method of the engine.

            - ``"auto"``: ``linear`` when every step is affine, as PLS after a derivative, else ``permutation``.
            - ``"linear"``: exact, from the coefficients of the complete pipeline.
            - ``"permutation"``: sampled, for any model.
            - ``"kernel"``: sampled, or exact when its budget holds every combination of groups.
            - ``"exact"``: every combination of at most 16 groups.
            - ``"lime"``: coefficients of a local ridge model on random masks of the groups.
            - ``"occlusion"``: change of the prediction when one group is hidden. The values of these
              two do not add up to the prediction.

        sample_ids: Names of the rows of a matrix.
        include_rows: Keep the input rows in the explanation record.
        engine: ``"n4m"`` (default), ``"shap"`` or ``"lime"``. The last two use their Python packages.
        sample_indices: Rows to explain, counted from zero. The default is all rows.
        background_indices: Rows to draw the background from, counted from zero.
        group_width: Number of columns to explain together.
        group_ranges: Groups of columns as ``[start, end]`` pairs, counting from zero and excluding the end.
        baseline: ``"background"``, ``"mean"`` or ``"interpolate"``.
        n_permutations: Number of permutations to draw.
        n_coalitions: Number of combinations to draw for kernel or LIME.
        lime_kernel_width: Width of the LIME kernel.
        lime_ridge: Ridge penalty for LIME.
        random_state: Seed of the draws.
        output: Name or number of the target or class of ``values``. The record has all of them.
        feature_names: Names of the columns.
        visualizations: Figures to draw, among ``"spectral"``, ``"summary"``, ``"waterfall"``,
            ``"force"`` and ``"beeswarm"``. Only ``summary`` and ``force`` need the package ``shap``.
        output_dir: Folder of the figures, the values in CSV and the record in JSON.
        **layout: ``bin_size``, ``bin_stride``, ``bin_aggregation`` and ``max_display`` for the figures,
            as one value or as a dictionary by figure. A bin counts columns of the data.

    Returns:
        An ``ExplainResult``. ``to_explanation_v1()`` gives the complete record.

    Raises:
        ValueError: If the model or an option cannot be used. The text says what to change.
        ImportError: If ``engine`` or a figure needs a package that is not installed.

    Examples:
        >>> result = nirs4all.run(pipeline, "data/")
        >>> explanation = nirs4all.explain(result, X_new)
        >>> explanation.top_features[:5]
        >>> nirs4all.explain("model.n4a", X_new, engine="shap", method="kernel")

    See Also:
        - :func:`nirs4all.run`: Train a pipeline
        - :func:`nirs4all.predict`: Make predictions
        - :class:`nirs4all.ExplainResult`: Result class
    """
    options = dict(n_background=n_background, background_indices=background_indices, sample_indices=sample_indices,
                   output=output, feature_names=feature_names, group_width=group_width, group_ranges=group_ranges,
                   n_permutations=n_permutations, n_coalitions=n_coalitions, lime_kernel_width=lime_kernel_width,
                   lime_ridge=lime_ridge, random_state=random_state, include_rows=include_rows)
    options = {key: value for key, value in options.items() if value is not None}
    if baseline != "background":
        options["baseline"] = baseline
    for key in list(layout):
        if key not in ("bin_size", "bin_stride", "bin_aggregation", "max_display"):
            options[key] = layout.pop(key)
    figures, folder = visualizations or (), output_dir
    if unknown := [figure for figure in figures if figure not in FIGURES]:
        raise ValueError(f"There is no figure `{unknown[0]}`; the figures are {', '.join(FIGURES)}.")
    if engine not in ("n4m", "shap", "lime"):
        raise ValueError(f"There is no engine `{engine}` to explain; use `n4m`, `shap` or `lime`.")
    kind = "lime" if engine == "lime" else method
    if kind in ("lime", "occlusion") and {"waterfall", "force"} & set(figures):
        raise ValueError(f"The values of {kind} do not add up to the prediction, so they have no `waterfall` and no `force` figure.")
    fitted = core_model(model)
    if not isinstance(fitted, NativePipeline):
        raise ValueError("`explain` reads a model that `nirs4all.run` fitted: its result, `result.best`, or the `.n4a` file of `result.export` of nirs4all 1.11 or later.")
    for key in ("sample_indices", "background_indices"):
        if options.get(key) is not None:
            options[key] = np.asarray(options[key]).tolist()
    given = _given(data, sample_ids)
    if figures or folder is not None:
        if "dataset" not in given or len(given["dataset"]["dataset"]["sources"]) == 1:
            options["include_rows"] = True
        elif figures:
            raise ValueError(_ONE_SOURCE.format("`visualizations`"))
    if engine == "n4m":
        record = fitted.explain(**(given | options), method=method)
    else:
        from .explain_packages import explain_with

        x = given.pop("x", None)
        record = explain_with(engine, fitted, x, method=method, names=None, **(given | options))

    inputs = record.get("input_rows")
    if not include_rows:
        record_for_result = {k: v for k, v in record.items() if k not in ("input_rows", "group_values")}
    else:
        record_for_result = record
    index = record["output"]["index"]
    base = record["summary"]["base_value"]
    result = ExplainResult(
        values=np.asarray(record["attributions"], dtype=float)[:, :, index],
        feature_names=[group["label"] for group in record["groups"]],
        base_value=np.asarray(base) if isinstance(base, list) else base,
        kind=record["kind"],
        model_name=record["model_name"],
        n_samples=record["rows"]["count"],
        explanation=record_for_result,
    )
    if verbose:
        made = record["engine"]
        output = record["output"]["label"] or index
        print(f"{name}: {result.n_samples} rows explained by {record['kind']} of {made['name']} {made['version']}, output {output}")
        print(result.get_feature_importance(top_n=_of_figure(layout.get("max_display", 20), "summary", 20)))
    if figures or folder is not None:
        target = Path(folder) if folder is not None else Path("workspace") / "explanations" / uuid4().hex
        explained = None if inputs is None else np.asarray(inputs, dtype=float)
        _write(result, explained, target)
        if figures:
            _draw(result, record, target, figures, layout, plots_visible)
    return result


def _of_figure(value: Any, figure: str, default: Any) -> Any:
    """A layout option has one value, or one for each figure."""
    return value.get(figure, default) if isinstance(value, Mapping) else value


def _write(result: ExplainResult, x: np.ndarray | None, folder: Path) -> None:
    import pandas as pd

    folder.mkdir(parents=True, exist_ok=True)
    record = result.to_explanation_v1()
    result.to_dataframe().to_csv(folder / "shap_values.csv", index=False)
    if x is not None:
        names = record["feature_names"] if len(record["feature_names"]) == x.shape[1] else None
        pd.DataFrame(x, columns=names).to_csv(folder / "input_features.csv", index=False)
    (folder / "explanation_v1.json").write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
    result.visualizations["explanation_v1"] = folder / "explanation_v1.json"


def _draw(result: ExplainResult, record: dict[str, Any], folder: Path, figures: Sequence[str], layout: Mapping[str, Any], visible: bool) -> None:
    from nirs4all.visualization.core_charts import chart
    from nirs4all.visualization.display import close_figures, show_figures

    for figure in figures:
        path = folder / ("force.html" if figure == "force" else f"{figure}.png")
        options = {key: _of_figure(value, figure, None) for key, value in layout.items()
                   if figure != "waterfall" or key not in ("bin_stride", "bin_aggregation") or isinstance(value, Mapping)}
        if figure in ("force", "summary"):
            import matplotlib.pyplot as plt

            try:
                import shap
            except ImportError as error:
                raise ImportError('The summary and force figures need the package `shap`: pip install "nirs4all[explain]".') from error
            data = np.asarray(record.get("group_values", record["input_rows"]), dtype=float)
            if figure == "force":
                base = float(np.ravel(result.base_value)[0])
                shap.save_html(str(path), shap.force_plot(base, result.values[0], data[0], feature_names=result.feature_names, show=False))
                result.visualizations[figure] = path
                continue
            drawn = plt.figure(figsize=(10, 8))
            shap.summary_plot(result.values, data, feature_names=result.feature_names, max_display=options.get("max_display") or 20, show=False)
            plt.title("SHAP values of the samples")
        else:
            drawn = chart(figure, record, **options).figure()
        drawn.savefig(path, dpi=300, bbox_inches="tight")
        if visible:
            show_figures(drawn, block=True, close=True, context="SHAP plot")
        else:
            close_figures(drawn)
        result.visualizations[figure] = path
