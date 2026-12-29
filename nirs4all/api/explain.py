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
    bin_size: float | Mapping[str, float] | None = None,
    bin_stride: float | Mapping[str, float] | None = None,
    bin_aggregation: str | Mapping[str, str] | None = None,
    max_display: int | Mapping[str, int] | None = None,
) -> ExplainResult:
    """Explain the predictions of a model that ``nirs4all.run`` fitted.

    By default the explanation follows the whole recipe back to the columns of the data.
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
            - ``"vip"`` and ``"selectivity_ratio"``: one profile on the inputs of a native fitted regressor.
              VIP needs latent components and combines all targets.
            - ``"coefficients"``: signed slopes on the measured bands of an affine recipe.
              With non-affine preprocessing, standardized coefficients on the inputs of the regressor.
              For all three profiles, groups report the mean absolute value and only ``spectral`` applies.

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
        output: Name or number of the target or class of ``values``. VIP uses all targets together.
        feature_names: Names of the columns.
        visualizations: Figures to draw, among ``"spectral"``, ``"summary"``, ``"waterfall"``,
            ``"force"`` and ``"beeswarm"``. Only ``summary`` and ``force`` need the package ``shap``.
        output_dir: Folder of the figures, the values in CSV and the record in JSON.
        bin_size, bin_stride, bin_aggregation, max_display: Layout of the figures, as one value or as a
            dictionary by figure. A bin counts columns of the data. A waterfall uses disjoint sums and
            ignores a shared stride or aggregation.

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
    from nirs4all_core._native import explanation_figures

    options = {"n_background": n_background, "background_indices": background_indices, "sample_indices": sample_indices,
                   "output": output, "feature_names": feature_names, "group_width": group_width, "group_ranges": group_ranges,
                   "n_permutations": n_permutations, "n_coalitions": n_coalitions, "lime_kernel_width": lime_kernel_width,
                   "lime_ridge": lime_ridge, "random_state": random_state, "include_rows": include_rows}
    options = {key: value for key, value in options.items() if value is not None}
    if baseline != "background":
        options["baseline"] = baseline
    figures, folder = visualizations or (), output_dir
    layout = {"bin_size": bin_size, "bin_stride": bin_stride, "bin_aggregation": bin_aggregation, "max_display": max_display}
    layouts = explanation_figures(engine, method, list(figures), {key: value for key, value in layout.items() if value is not None})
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
    base = record["summary"].get("base_value")
    if record.get("scope") == "global":
        values = np.asarray(record["values"], dtype=float)
    else:
        values = np.asarray(record["attributions"], dtype=float)[:, :, index]
    result = ExplainResult(
        values=values,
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
        limit = max_display.get("summary", 20) if isinstance(max_display, Mapping) else max_display
        print(result.get_feature_importance(top_n=limit if limit is not None else 20))
    if figures or folder is not None:
        target = Path(folder) if folder is not None else Path("workspace") / "explanations" / uuid4().hex
        explained = None if inputs is None else np.asarray(inputs, dtype=float)
        _write(result, explained, target)
        if figures:
            _draw(result, record, target, figures, layouts, plots_visible)
    return result


def _write(result: ExplainResult, x: np.ndarray | None, folder: Path) -> None:
    import pandas as pd

    folder.mkdir(parents=True, exist_ok=True)
    record = result.to_explanation_v1()
    filename = "importance.csv" if result.values.ndim == 1 else "shap_values.csv"
    result.to_dataframe().to_csv(folder / filename, index=False)
    if x is not None:
        names = record["feature_names"] if len(record["feature_names"]) == x.shape[1] else None
        pd.DataFrame(x, columns=names).to_csv(folder / "input_features.csv", index=False)
    (folder / "explanation_v1.json").write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
    result.visualizations["explanation_v1"] = folder / "explanation_v1.json"


def _draw(result: ExplainResult, record: dict[str, Any], folder: Path, figures: Sequence[str], layouts: Mapping[str, Any], visible: bool) -> None:
    from nirs4all.visualization.core_charts import chart
    from nirs4all.visualization.display import close_figures, show_figures

    for figure in figures:
        path = folder / ("force.html" if figure == "force" else f"{figure}.png")
        options = layouts[figure]
        if figure in ("force", "summary"):
            import matplotlib.pyplot as plt

            try:
                import shap
            except ImportError as error:
                raise ImportError('The summary and force figures need the package `shap`: pip install "nirs4all[explain]".') from error
            data = np.asarray(record.get("group_values", record["input_rows"]), dtype=float)
            if figure == "force":
                base = float(np.asarray(result.base_value).flat[0])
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
