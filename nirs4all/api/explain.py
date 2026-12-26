"""Explain the predictions of a fitted model: how much each column, or group of columns, moves them.

Core explains the complete fitted recipe with the explainers of nirs4all-methods, whoever its operators
belong to. ``engine="shap"`` and ``engine="lime"`` use these Python packages in their place.
"""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TypeAlias
from uuid import uuid4

import numpy as np

from nirs4all.data import DatasetConfigs
from nirs4all.data.dataset import SpectroDataset
from nirs4all.pipeline.dagml.rt import ModelFileNotFoundError

from .result import ExplainResult, RunResult
from .session import Session

# Type aliases for clarity
ModelSpec: TypeAlias = (
    dict[str, Any]               # Prediction dict from previous run
    | str                          # Path to bundle (.n4a) or config
    | Path                          # Path to bundle or config
    | RunResult                     # Captured DAG training result
)

DataSpec: TypeAlias = (
    str                          # Path to data folder
    | Path                         # Path to data folder
    | np.ndarray                   # X array
    | dict[str, Any]               # Dict with X key
    | SpectroDataset               # Direct SpectroDataset instance
    | DatasetConfigs                # Backward compat
)

FIGURES = ("spectral", "summary", "waterfall", "force", "beeswarm")
_AXES = {"wavelength": "Wavelength (nm)", "wavenumber": "Wavenumber (cm-1)", "feature_index": "Feature index"}


def explain(
    model: ModelSpec,
    data: DataSpec,
    *,
    name: str = "explain_dataset",
    session: Session | None = None,
    verbose: int = 1,
    plots_visible: bool = True,
    # SHAP-specific parameters
    n_samples: int | None = None,
    explainer_type: str = "auto",
    **shap_params: Any
) -> ExplainResult:
    """Explain the predictions of a model that ``nirs4all.run`` fitted.

    The columns are those of the data that you give: the explanation goes through every step of the recipe.
    A regression model is explained in the unit of its target, a classifier by the probability of each class.
    Nothing is fitted, and no target is read.

    Args:
        model: The result of ``nirs4all.run``, a row such as ``result.best``, or a ``.n4a`` file. A ``.n4a``
            with Python operators loads their fitted objects, which can run code: open only a file you trust.

        data: The rows to explain: a path, an array, ``{"X": X, "metadata": columns}``, a ``SpectroDataset``
            or a ``DatasetConfigs``. The background is drawn from them; see ``background_indices``.

        name: A name for the data, in the printed text.

        session: Not used by a model of Core; leave it out.

        verbose: 0 prints nothing.

        plots_visible: Show the figures of ``visualizations``.

        n_samples: Rows of the background, 100 by default. A value is a difference with their mean prediction.

        explainer_type: Method of the engine.

            - ``"auto"``: ``linear`` when every step is affine, as PLS after a derivative, else ``permutation``.
            - ``"linear"``: exact, from the coefficients of the complete pipeline.
            - ``"permutation"``: sampled, for any model.
            - ``"kernel"``: sampled, or exact when its budget holds every combination of groups.
            - ``"exact"``: every combination of at most 16 groups.

        **shap_params: More options.

            - ``engine``: ``"n4m"`` (default), ``"shap"`` or ``"lime"``. The last two need their package,
              explain columns one by one and have no ``linear``.
            - ``sample_indices``: rows of ``data`` to explain, all by default.
            - ``background_indices``: rows of ``data`` that the background is drawn from, all by default. To
              compare test rows with the training rows, give both in ``data`` and name them here.
            - ``group_width`` or ``group_ranges`` (``[[start, end], ...]``, the end excluded): columns that are
              explained together. With more than 20 columns, a sampled method takes groups of 20.
            - ``baseline``: ``"background"``, ``"mean"`` or ``"interpolate"``.
            - ``n_permutations``, ``n_coalitions`` and ``seed``.
            - ``output``: name or number of the target or the class of ``values``. The record has all of them.
            - ``feature_names``: names of the columns.
            - ``visualizations``: figures to draw, among ``"spectral"``, ``"summary"``, ``"waterfall"``,
              ``"force"`` and ``"beeswarm"``. They need the packages of ``nirs4all[explain]``.
            - ``output_dir``: folder of the figures, of the values in CSV and of the record in JSON.
            - ``bin_size``, ``bin_stride``, ``bin_aggregation`` and ``max_display``: layout of the figures,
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
        >>> nirs4all.explain("model.n4a", X_new, engine="shap", explainer_type="kernel")

    See Also:
        - :func:`nirs4all.run`: Train a pipeline
        - :func:`nirs4all.predict`: Make predictions
        - :class:`nirs4all.api.result.ExplainResult`: Result class
    """
    from .core_model import core_model, name_of, rows_to_explain

    options = dict(shap_params)
    engine = options.pop("engine", None) or "n4m"
    layout: dict[str, Any] = {key: options.pop(key) for key in ("bin_size", "bin_stride", "bin_aggregation", "max_display") if key in options}
    figures, folder = options.pop("visualizations", None) or (), options.pop("output_dir", None)
    if unknown := [figure for figure in figures if figure not in FIGURES]:
        raise ValueError(f"There is no figure `{unknown[0]}`; the figures are {', '.join(FIGURES)}.")
    if "waterfall" in figures:
        _check_waterfall(layout)
    if session is not None:
        raise ValueError("`session` is not used to explain: pass the result of `nirs4all.run` or its `.n4a` file as `model`.")
    if engine not in ("n4m", "shap", "lime"):
        raise ValueError(f"There is no engine `{engine}` to explain; use `n4m`, `shap` or `lime`.")
    if isinstance(model, (str, Path)) and Path(model).suffix == ".n4a" and not Path(model).exists():
        raise ModelFileNotFoundError("explain", model)
    fitted = core_model(model)
    if fitted is None:
        raise ValueError("`explain` reads a model that `nirs4all.run` fitted: its result, `result.best`, or the `.n4a` file of `result.export`. Core did not fit this one: its recipe has a part that Core does not run yet, or it comes from an earlier version.")
    if n_samples is not None:
        options["n_background"] = n_samples
    x, given = rows_to_explain(fitted, data)
    if engine == "n4m":
        record = fitted.explain(**(given | options), method=explainer_type)
    else:
        from .explain_packages import explain_with

        if "metadata" in given:
            raise ValueError(f"engine='{engine}' reads the columns alone, without `metadata`; use the default engine.")
        record = explain_with(engine, fitted, x, method=explainer_type, names=given.get("feature_names"), **options)

    index = record["output"]["index"]
    base = np.asarray(record["expected_value"])[:, index]
    result = ExplainResult(
        shap_values=np.asarray(record["attributions"], dtype=float)[:, :, index],
        feature_names=[group["label"] for group in record["groups"]],
        base_value=float(base[0]) if np.ptp(base) <= 1e-12 * max(1.0, abs(base[0])) else base,
        explainer_type=record["kind"],
        model_name=name_of(fitted),
        n_samples=record["rows"]["count"],
        explanation=record,
    )
    if verbose:
        made = record["engine"]
        output = record["output"]["label"] or index
        print(f"{name}: {result.n_samples} rows explained by {record['kind']} of {made['name']} {made['version']}, output {output}")
        print(result.get_feature_importance(top_n=layout.get("max_display", 20)))
    if figures or folder is not None:
        target = Path(folder) if folder is not None else Path("workspace") / "explanations" / uuid4().hex
        explained = x[record["rows"]["sample_indices"]]
        _write(result, explained, target)
        _draw(result, explained, target, figures, layout, plots_visible)
    return result


def _of_figure(value: Any, figure: str, default: Any) -> Any:
    """A layout option has one value, or one for each figure."""
    return value.get(figure, default) if isinstance(value, Mapping) else value


def _check_waterfall(layout: Mapping[str, Any]) -> None:
    """A waterfall is a sum, so its bins share no column. A value for all the figures leaves it as it is."""
    size = _of_figure(layout.get("bin_size"), "waterfall", None)
    own = {key: value["waterfall"] for key, value in layout.items() if isinstance(value, Mapping) and "waterfall" in value}
    if own.get("bin_stride", size) != size or own.get("bin_aggregation", "sum") != "sum":
        raise ValueError("The bins of a waterfall are disjoint and summed: give it a `bin_stride` equal to its `bin_size`, and `bin_aggregation` 'sum'.")


def _write(result: ExplainResult, x: np.ndarray, folder: Path) -> None:
    import pandas as pd

    folder.mkdir(parents=True, exist_ok=True)
    record = result.to_explanation_v1()
    result.to_dataframe().to_csv(folder / "shap_values.csv", index=False)
    names = record["feature_names"] if len(record["feature_names"]) == x.shape[1] else None
    pd.DataFrame(x, columns=names).to_csv(folder / "input_features.csv", index=False)
    (folder / "explanation_v1.json").write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
    result.visualizations["explanation_v1"] = folder / "explanation_v1.json"


def _draw(result: ExplainResult, x: np.ndarray, folder: Path, figures: Sequence[str], layout: Mapping[str, Any], visible: bool) -> None:
    """Draw the figures. Each group of columns is one mark, at the mean of its columns."""
    if not figures:
        return
    from nirs4all.visualization.analysis.shap import ShapAnalyzer

    record = result.to_explanation_v1()
    groups, labels = record["groups"], list(result.feature_names or [])
    if not record["additive"] and {"waterfall", "force"} & set(figures):
        raise ValueError(f"The values of {record['kind']} do not add up to the prediction, so they have no `waterfall` and no `force` figure.")
    if len(record["feature_names"]) != x.shape[1]:
        raise ValueError("The figures draw one row of data for each sample, and this model reads several scans of each. Leave `visualizations` out: `output_dir` has the values.")
    analyzer = ShapAnalyzer()
    analyzer.shap_values = result.values
    analyzer.data = np.stack([x[:, group["feature_start"]:group["feature_end"]].mean(axis=1) for group in groups], axis=1)
    analyzer.base_value, analyzer.feature_names = float(np.mean(np.asarray(result.base_value))), labels
    centers = [(group["axis_start"] + group["axis_end"]) / 2 for group in groups]
    for figure in figures:
        path = folder / ("force.html" if figure == "force" else f"{figure}.png")
        # The user counts the columns of a bin, which holds whole groups.
        size, stride = (max(1, round(_of_figure(layout.get(key, default), figure, default) * len(groups) / x.shape[1])) for key, default in (("bin_size", 20), ("bin_stride", 10)))
        analyzer.bin_size, analyzer.bin_stride = min(size, len(groups)), stride
        analyzer.bin_aggregation = _of_figure(layout.get("bin_aggregation", "sum"), figure, "sum")
        options: dict[str, Any] = {"output_path": str(path), "plots_visible": visible}
        if figure == "spectral":
            analyzer.plot_spectral_importance(feature_names=labels, axis_values=centers, axis_label=_AXES[record["axis"]["kind"]], **options)
        elif figure == "summary":
            analyzer.plot_summary(feature_names=labels, max_display=layout.get("max_display", 20), **options)
        elif figure == "force":
            analyzer.plot_force(feature_names=labels, **options)
        elif figure == "beeswarm":
            analyzer.plot_beeswarm_binned(feature_labels=labels, **options)
        else:
            # A waterfall is a sum: its bins share no column.
            analyzer.bin_stride, analyzer.bin_aggregation = analyzer.bin_size, "sum"
            analyzer.plot_waterfall_binned(feature_labels=labels, **options)
        result.visualizations[figure] = path
