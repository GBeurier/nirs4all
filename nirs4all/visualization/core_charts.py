"""The charts of Core, with matplotlib as a second renderer.

Core computes the numbers of a chart and draws it as SVG or PNG. ``Chart.figure`` draws the
same numbers with matplotlib, for a window or for further changes.
"""

from __future__ import annotations

import math
import textwrap
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

_PALETTES = {"viridis": "viridis", "blues": "Blues", "red_yellow_green": "RdYlGn"}


class Chart:
    """One chart. ``description`` has its numbers, axes, units and colours (``nirs4all.chart.v1``)."""

    def __init__(self, description: dict[str, Any]) -> None:
        self.description = description

    def svg(self) -> str:
        """The picture of Core as SVG text."""
        return self._draw("svg").decode()

    def png(self) -> bytes:
        """The picture of Core as the content of a PNG file."""
        return self._draw("png")

    def _draw(self, format: str) -> bytes:
        from nirs4all_core import draw_chart

        return draw_chart(self.description, format)

    def _repr_svg_(self) -> str:
        return self.svg()

    def save(self, path: str | Path) -> Path:
        """Write the picture of Core. The name ends with ``.svg`` or ``.png``."""
        path = Path(path)
        if path.suffix not in (".svg", ".png"):
            raise ValueError(f"Core draws .svg and .png files, not {path.name!r}; for another format use chart.figure().savefig(...)")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self._draw(path.suffix[1:]))
        return path

    def figure(self, *, projection: str | None = None) -> Figure:
        """Draw the chart with matplotlib. ``projection="3d"`` puts the lines of ``spectra`` along their target."""
        import matplotlib.pyplot as plt

        panels, columns = self.description["panels"], self.description["columns"]
        rows = math.ceil(len(panels) / columns)
        figure = plt.figure(figsize=(max(6.4, 5 * columns), 4.5 * rows), layout="constrained")
        figure.suptitle(self.description["title"])
        legend = dict(self.description["legend"])
        for at, panel in enumerate(panels, start=1):
            self._panel(figure, figure.add_subplot(rows, columns, at, projection=projection), panel, legend, projection == "3d")
        return figure

    @staticmethod
    def _panel(figure: Figure, axes: Axes, panel: dict[str, Any], legend: dict[str, str], depth: bool) -> None:
        import matplotlib as mpl
        from matplotlib.colors import to_rgba

        scale = panel["color_scale"]
        if scale:
            ends = sorted((scale["low"], scale["high"]))
            palette = mpl.colormaps[_PALETTES[scale["palette"]]]
            colors = mpl.cm.ScalarMappable(mpl.colors.Normalize(*ends), palette if ends[0] == scale["low"] else palette.reversed())
        shown: dict[str, Any] = {}
        for series in panel["series"]:
            name = series["color"].get("category")
            values = np.array(series["color"].get("values", []), dtype=np.float64)

            def color(count: int, name: str | None = name, values: np.ndarray = values) -> Any:
                return [to_rgba(legend[name])] * count if name else colors.to_rgba(np.ma.masked_invalid(values))

            x = np.asarray(series.get("x", []), dtype=np.float64)
            if series["kind"] == "lines":
                lines = np.array(series["y"], dtype=np.float64).reshape(-1, len(x))
                style = "--" if series["dashed"] else "-"
                for at, (line, own) in enumerate(zip(lines, color(len(lines)), strict=True)):
                    place = (np.full(len(x), at if name else values[at]), line) if depth else (line,)
                    artist, = axes.plot(x, *place, style, color=own, linewidth=1.5 if series["dashed"] else 0.8)
                    shown.setdefault(series["names"][at] if series["dashed"] else name, artist)
            elif series["kind"] == "points":
                shown.setdefault(name, axes.scatter(x, series["y"], s=14, color=color(len(x)), alpha=0.7))
            elif series["kind"] == "bars":
                bars = axes.bar(x, series["height"], series["width"], series["base"], color=color(len(x)), alpha=0.7 if name else 1.0)
                shown.setdefault(name, bars)
            else:
                texts = series["texts"]
                cells = colors.to_rgba(np.ma.masked_invalid(values)).reshape(len(texts), -1, 4)
                axes.imshow(cells, aspect="auto")
                for row, line in enumerate(texts):
                    for column, text in enumerate(line):
                        light = cells[row, column, :3] @ (0.299, 0.587, 0.114) > 0.55
                        axes.text(column, row, text, ha="center", va="center", color="black" if light else "white")
        axes.set_title(textwrap.fill(panel["title"], 60), fontsize="medium")
        for side in ("x", "y"):
            axis = panel[side]
            title = f"{axis['label']} ({axis['unit']})" if axis["unit"] else axis["label"]
            if depth and side == "y":
                axes.set_zlabel(title)
                axes.set_ylabel(scale["label"] if scale else "Class")
                continue
            axes.set(**{f"{side}label": title})
            if axis["categories"] is not None:
                axes.set(**{f"{side}ticks": range(len(axis["categories"])), f"{side}ticklabels": axis["categories"]})
            if axis["limits"]:
                axes.set(**{f"{side}lim": axis["limits"]})
            inverted = getattr(axes, f"{side}axis_inverted")()
            if axis["reversed"] != inverted:
                getattr(axes, f"invert_{side}axis")()
        if panel["x"]["categories"] is not None and max(map(len, panel["x"]["categories"]), default=0) > 8:
            axes.tick_params("x", rotation=45)
        if scale:
            figure.colorbar(colors, ax=axes, label=scale["label"])
        shown.pop(None, None)
        if shown:
            axes.legend(shown.values(), shown.keys(), fontsize="small")


def chart(
    name: str,
    result: Any = None,
    dataset: Any = None,
    *,
    by_repetition: bool | str | None = None,
    repetition_method: str | None = None,
    repetition_exclude_outliers: bool = False,
    **options: Any,
) -> Chart:
    """Make a chart of a run or of a dataset. Core computes every number.

    Charts of a ``result``: ``observed_predicted``, ``residuals``, ``top_models``, ``confusion_matrix``,
    ``score_heatmap`` and ``score_distribution``. Charts of a ``dataset``: ``spectra``, ``folds`` and ``targets``.

    Args:
        name: The name of the chart.
        result: A result of ``nirs4all.run``, its ``predictions``, or a result or experiment of Core.
        dataset: A ``SpectroDataset`` or a dataset of Core. With a ``result``, the name of the dataset to show.
        by_repetition: Join the predictions of the scans of a specimen, as ``Predictions.top`` does.
        repetition_method: ``"mean"``, ``"median"`` or ``"vote"``.
        repetition_exclude_outliers: Leave out the outliers of a specimen.
        **options: ``metric``, ``rank_partition`` (``"val"`` by default), ``partition``, ``scope`` (``"refit"``,
            ``"cv"``, ``"average"`` or ``"all"``), ``k`` models, ``model``, ``bins``, and for the heatmap ``x``, ``y``
            (``dataset``, ``model``, ``steps``, ``config``, ``variant``, ``fold`` or ``partition``) and ``aggregate``
            (``"mean"``, ``"median"``, ``"best"`` or ``"worst"``).

    Examples:
        >>> from nirs4all.visualization import chart
        >>> chart("top_models", result, k=3).save("top_models.svg")
        >>> chart("score_heatmap", result, x="model", y="steps").figure()
    """
    from nirs4all_core import chart as core_chart

    from nirs4all.data._predictions.core_results import core_results, specimen_entries
    from nirs4all.data.core_record import core_dataset, core_folds
    from nirs4all.data.dataset import SpectroDataset
    from nirs4all.data.predictions import Predictions

    predictions = getattr(result, "predictions", result)
    if isinstance(predictions, Predictions):
        entries = specimen_entries(predictions, by_repetition, repetition_method, repetition_exclude_outliers) if by_repetition else predictions.filter_predictions()
        result = core_results(entries)
    elif by_repetition:
        options["by_sample"] = {"column": None if by_repetition is True else by_repetition, "method": repetition_method or "mean", "exclude_outliers": repetition_exclude_outliers}
    if isinstance(dataset, SpectroDataset):
        folds = dataset.folds
        dataset = core_dataset(dataset)
        result = core_folds(folds) if folds else result
    description = core_chart(name, result, dataset, **options)
    if by_repetition:
        column = getattr(predictions, "repetition_column", "repetition") if by_repetition is True else by_repetition
        description["title"] += f", scans joined by {column}"
    return Chart(description)
