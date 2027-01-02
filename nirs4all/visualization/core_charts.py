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
        from nirs4all_core._charts import draw_chart

        return draw_chart(self.description, format)

    def _repr_mimebundle_(self, **kwargs: Any) -> dict[str, str | bytes]:
        """Show the renderer's picture in a notebook, in the format it gives."""
        from nirs4all_core._charts import draw_chart

        if "renderer" not in self.description:
            return {"image/svg+xml": self.svg()}
        kind, content = draw_chart(self.description, None)
        mime = {"svg": "image/svg+xml", "html": "text/html", "png": "image/png", "pdf": "application/pdf"}
        return {mime[kind]: content.decode() if kind in ("svg", "html") else content}

    def save(self, path: str | Path) -> Path:
        """Write a picture in the requested format. Core draws SVG or PNG by default."""
        path = Path(path)
        if "renderer" not in self.description and path.suffix not in (".svg", ".png"):
            raise ValueError(f"Core draws .svg and .png files, not {path.name!r}; for another format use chart.figure().savefig(...)")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self._draw(path.suffix[1:]))
        return path

    def figure(self, *, projection: str | None = None) -> Figure:
        """Draw the chart with matplotlib. ``projection="3d"`` puts the lines of ``spectra`` along their target."""
        import matplotlib.pyplot as plt

        panels, columns = self.description["panels"], self.description["columns"]
        rows = math.ceil(len(panels) / columns)
        kind = self.description["chart"]
        size = {"spectral": (16, 10), "beeswarm": (12, 8), "waterfall": (12, 8)}.get(kind, (max(6.4, 5 * columns), 4.5 * rows))
        figure = plt.figure(figsize=size, layout="constrained")
        grid = figure.add_gridspec(rows, columns, height_ratios=[2, 1.5] if kind == "spectral" and rows == 2 else None)
        figure.suptitle(self.description["title"])
        legend = dict(self.description["legend"])
        for at, panel in enumerate(panels):
            self._panel(figure, figure.add_subplot(grid[at], projection=projection), panel, legend, projection == "3d")
        return figure

    def _panel(self, figure: Figure, axes: Axes, panel: dict[str, Any], legend: dict[str, str], depth: bool) -> None:
        import matplotlib as mpl
        from matplotlib.colors import to_rgba

        spectral = self.description["chart"] == "spectral"
        scale = panel["color_scale"]
        if scale:
            ends = sorted((scale["low"], scale["high"]))
            palette = mpl.colormaps[_PALETTES[scale["palette"]]]
            colors = mpl.cm.ScalarMappable(mpl.colors.Normalize(*ends), palette if ends[0] == scale["low"] else palette.reversed())
        shown: dict[str | None, Any] = {}
        for series in panel["series"]:
            if series["kind"] == "boxes":
                Chart._boxes(axes, series, legend)
                return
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
                    artist, = axes.plot(x, *place, style, color=own, alpha=series.get("opacity"), linewidth=1.5 if spectral or series["dashed"] else 0.8)
                    shown.setdefault(series["names"][at] if series["dashed"] else name, artist)
            elif series["kind"] == "spans":
                for (left, right), share in zip(series["bounds"], values, strict=True):
                    axes.axvspan(left, right, alpha=0.15 + 0.55 * share, color=colors.to_rgba(0.2 + 0.8 * share), linewidth=0, zorder=0)
            elif series["kind"] == "waterfall":
                base, height = series["base"], series["height"]
                bars = axes.barh(range(len(base)), height, left=base, color=[legend[key] for key in series["color"]["categories"]])
                axes.use_sticky_edges = False
                axes.margins(x=0.08)
                axes.bar_label(bars, fmt="%+.3f", label_type="center")
                axes.axvline(base[0], linestyle="--", color="gray")
                axes.axvline(base[-1] + height[-1], color="gray")
            elif series["kind"] == "band":
                low, high = (np.asarray(series[side], dtype=np.float64) for side in ("low", "high"))
                shown.setdefault(name, axes.fill_between(x, low, high, color=legend[name], alpha=0.25, linewidth=0))
            elif series["kind"] == "points":
                shown.setdefault(name, axes.scatter(x, series["y"], s=14, color=color(len(x)), alpha=0.7, marker="x" if series.get("crossed") else "o"))
            elif series["kind"] == "bars":
                if spectral:
                    bars = axes.bar(x, series["height"], series["width"], series["base"], color=colors.to_rgba(0.2 + 0.8 * values), edgecolor="black", linewidth=0.5)
                else:
                    bars = axes.bar(x, series["height"], series["width"], series["base"], color=color(len(x)), alpha=0.7 if name else 1.0)
                shown.setdefault(name, bars)
            else:
                texts = series["texts"]
                cells = colors.to_rgba(np.ma.masked_invalid(values)).reshape(len(texts), -1, 4)
                axes.imshow(cells, aspect="auto")
                for row, line in enumerate(texts):
                    for column, text in enumerate(line):
                        red, green, blue, filled = cells[row, column]
                        light = not filled or 0.299 * red + 0.587 * green + 0.114 * blue > 0.55
                        axes.text(column, row, text, ha="center", va="center", color="black" if light else "white")
        axes.set_title(textwrap.fill(panel["title"], 60), fontsize="medium")
        for side in ("x", "y"):
            axis = panel[side]
            title = f"{axis['label']} ({axis['unit']})" if axis["unit"] else axis["label"]
            if depth and side == "y":
                axes.set(zlabel=title)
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
        if scale and (not spectral or len(figure.axes) == 2):
            figure.colorbar(colors, ax=figure.axes if spectral else axes, label=scale["label"])
        named = {name: artist for name, artist in shown.items() if name is not None}
        if named and not spectral and not self.description.get("hide_legend"):
            axes.legend(named.values(), named.keys(), fontsize="small")


    @staticmethod
    def _boxes(axes: Axes, series: dict[str, Any], legend: dict[str, str]) -> None:
        """Boxes with texts and the lines between them, from top to bottom."""
        from matplotlib.patches import Patch, Rectangle

        places = list(zip(series["x"], series["y"], strict=True))
        for start, end in series["links"]:
            (x1, y1), (x2, y2) = places[start], places[end]
            axes.plot([x1, x2], [y1 + 0.35, y2 - 0.35], color="#6b7280", linewidth=1.2, zorder=1)
        kinds = series["color"]["categories"]
        for (x, y), lines, kind in zip(places, series["texts"], kinds, strict=True):
            axes.add_patch(Rectangle((x - 0.45, y - 0.35), 0.9, 0.7, facecolor=legend[kind], edgecolor="#374151", zorder=2))
            axes.text(x, y, "\n".join(lines), ha="center", va="center", fontsize="x-small", zorder=3)
        axes.set(xlim=(min(series["x"]) - 0.6, max(series["x"]) + 0.6), ylim=(max(series["y"]) + 0.6, min(series["y"]) - 0.6))
        axes.set_axis_off()
        used = {kind: Patch(facecolor=legend[kind], label=kind) for kind in kinds}
        axes.legend(handles=list(used.values()), fontsize="small", ncols=len(used), loc="upper center", bbox_to_anchor=(0.5, 0))


def chart(
    name: str,
    explanation: Any = None,
    dataset: Any = None,
    *,
    results: Any = None,
    pipeline: Any = None,
    random_state: int | None = None,
    file: str | Path | None = None,
    renderer: Any = None,
    **options: Any,
) -> Chart:
    """Make a chart of a dataset, of a recipe or of an explanation. Core computes every number.

    The results, the models and the predictions have their own charts: see ``result.models.chart``, ``result.best.chart`` and
    ``predictions.chart``.

    Charts of a ``dataset``: ``spectra``, ``spectral_distribution``, ``folds``, ``targets`` and ``exclusion_chart``, which shows the
    rows that the run of ``results`` left out.

    Charts of an ``explanation``: a fitted profile gives ``spectral``. A row explanation made with ``include_rows=True`` also gives
    ``beeswarm`` and ``waterfall``. The options are ``bin_size``, ``bin_stride``, ``bin_aggregation`` and ``max_display``.
    ``preprocessing_planes``, ``preprocessing_measures`` and ``dataset_distances`` show the answer of ``nirs4all.compare_preprocessings``.

    ``augment_chart`` and ``augment_details_chart`` are steps of a recipe only.

    Args:
        name: The name of the chart.
        explanation: The answer of ``nirs4all.explain`` or of ``nirs4all.compare_preprocessings``.
        dataset: What ``nirs4all.run`` takes: ``(X, y)``, a file, a dictionary or a dataset.
        results: For ``exclusion_chart``: what ``nirs4all.run`` gave for this dataset.
        pipeline: For ``folds``: the recipe, to see the folds of its run on ``dataset`` before a model is fitted.
        random_state: The random state of that run.
        file: Save the chart to this path. Core draws SVG and PNG.
        renderer: A host operator name or a function of one description returning a matplotlib Figure or file content.
        **options: The options of the chart, such as ``bins``.

    Examples:
        >>> from nirs4all import chart
        >>> chart("spectra", dataset=(X, y)).save("spectra.svg")
        >>> chart("spectral", nirs4all.explain(result, X_new)).figure()
    """
    from nirs4all_core._charts import chart as core_chart
    from nirs4all_io import DataProvider

    from nirs4all.api.core_run import _as_written, _column_names, _named_columns, _with_steps, dataset_of, methods_library
    from nirs4all.api.results import ExplainResult

    if isinstance(explanation, ExplainResult):
        explanation = explanation.explanation

    if random_state is not None:
        options["random_state"] = random_state
    if isinstance(dataset, DataProvider):
        dataset = dataset.materialize()
    if dataset is not None:
        dataset = dataset_of(dataset)
    if pipeline is not None:
        from nirs4all.hosts import PythonHost

        pipeline = _as_written(pipeline, named=False)
        if dataset is not None:
            tables = [_column_names(dataset)]
            pipeline = _with_steps(pipeline, lambda steps: _named_columns(steps, tables))
        options["pipeline"] = pipeline
        options["host"] = PythonHost()
        options.setdefault("methods_library_path", methods_library())
    drawing = Chart(core_chart(name, explanation, dataset, results=results, renderer=renderer, **options))
    if file is not None:
        drawing.save(file)
    return drawing
