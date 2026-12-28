"""The figures of ``nirs4all.explain``: those of the package ``shap``, and the spectrum with its important regions."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from nirs4all.visualization.display import close_figures, show_figures

_AGGREGATIONS: dict[str, Callable[..., np.ndarray]] = {
    "sum": np.sum, "mean": np.mean,
    "sum_abs": lambda x, axis: np.abs(x).sum(axis),
    "mean_abs": lambda x, axis: np.abs(x).mean(axis),
}


@dataclass
class ExplanationFigures:
    """Values with one row for each sample and one column for each group, and what their figures need.

    Attributes:
        values: The part of each group in each prediction.
        mean_abs: Mean absolute contribution of each group from Core.
        data: The measured value of each group.
        base_value: The prediction from which the values start.
        names: The names of the groups.
        axis_values: The position of each group on the axis of the spectra.
        axis_label: The name and the unit of this axis.
    """

    values: np.ndarray
    mean_abs: np.ndarray
    data: np.ndarray
    base_value: float
    names: list[str]
    axis_values: np.ndarray
    axis_label: str

    def draw(self, figure: str, path: Path, *, size: int, stride: int, aggregation: str, max_display: int = 20, visible: bool = False) -> None:
        """Write one figure of ``nirs4all.explain``. A bin has ``size`` groups, and the next one starts ``stride`` groups later."""
        import shap

        if aggregation not in _AGGREGATIONS:
            raise ValueError(f"bin_aggregation is {aggregation!r}. Use one of {', '.join(_AGGREGATIONS)}")
        if figure == "force":
            shap.save_html(str(path), shap.force_plot(self.base_value, self.values[0], self.data[0], feature_names=self.names, show=False))
            return
        bins = _bins(self.values.shape[1], size, stride)
        layout = f"bins of {size}, one every {stride}, {aggregation}"
        if figure == "spectral":
            drawn = self._spectral(bins, aggregation, layout)
        elif figure == "summary":
            drawn = plt.figure(figsize=(10, 8))
            shap.summary_plot(self.values, self.data, feature_names=self.names, max_display=max_display, show=False)
            plt.title("SHAP values of the samples")
        else:
            drawn = plt.figure(figsize=(12, 8))
            binned = shap.Explanation(
                values=_binned(self.values, bins, aggregation),
                base_values=np.full(len(self.values), self.base_value),
                data=_binned(self.data, bins, "mean"),
                feature_names=[self.names[part.start] if len(part) == 1 else f"{self.names[part.start]}–{self.names[part.stop - 1]}" for part in bins],
            )
            if figure == "beeswarm":
                shap.plots.beeswarm(binned, max_display=20, show=False)
                plt.title(f"SHAP values of the regions ({layout})")
            else:
                shap.plots.waterfall(binned[0], max_display=20, show=False)
                plt.title(f"From the base value to the prediction of the first sample ({layout})")
        drawn.savefig(path, dpi=300, bbox_inches="tight")
        if visible:
            show_figures(drawn, block=True, close=True, context="SHAP plot")
        else:
            close_figures(drawn)

    def _spectral(self, bins: list[range], aggregation: str, layout: str) -> Any:
        """The mean spectrum with its important regions, above the importance of each region."""
        order = np.argsort(self.axis_values)
        axis, spectrum = self.axis_values[order], self.data.mean(axis=0)[order]
        heights = _binned(self.mean_abs[None, order], bins, aggregation)[0]
        shares = heights / (heights.max() or 1.0)
        centers = np.array([axis[part].mean() for part in bins])
        colors = plt.colormaps["viridis"]
        figure, (top, bottom) = plt.subplots(2, 1, figsize=(16, 10), height_ratios=[2, 1.5], layout="constrained")
        top.plot(axis, spectrum, "k-")
        for part, share in zip(bins, shares, strict=True):
            if share > 0.2:
                top.axvspan(axis[part.start], axis[part.stop - 1], alpha=0.15 + 0.55 * share, color=colors(0.2 + 0.8 * share), linewidth=0, zorder=0)
        top.set(xlabel=self.axis_label, ylabel="Mean spectrum", title="Mean spectrum and its important regions")
        width = centers[1] - centers[0] if len(centers) > 1 else 10
        bottom.bar(centers, heights, width=0.9 * width, color=colors(0.2 + 0.8 * shares), edgecolor="black", linewidth=0.5)
        bottom.set(xlabel=self.axis_label, ylabel="Mean absolute SHAP value", title=f"Importance of each region ({layout})")
        figure.colorbar(plt.cm.ScalarMappable(plt.Normalize(0, 1), colors), ax=[top, bottom], label="Importance, 1 for the largest")
        return figure


def _bins(count: int, size: int, stride: int) -> list[range]:
    """Groups that are drawn together. A shorter last bin holds the groups that the others leave."""
    starts = list(range(0, max(count - size, 0) + 1, stride))
    following = starts[-1] + stride
    if starts[-1] + size < count and following < count:
        starts.append(following)
    return [range(start, min(start + size, count)) for start in starts]


def _binned(values: np.ndarray, bins: list[range], aggregation: str) -> np.ndarray:
    return np.stack([_AGGREGATIONS[aggregation](values[:, part.start:part.stop], axis=1) for part in bins], axis=1)
