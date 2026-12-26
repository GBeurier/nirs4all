"""Binned SHAP figures show exact sums of exact linear attributions.

The model is linear, so the attribution of a column is its slope times its distance to the background mean.
Replaces 1.10.0 tests which only checked that a result object exists.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

import nirs4all

pytestmark = pytest.mark.sklearn


@pytest.fixture(scope="module")
def explained(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, np.ndarray, np.ndarray, Any]:
    pytest.importorskip("shap")
    rng = np.random.default_rng(5)
    x = rng.normal(size=(40, 60)) + 3
    y = 2 * x[:, 4] - x[:, 31] + 0.5 * x[:, 45]
    folder = tmp_path_factory.mktemp("shap")
    with nirs4all.run([MinMaxScaler(), roles.SavitzkyGolay(window_length=11, polyorder=3, mode="interp"), PLSRegression(6)], (x, y), engine="dag-ml", workspace_path=folder, save_charts=False, verbose=0) as result:
        archive = result.export(folder / "model.n4a")
    model = make_pipeline(MinMaxScaler(), roles.SavitzkyGolay(window_length=11, polyorder=3, mode="interp"), PLSRegression(6)).fit(x, y)
    # An affine model gives its slopes by finite differences, whatever its preprocessing.
    origin = np.zeros((1, x.shape[1]))
    slopes = np.ravel(model.predict(np.eye(x.shape[1]))) - np.ravel(model.predict(origin))
    return archive, x, slopes * (x - x.mean(axis=0)), model


def test_figure_bins_sum_exact_attributions(explained: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import matplotlib.axes
    import shap

    archive, x, attributions, model = explained
    bars: list[np.ndarray] = []
    waterfalls: list[Any] = []
    draw_bars, draw_waterfall = matplotlib.axes.Axes.bar, shap.plots.waterfall
    monkeypatch.setattr(matplotlib.axes.Axes, "bar", lambda self, x, height, *a, **k: (bars.append(np.asarray(height)), draw_bars(self, x, height, *a, **k))[1])
    monkeypatch.setattr(shap.plots, "waterfall", lambda explanation, *a, **k: (waterfalls.append(explanation), draw_waterfall(explanation, *a, **k))[1])
    result = nirs4all.explain(
        archive, x, explainer_type="linear", plots_visible=False, verbose=0, visualizations=["spectral", "waterfall"],
        bin_size={"spectral": 10, "waterfall": 20}, bin_stride={"spectral": 5, "waterfall": 20}, bin_aggregation={"spectral": "mean", "waterfall": "sum"},
    )
    np.testing.assert_allclose(result.values, attributions, atol=1e-6)
    np.testing.assert_allclose(np.asarray(result.values).sum(axis=1) + result.base_value, np.ravel(model.predict(x)), atol=1e-6)
    importance = np.abs(attributions).mean(axis=0)
    assert any(len(heights) == 11 and np.allclose(heights, [importance[start:start + 10].mean() for start in range(0, 51, 5)], atol=1e-6) for heights in bars)
    waterfall, = waterfalls
    np.testing.assert_allclose(waterfall.values, attributions[0].reshape(3, 20).sum(axis=1), atol=1e-6)
    assert np.sum(waterfall.values) + waterfall.base_values == pytest.approx(np.ravel(model.predict(x[:1]))[0], abs=1e-6)
    assert all(Path(result.visualizations[kind]).stat().st_size > 0 for kind in ("spectral", "waterfall"))


@pytest.mark.parametrize("size, stride, starts", [(8, 8, range(0, 60, 8)), (20, 15, (0, 15, 30, 45)), (80, 10, (0,))],
                         ids=["disjoint", "overlapping", "wider-than-the-spectrum"])
def test_spectral_figure_shows_the_last_channels(size: int, stride: int, starts: Any, explained: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    import matplotlib.axes

    archive, x, attributions, _ = explained
    bars: list[np.ndarray] = []
    draw_bars = matplotlib.axes.Axes.bar
    monkeypatch.setattr(matplotlib.axes.Axes, "bar", lambda self, x, height, *a, **k: (bars.append(np.asarray(height)), draw_bars(self, x, height, *a, **k))[1])
    nirs4all.explain(archive, x, explainer_type="linear", plots_visible=False, verbose=0,
                     visualizations=["spectral"], bin_size=size, bin_stride=stride)
    importance = np.abs(attributions).mean(axis=0)
    heights, = bars
    np.testing.assert_allclose(heights, [importance[start:start + size].sum() for start in starts], atol=1e-6)


@pytest.mark.parametrize("options, reason", [
    ({"visualizations": ["waterfall"], "bin_size": {"waterfall": 20}, "bin_stride": {"waterfall": 10}}, "disjoint"),
    ({"visualizations": ["waterfall"], "bin_aggregation": {"waterfall": "mean"}}, "disjoint"),
    ({"visualizations": [], "explainer_type": "invalid_explainer_type"}, "permutation"),
], ids=["overlapping-waterfall", "averaged-waterfall", "unknown-explainer"])
def test_wrong_explanation_requests_are_refused(options: dict[str, Any], reason: str, explained: Any) -> None:
    """Overlapping waterfall bins count a column twice. Published 1.10.0 refuses them too; its private test engine drew them."""
    archive, x, _, _ = explained
    with pytest.raises(ValueError, match=reason):
        nirs4all.explain(archive, x, plots_visible=False, verbose=0, **options)


def test_spectral_figure_uses_supplied_axis_and_keeps_legacy_label():
    pytest.importorskip("shap")
    import matplotlib

    matplotlib.use("Agg")
    from nirs4all.visualization.analysis.shap import ShapAnalyzer

    analyzer = ShapAnalyzer()
    figures = []
    analyzer._finalize_figure = lambda fig=None, *, plots_visible: figures.append(fig)
    analyzer.shap_values = np.random.default_rng(0).normal(size=(4, 6))
    analyzer.data = np.ones((4, 6))
    analyzer.bin_size, analyzer.bin_stride, analyzer.bin_aggregation = 2, 2, "sum"
    analyzer.plot_spectral_importance(feature_names=[str(1100 + 2 * index) for index in range(6)], plots_visible=False,
                                      axis_values=[1100.0 + 2 * index for index in range(6)], axis_label="Wavelength (nm)")
    analyzer.plot_spectral_importance(feature_names=[f"transformed_{index}" for index in range(6)], plots_visible=False,
                                      axis_values=list(range(6)), axis_label="Transformed feature index")
    analyzer.plot_spectral_importance(feature_names=[str(4000 + index) for index in range(6)], plots_visible=False)
    assert [figure.axes[0].get_xlabel() for figure in figures] == ["Wavelength (nm)", "Transformed feature index", "Wavelength (cm-1)"]
