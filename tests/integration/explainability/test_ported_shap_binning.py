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
    with nirs4all.run([MinMaxScaler(), roles.SavitzkyGolay(window_length=11, polyorder=3, mode="interp"), PLSRegression(6)], (x, y), workspace_path=folder, save_charts=False, verbose=0) as result:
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
        archive, x, method="linear", plots_visible=False, verbose=0, visualizations=["spectral", "waterfall"],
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
    nirs4all.explain(archive, x, method="linear", plots_visible=False, verbose=0,
                     visualizations=["spectral"], bin_size=size, bin_stride=stride)
    importance = np.abs(attributions).mean(axis=0)
    heights, = bars
    np.testing.assert_allclose(heights, [importance[start:start + size].sum() for start in starts], atol=1e-6)


@pytest.mark.parametrize("options, reason", [
    ({"visualizations": ["waterfall"], "bin_size": {"waterfall": 20}, "bin_stride": {"waterfall": 10}}, "disjoint"),
    ({"visualizations": ["waterfall"], "bin_aggregation": {"waterfall": "mean"}}, "disjoint"),
    ({"visualizations": [], "method": "invalid_explainer_type"}, "permutation"),
], ids=["overlapping-waterfall", "averaged-waterfall", "unknown-explainer"])
def test_wrong_explanation_requests_are_refused(options: dict[str, Any], reason: str, explained: Any) -> None:
    """Overlapping waterfall bins count a column twice. Published 1.10.0 refuses them too; its private test engine drew them."""
    archive, x, _, _ = explained
    with pytest.raises(ValueError, match=reason):
        nirs4all.explain(archive, x, plots_visible=False, verbose=0, **options)


def test_spectral_figure_names_the_axis_of_the_explained_spectra(explained: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import matplotlib.figure

    archive, x, _, _ = explained
    labels: list[str] = []
    save = matplotlib.figure.Figure.savefig
    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", lambda self, *a, **k: (labels.append(self.axes[0].get_xlabel()), save(self, *a, **k))[1])
    nirs4all.explain(archive, x, method="linear", plots_visible=False, verbose=0, visualizations=["spectral"], output_dir=tmp_path)
    assert labels == ["Feature index"]


def test_every_figure_is_written(explained: Any, tmp_path: Path) -> None:
    archive, x, _, _ = explained
    figures = ["spectral", "summary", "beeswarm", "waterfall", "force"]
    result = nirs4all.explain(archive, x, method="linear", plots_visible=False, verbose=0, visualizations=figures, bin_aggregation={"beeswarm": "mean_abs"}, output_dir=tmp_path)
    assert all(Path(result.visualizations[figure]).stat().st_size > 1000 for figure in figures)
    with pytest.raises(ValueError, match="bin_aggregation is 'median'. Use one of sum, mean, sum_abs, mean_abs"):
        nirs4all.explain(archive, x, method="linear", plots_visible=False, verbose=0, visualizations=["beeswarm"], bin_aggregation="median", output_dir=tmp_path)


def test_spectral_bars_use_the_summary_of_core(explained: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import matplotlib.axes

    archive, x, _, _ = explained
    bars = []
    draw = matplotlib.axes.Axes.bar
    monkeypatch.setattr(matplotlib.axes.Axes, "bar", lambda self, x, height, *a, **k: (bars.append(height), draw(self, x, height, *a, **k))[1])
    importance = np.arange(60.)
    monkeypatch.setattr(nirs4all.ExplainResult, "mean_abs_shap", property(lambda self: importance))
    nirs4all.explain(archive, x, method="linear", verbose=0, plots_visible=False, output_dir=tmp_path, visualizations=["spectral"], bin_size=10, bin_stride=10)
    np.testing.assert_array_equal(bars[0], importance.reshape(6, 10).sum(axis=1))
