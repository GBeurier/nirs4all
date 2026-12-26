"""Population and aggregation of the candlesticks and the box plot of branches."""

import polars as pl
import pytest
from matplotlib import pyplot as plt
from matplotlib.axes import Axes

from nirs4all.data.predictions import Predictions
from nirs4all.visualization.charts.candlestick import CandlestickChart
from nirs4all.visualization.predictions import PredictionAnalyzer
from tests.unit.visualization.charts.test_audit_chart_scores import _add


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


@pytest.mark.parametrize('scope,expected', [('refit', 10.), ('final', 10.), ('cv', 1.), ('folds', 1.), ('all', 14 / 5)])
def test_candlestick_respects_the_requested_fold_population(monkeypatch, scope, expected):
    predictions = Predictions()
    for fold in (0, 1, 'avg', 'w_avg', 'final', 'final_agg'):
        _add(predictions, 'data', 'Ridge', fold_id=fold)
    original = predictions.to_dataframe
    # Scores identify the scope population through the plotted mean.
    monkeypatch.setattr(predictions, 'to_dataframe', lambda: original().with_columns(
        pl.when(pl.col('fold_id') == 'final').then(10.).otherwise(1.).alias('test_score')
    ))
    fig = CandlestickChart(predictions).render(variable='model_name', display_metric='rmse', score_scope=scope, clip_outliers=False)
    assert fig.axes[0].lines[1].get_ydata()[0] == pytest.approx(expected)


def test_candlestick_without_rows_gives_a_message():
    fig = CandlestickChart(Predictions()).render('model_name', display_metric='rmse')
    assert any('No predictions found' in text.get_text() for text in fig.axes[0].texts)


def test_boxplot_uses_matplotlib_37_compatible_signature(monkeypatch):
    predictions = Predictions()
    for name in ('A', 'B'):
        _add(predictions, 'data', 'Ridge' + name, branch_name=name)
    original = Axes.boxplot
    calls = []

    def compatible_boxplot(ax, data, **kwargs):
        assert 'tick_labels' not in kwargs
        calls.append(kwargs)
        return original(ax, data, **kwargs)

    monkeypatch.setattr(Axes, 'boxplot', compatible_boxplot)
    fig = PredictionAnalyzer(predictions).plot_branch_boxplot(rank_metric='rmse', score_scope='cv')
    assert calls
    assert {tick.get_text() for tick in fig.axes[0].get_xticklabels()} == {'A', 'B'}
