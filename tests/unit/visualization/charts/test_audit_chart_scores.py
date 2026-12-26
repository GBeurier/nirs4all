"""Regression evidence for VIZ-01, VIZ-02 and VIZ-03 chart data contracts."""

import numpy as np
import pytest
from matplotlib import pyplot as plt

from nirs4all.data.predictions import Predictions
from nirs4all.visualization.charts.candlestick import CandlestickChart


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


def _add(predictions, dataset, model, *, error=0.2, secondary=None, classification=False, test_score=None, fold_id=0, branch_name=None):
    targets = np.array([0., 0., 1., 1.])
    metric = 'accuracy' if classification else 'rmse'
    scores = {'val': {metric: 1 - error if classification else error}, 'test': {metric: error}}
    if test_score is not None:
        scores['test'][metric] = test_score
    if secondary:
        scores['test'].update(secondary)
    for partition in ('val', 'test'):
        predictions.add_prediction(
            dataset_name=dataset, model_name=model, model_classname=model,
            config_name=model, fold_id=fold_id, partition=partition, metric=metric, branch_name=branch_name,
            val_score=scores['val'][metric], test_score=scores['test'][metric], scores=scores,
            task_type='binary_classification' if classification else 'regression',
            y_true=targets, y_pred=targets if classification else targets + error,
            sample_indices=np.arange(4),
        )


@pytest.mark.parametrize('metric,values', [('r2', [-0.2, -3.5]), ('mse', [1.5e-6, 3e3])])
def test_secondary_json_metrics_keep_negative_and_exponent_values(metric, values):
    predictions = Predictions()
    for index, value in enumerate(values):
        _add(predictions, 'data', f'model{index}', secondary={metric: value, 'undefined': float('nan'), 'infinite': float('inf')})
    fig = CandlestickChart(predictions).render(variable='model_name', display_metric=metric, clip_outliers=False, score_scope='cv')
    np.testing.assert_allclose(sorted(line.get_ydata()[0] for line in fig.axes[0].lines[::3]), sorted(values))
