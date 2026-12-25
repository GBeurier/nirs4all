"""Public operators of the documentation that no other test runs."""

from __future__ import annotations

import json

import numpy as np
from n4m import roles
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data import SpectroDataset
from nirs4all.operators.filters import FilteringReportGenerator
from nirs4all.operators.filters.native import NativeRoleFilter
from nirs4all.operators.transforms import FlattenPreprocessing


def _spectra() -> tuple[np.ndarray, np.ndarray]:
    X = np.random.default_rng(0).normal(size=(40, 20)).cumsum(axis=1)
    return X, 2 * X[:, 3] + X[:, 10]


def test_flatten_preprocessing_joins_the_views_of_each_sample():
    views = np.arange(24.0).reshape(2, 3, 4)
    flat = FlattenPreprocessing().fit_transform(views)
    np.testing.assert_array_equal(flat, [np.arange(12.0), np.arange(12.0, 24.0)])
    np.testing.assert_array_equal(FlattenPreprocessing().fit_transform(flat), flat)


def test_flatten_preprocessing_in_a_run_keeps_the_model():
    X, y = _spectra()
    scores = []
    for flatten in ([], [FlattenPreprocessing()]):
        steps = [KFold(3), {"feature_augmentation": [roles.SNV(), roles.StandardScale()]}, *flatten, {"model": Ridge()}]
        scores.append(nirs4all.run(steps, (X, y), verbose=0, save_charts=False, plots_visible=False).cv_best_score)
    assert np.isfinite(scores[0])
    assert scores[0] == scores[1]


def test_filtering_report_names_the_excluded_samples():
    X, y = _spectra()
    y[3], y[22] = 1000.0, -1000.0
    dataset = SpectroDataset("report")
    dataset.add_samples(X, {"partition": "train"})
    dataset.add_targets(y)
    report = FilteringReportGenerator(dataset).create_report(
        filters=[NativeRoleFilter(roles.YOutlierFilter(method="iqr"))],
        X=X, y=y, sample_indices=np.arange(100, 140), mode="any", partition="train", dry_run=True,
    )
    saved = json.loads(report.to_json())
    assert (saved["n_total_samples"], saved["n_final_excluded"], saved["n_final_kept"]) == (40, 2, 38)
    # The caller's own sample indices, not the row positions.
    assert saved["filter_results"][0]["excluded_indices"] == [103, 122]
