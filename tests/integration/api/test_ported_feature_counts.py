"""Prediction rows report how many variables their own model was fitted on."""

from typing import Any

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all

SELECT_3 = SelectKBest(f_regression, k=3)


@pytest.mark.parametrize("splitter", [[], [KFold(3)]], ids=["refit-only", "cross-validated"])
@pytest.mark.parametrize(
    ("steps", "expected"),
    [([Ridge()], {"Ridge": 5}), ([SELECT_3, Ridge()], {"Ridge": 3}), ([Ridge(), PLSRegression(2)], {"Ridge": 5, "PLSRegression": 5})],
    ids=["all", "selected", "two-models"],
)
def test_rows_report_the_width_seen_by_the_model(steps: list[Any], expected: dict[str, int], splitter: list[Any]) -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(48, 5))
    y = x @ np.arange(1.0, 6.0) + rng.normal(scale=0.1, size=48)
    with nirs4all.run([*splitter, *steps], (x, y, {"train": 36}), engine="dag-ml", save_artifacts=False, save_charts=False, verbose=0) as result:
        rows = result.predictions.filter_predictions(load_arrays=False)
    assert {(row["model_name"], row["n_features"]) for row in rows} == set(expected.items())
