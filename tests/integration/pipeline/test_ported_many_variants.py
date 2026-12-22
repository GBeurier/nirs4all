"""Large sets of variants and branches: every model is fitted, on its own preprocessing.

Replaces 1.10.0 stress tests which only checked that some prediction existed.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all

pytestmark = pytest.mark.sklearn

SCALERS = (StandardScaler, MinMaxScaler)


@pytest.mark.parametrize("form, components", [("generator", (1, 3, 5, 7, 9, 11)), ("branch", (3, 5, 8))], ids=["generator", "branch"])
def test_every_variant_has_its_own_out_of_fold_score(form: str, components: tuple[int, ...], tmp_path: Any) -> None:
    rng = np.random.default_rng(11)
    x = rng.normal(size=(60, 14)) * np.linspace(1, 6, 14)
    y = x[:, 0] - x[:, 3] + 0.2 * x[:, 9] ** 2
    splitter = KFold(3)
    if form == "generator":
        steps = [{"_or_": list(SCALERS)}, splitter, {"model": PLSRegression(), "_range_": [1, 11, 2], "param": "n_components"}]
    else:
        steps = [splitter, {"branch": [[scaler(), {"model": PLSRegression(count)}] for count in components for scaler in SCALERS]}]
    expected = []
    for scaler in SCALERS:
        for count in components:
            for fold, (fit, validation) in enumerate(splitter.split(x)):
                model = make_pipeline(scaler(), PLSRegression(count)).fit(x[fit], y[fit])
                expected.append((str(fold), np.sqrt(np.mean((y[validation] - np.ravel(model.predict(x[validation]))) ** 2))))
    with nirs4all.run(steps, (x, y), engine="dag-ml", workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        rows = result.predictions.filter_predictions(partition="val", load_arrays=False)
    observed = [(str(row["fold_id"]), row["val_score"]) for row in rows if str(row["fold_id"]).isdigit()]
    assert len({row["chain_id"] for row in rows}) == len(SCALERS) * len(components)
    assert [fold for fold, _ in sorted(observed)] == [fold for fold, _ in sorted(expected)]
    np.testing.assert_allclose([score for _, score in sorted(observed)], [score for _, score in sorted(expected)], rtol=1e-4)
