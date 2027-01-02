"""Spectra and targets stay in float64 from the data to the model, in the run and in its file."""

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from tests._core_reads import lines


@pytest.mark.parametrize("kind", [np.float64, np.float32])
def test_a_run_equals_scikit_learn_on_the_float64_data(tmp_path, kind):
    rng = np.random.default_rng(0)
    x = (1.3 + rng.normal(size=(50, 3)) @ rng.normal(size=(3, 20)) + 0.01 * rng.normal(size=(50, 20))).astype(kind)
    y = (x[:, 0] - 2 * x[:, 7] + 0.01 * rng.normal(size=50)).astype(kind)
    x64, y64 = x.astype(np.float64), y.astype(np.float64)
    folds = KFold(3, shuffle=True, random_state=1)

    def fitted(rows):
        return make_pipeline(StandardScaler(), PLSRegression(4)).fit(x64[rows], y64[rows])

    result = nirs4all.run([StandardScaler(), folds, PLSRegression(4)], (x, y), workspace_path=tmp_path / "w", verbose=0, save_charts=False)

    rows = {row["fold"]: row for row in lines(result, partition="cv")}
    for fold, (train, _) in enumerate(folds.split(x)):
        row = rows[f"fold{fold}"]
        order = np.asarray(row["positions"])
        np.testing.assert_array_equal(np.ravel(row["measured"]), y64[order])
        np.testing.assert_allclose(np.ravel(row["predicted"]), fitted(train).predict(x64[order]).ravel(), rtol=0, atol=1e-12)
    predicted = nirs4all.predict(result.export(tmp_path / "model.n4a"), x)
    np.testing.assert_allclose(np.ravel(predicted.predicted), fitted(np.arange(50)).predict(x64).ravel(), rtol=0, atol=1e-12)
