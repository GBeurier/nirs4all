"""Displayed native scores must describe the estimator and samples in their row."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from tests._core_reads import lines


def test_default_splitter_keeps_actual_refit_measurements(tmp_path):
    """A default-parameter splitter must not reproduce legacy's skipped-refit bug."""
    import nirs4all

    X = np.random.default_rng(11).normal(size=(40, 6))
    y = X[:, 0] + 0.4 * X[:, 1]
    oracle = Ridge().fit(X[:32], y[:32])
    with nirs4all.run([KFold(), Ridge()], (X, y, {"train": 32}),
                      workspace_path=tmp_path, verbose=0) as result:
        final = lines(result, fold="refit")
        assert {row["partition"] for row in final} == {"train", "test"}
        test = next(row for row in final if row["partition"] == "test")
        np.testing.assert_allclose(test["predicted"].ravel(), oracle.predict(X[32:]), atol=1e-5)
        expected_rmse = np.sqrt(np.mean((y[32:] - oracle.predict(X[32:])) ** 2))
        assert result.best.score("test.rmse") == pytest.approx(expected_rmse, abs=1e-5)
        assert result.best.refitted
