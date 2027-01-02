"""``retrain`` and ``predict`` from a row of an open result.

The fixed numbers come from the published SDK 1.10.0. Each one is computed again here with scikit-learn.
"""

from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor

import nirs4all
from tests._core_reads import lines

pytestmark = pytest.mark.sklearn

RNG = np.random.default_rng(8)
X = RNG.normal(size=(80, 8)).astype("f4")
Y = X[:, 0] * 2 - X[:, 3] + RNG.normal(size=80) * 0.4
OLD, NEW = slice(0, 60), slice(60, 80)


def _retrained_rmse(path: Path, source, mode: str = "full", **options) -> float:
    with nirs4all.retrain(source, (X[NEW], Y[NEW]), mode=mode, save_charts=False, verbose=0, **options) as retrained:
        archive = retrained.export(path / "retrained.n4a")
    return _rmse(nirs4all.predict(archive, X[OLD]).predicted)


def _rmse(predicted) -> float:
    return float(np.sqrt(np.mean((np.ravel(predicted) - Y[OLD]) ** 2)))


def _run(path: Path, pipeline):
    return nirs4all.run(pipeline, (X[OLD], Y[OLD]), workspace_path=path / "workspace", save_charts=False, verbose=0)


@pytest.mark.parametrize(("mode", "model", "published"), [("full", Ridge(alpha=2.0), 0.622412), ("transfer", KNeighborsRegressor(3), 1.80594)], ids=["full", "transfer"])
def test_best_retrains_without_an_option(tmp_path: Path, mode, model, published) -> None:
    assert _rmse(model.fit(X[NEW], Y[NEW]).predict(X[OLD])) == pytest.approx(published, abs=1e-5)
    options = {"new_model": KNeighborsRegressor(3)} if mode == "transfer" else {}
    with _run(tmp_path, [KFold(4), Ridge(alpha=2.0)]) as result:
        before = np.ravel(nirs4all.predict(result.best, X[NEW]).predicted)
        with nirs4all.retrain(result.best, (X[NEW], Y[NEW]), mode=mode, save_charts=False, verbose=0, **options) as retrained:
            again = np.ravel(nirs4all.predict(retrained, X[NEW]).predicted)
        np.testing.assert_allclose(again, model.predict(X[NEW]), atol=1e-5)
        np.testing.assert_array_equal(np.ravel(nirs4all.predict(result.best, X[NEW]).predicted), before)


def test_every_row_of_the_winner_names_its_recipe(tmp_path: Path) -> None:
    expected = _rmse(Ridge(alpha=1.0).fit(X[NEW], Y[NEW]).predict(X[OLD]))
    with _run(tmp_path, [KFold(3), {"model": Ridge(), "_grid_": {"alpha": [1.0, 50.0]}}]) as result:
        winner, loser = sorted(lines(result, partition="cv", fold="folds"), key=lambda row: row["score"])
        for model in (winner["model"], result.best, result.models.top(1)[0]):
            assert _retrained_rmse(tmp_path, model) == pytest.approx(expected, abs=1e-5)
        with pytest.raises(ValueError, match="has no refit"):
            _retrained_rmse(tmp_path, loser["model"])
        # Fold models are not stored: the final model of the configuration answers.
        final = Ridge(alpha=1.0).fit(X[OLD], Y[OLD]).predict(X[NEW])
        np.testing.assert_allclose(np.ravel(nirs4all.predict(winner["model"], X[NEW]).predicted), final, atol=1e-5)
        with pytest.raises(ValueError, match="has no refit"):
            nirs4all.predict(loser["model"], X[NEW])


def test_the_best_row_of_an_unnamed_result_is_enough(tmp_path: Path) -> None:
    """The first call keeps no result: only its best row reaches ``retrain``."""
    pipeline = [KFold(4), Ridge(alpha=2.0)]
    assert _retrained_rmse(tmp_path, _run(tmp_path / "chained", pipeline).best) == pytest.approx(0.622412, abs=1e-5)
