"""``retrain`` and ``predict`` from a row of a result of this session, open or closed, as in SDK 1.10.0.

The fixed numbers come from the published SDK 1.10.0. Each one is computed again here with scikit-learn.
"""

import gc
import pickle
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data.predictions import Predictions

pytestmark = pytest.mark.sklearn

RNG = np.random.default_rng(8)
X = RNG.normal(size=(80, 8)).astype("f4")
Y = X[:, 0] * 2 - X[:, 3] + RNG.normal(size=80) * 0.4
OLD, NEW = slice(0, 60), slice(60, 80)


def _retrained_rmse(path: Path, source, mode: str = "full", **options) -> float:
    with nirs4all.retrain(source, (X[NEW], Y[NEW]), mode=mode, save_charts=False, verbose=0, **options) as retrained:
        archive = retrained.export(path / "retrained.n4a")
    return _rmse(nirs4all.predict(archive, X[OLD]).y_pred)


def _rmse(predicted) -> float:
    return float(np.sqrt(np.mean((np.ravel(predicted) - Y[OLD]) ** 2)))


def _run(path: Path, pipeline):
    return nirs4all.run(pipeline, (X[OLD], Y[OLD]), workspace_path=path / "workspace", save_charts=False, verbose=0)


@pytest.mark.parametrize(("mode", "model", "published"), [("full", Ridge(alpha=2.0), 0.622412), ("transfer", KNeighborsRegressor(3), 1.80594)], ids=["full", "transfer"])
def test_best_retrains_without_an_option(tmp_path: Path, mode, model, published) -> None:
    assert _rmse(model.fit(X[NEW], Y[NEW]).predict(X[OLD])) == pytest.approx(published, abs=1e-5)
    options = {"new_model": KNeighborsRegressor(3)} if mode == "transfer" else {}
    with _run(tmp_path, [KFold(4), Ridge(alpha=2.0)]) as result, patch("joblib.load", side_effect=AssertionError("read a stored model")):
        before = np.ravel(nirs4all.predict(result.best, X[NEW]).y_pred)
        with nirs4all.retrain(result.best, (X[NEW], Y[NEW]), mode=mode, save_charts=False, verbose=0, **options) as retrained:
            row = retrained.predictions.filter_predictions(partition="train", fold_id="final", load_arrays=True)[0]
        np.testing.assert_allclose(np.ravel(row["y_pred"]), model.predict(X[NEW]), atol=1e-5)
        np.testing.assert_array_equal(np.ravel(nirs4all.predict(result.best, X[NEW]).y_pred), before)


def test_every_row_of_the_winner_names_its_recipe(tmp_path: Path) -> None:
    expected = _rmse(Ridge(alpha=1.0).fit(X[NEW], Y[NEW]).predict(X[OLD]))
    with _run(tmp_path, [KFold(3), {"model": Ridge(), "_grid_": {"alpha": [1.0, 50.0]}}]) as result:
        winner, loser = sorted(result.predictions.filter_predictions(partition="val", fold_id="avg"), key=lambda row: row["val_score"])
        for row in (winner, result.cv_best, result.best, result.top(1)[0]):
            assert _retrained_rmse(tmp_path, row) == pytest.approx(expected, abs=1e-5)
        with pytest.raises(ValueError, match="no retained workspace REFIT"):
            _retrained_rmse(tmp_path, loser)
        # Fold models are not stored: the final model of the configuration answers.
        final = Ridge(alpha=1.0).fit(X[OLD], Y[OLD]).predict(X[NEW])
        with pytest.warns(UserWarning, match="comes from cross-validation"):
            np.testing.assert_allclose(np.ravel(nirs4all.predict(winner, X[NEW]).y_pred), final, atol=1e-5)
        with pytest.raises(ValueError, match="no retained workspace REFIT"):
            nirs4all.predict(loser, X[NEW])


def test_a_result_that_is_gone_still_gives_its_model(tmp_path: Path) -> None:
    """The first call keeps no result: only its best row reaches ``retrain``."""
    pipeline = [KFold(4), Ridge(alpha=2.0)]
    assert _retrained_rmse(tmp_path, _run(tmp_path / "chained", pipeline).best) == pytest.approx(0.622412, abs=1e-5)
    with _run(tmp_path, pipeline) as result:
        best = result.best
    del result
    gc.collect()
    expected = Ridge(alpha=2.0).fit(X[OLD], Y[OLD]).predict(X[NEW])
    np.testing.assert_allclose(np.ravel(nirs4all.predict(best, X[NEW]).y_pred), expected, atol=1e-5)
    explained = nirs4all.explain(best, X[NEW], verbose=0, plots_visible=False, visualizations=[])
    np.testing.assert_allclose(explained.values.sum(axis=1) + explained.base_value, expected, atol=1e-4)


def test_only_the_rows_of_this_session_carry_the_trust(tmp_path: Path) -> None:
    with _run(tmp_path, [KFold(4), Ridge(alpha=2.0)]) as result:
        best = result.best
    located = {"chain_id": best["chain_id"], "workspace_path": tmp_path / "workspace"}
    with patch("joblib.load", side_effect=AssertionError("read a stored model")):
        for source in (located, pickle.loads(pickle.dumps(dict(best)))):
            with pytest.raises(ValueError, match="trust_host_state=True"):
                nirs4all.predict(source, X[NEW])


def test_a_reopened_workspace_needs_the_option(tmp_path: Path) -> None:
    pipeline = [StandardScaler(), KFold(3), Ridge(alpha=2.0)]
    with _run(tmp_path, pipeline):
        pass
    row, = Predictions.from_workspace(tmp_path / "workspace").top(1, score_scope="refit")
    with pytest.raises(ValueError, match="trust_host_state=True"):
        _retrained_rmse(tmp_path, row)
    scale = StandardScaler().fit(X[NEW])
    expected = _rmse(Ridge(alpha=2.0).fit(scale.transform(X[NEW]), Y[NEW]).predict(scale.transform(X[OLD])))
    assert _retrained_rmse(tmp_path, row, trust_host_state=True) == pytest.approx(expected, abs=1e-5)


def test_predict_uses_the_workspace_of_the_session(tmp_path: Path) -> None:
    """SDK 1.10.0 took the workspace of the argument, then of the session, then of the row."""
    expected = Ridge(alpha=2.0).fit(X[OLD], Y[OLD]).predict(X[NEW])
    pipeline = [KFold(4), Ridge(alpha=2.0)]
    with nirs4all.session(workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as session:
        with nirs4all.run(pipeline, (X[OLD], Y[OLD]), session=session) as result:
            best = result.best
            chain = {"chain_id": best["chain_id"]}
            calls = [{"model": best}, chain, {"model": chain}, {"model": {**chain, "workspace_path": str(tmp_path / "workspace")}}]
            for call in calls:
                np.testing.assert_allclose(np.ravel(nirs4all.predict(**call, data=X[NEW], session=session).y_pred), expected, atol=1e-5)
        np.testing.assert_allclose(np.ravel(nirs4all.predict(best, X[NEW], session=session).y_pred), expected, atol=1e-5)
        with pytest.raises(ValueError, match="trust_host_state=True"):
            nirs4all.predict(**chain, data=X[NEW], session=session)
        np.testing.assert_allclose(np.ravel(nirs4all.predict(**chain, data=X[NEW], session=session, trust_host_state=True).y_pred), expected, atol=1e-5)
    with nirs4all.session(workspace_path=tmp_path / "other", verbose=0) as other:
        kept = nirs4all.predict(best, X[NEW], session=other, workspace_path=tmp_path / "workspace")
        np.testing.assert_allclose(np.ravel(kept.y_pred), expected, atol=1e-5)


def test_predict_finds_a_chain_in_the_default_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The first example of ``predict`` gives a chain ID and the data, nothing else."""
    monkeypatch.chdir(tmp_path)
    expected = Ridge(alpha=2.0).fit(X[OLD], Y[OLD]).predict(X[NEW])
    with _run(tmp_path, [KFold(4), Ridge(alpha=2.0)]) as result:
        chain = result.best["chain_id"]
        np.testing.assert_allclose(np.ravel(nirs4all.predict(chain_id=chain, data=X[NEW]).y_pred), expected, atol=1e-5)
    np.testing.assert_allclose(np.ravel(nirs4all.predict(chain_id=chain, data=X[NEW], trust_host_state=True).y_pred), expected, atol=1e-5)


def test_predict_options_of_a_workspace_model(tmp_path: Path) -> None:
    with _run(tmp_path, [KFold(4), Ridge(alpha=2.0)]) as result:
        expected = nirs4all.predict(result.best, X[NEW]).y_pred
        with pytest.warns(UserWarning, match="all_predictions has no effect"):
            np.testing.assert_array_equal(nirs4all.predict(result.best, X[NEW], all_predictions=True).y_pred, expected)
        with pytest.raises(TypeError, match="save_charts"):
            nirs4all.predict(result.best, X[NEW], save_charts=False)
        with pytest.raises(NotImplementedError, match="calibrated"):
            nirs4all.predict(result.best, X[NEW], coverage=0.9)
