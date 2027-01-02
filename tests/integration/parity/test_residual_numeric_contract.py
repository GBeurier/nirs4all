"""Numeric and archive contracts for native residual calibration and fusion."""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data import DatasetConfigs
from nirs4all.operators.models.residual import ResidualModel
from tests._core_reads import lines

from ._datasets import dataset_path
from .test_ported_a_residual_oof_oracle import _Residual


def _by_hand(dataset, operator, weight):
    """The test predictions of `base + weight * learner`, fitted by scikit-learn. The weight is `lam` times the gate."""
    x, x_test = (np.asarray(dataset.x({"partition": part}, layout="2d")) for part in ("train", "test"))
    y = np.ravel(dataset.y({"partition": "train"}))
    return _Residual(x, y, lambda: clone(operator.base), lambda: clone(operator.learner), weight).predict(np.arange(len(y)), x_test)


def _assert_residual_folds(native, name):
    rows = lines(native, name=name, partition="cv")
    fold_rows = [row for row in rows if str(row["fold"]).removeprefix("fold").isdigit()]
    assert len(fold_rows) == 2
    assert {str(row["fold"]).removeprefix("fold") for row in fold_rows} == {"0", "1"}
    for row in fold_rows:
        points = np.asarray(row["predicted"])
        assert points.size and points.shape == np.asarray(row["measured"]).shape
        assert np.isfinite(points).all()
        assert np.isfinite(row["score"])


@pytest.mark.parity
@pytest.mark.parametrize("gate,threshold", [(0.35, 0.0), ("auto", 1.0), (True, 1.0), (None, 1.0)])
def test_residual_lambda_and_rli_threshold_match_refit_and_replay(tmp_path, gate, threshold: float) -> None:
    """The final model uses `lam` times the gate."""
    source = dataset_path("regression")
    operator = ResidualModel(
        base=PLSRegression(n_components=2), learner=Ridge(alpha=1.0),
        lam=0.6, gate=gate, rli_threshold=threshold,
    )
    pipeline = [KFold(2, shuffle=True, random_state=1), {"model": operator}]
    native = nirs4all.run(
        pipeline, source, refit=True,
        workspace_path=tmp_path / "native", save_artifacts=False, save_charts=False, verbose=0,
    )
    assert np.isfinite(native.best.score())
    dataset = DatasetConfigs(source).get_dataset_at(0)
    features = dataset.x({"partition": "test"}, layout="2d")
    archive = native.export(tmp_path / "residual_numeric.n4a")
    # The learner explains less than the threshold, so the gate closes. A number is a gate of the user.
    expected = _by_hand(dataset, operator, 0.6 * gate if gate == 0.35 else 0.0)
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, features).predicted), expected, rtol=1e-8)
    native.close()


@pytest.mark.parity
@pytest.mark.parametrize("lam", [0.0, -0.5])
def test_residual_zero_and_negative_lambda_replay(tmp_path, lam: float) -> None:
    """The public residual operator preserves a signed scalar through refit and replay."""

    source = dataset_path("regression")
    operator = ResidualModel(base=PLSRegression(n_components=2), learner=Ridge(alpha=1), lam=lam, gate=False)
    pipeline = [
        KFold(2, shuffle=True, random_state=1),
        {"model": operator},
    ]
    native = nirs4all.run(
        pipeline, source, refit=True,
        workspace_path=tmp_path / "native", save_artifacts=False, save_charts=False, verbose=0,
    )
    assert np.isfinite(native.best.score())
    _assert_residual_folds(native, "Residual_PLSRegression+Ridge")
    dataset = DatasetConfigs(source).get_dataset_at(0)
    features = dataset.x({"partition": "test"}, layout="2d")
    archive = native.export(tmp_path / "residual_signed_lambda.n4a")
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, features).predicted), _by_hand(dataset, operator, lam), rtol=1e-8)
    native.close()


@pytest.mark.parity
def test_residual_nonlinear_base_and_custom_name_replay(tmp_path) -> None:
    """A named residual model can use a nonlinear base and retain its fusion in archives."""

    source = dataset_path("regression")
    operator = ResidualModel(
        base=RandomForestRegressor(n_estimators=8, max_depth=3, random_state=3),
        learner=Ridge(alpha=1), lam=0.5, gate=False, name="named_residual_rf",
    )
    assert operator.name == "named_residual_rf"
    pipeline = [KFold(2, shuffle=True, random_state=1), {"model": operator}]
    native = nirs4all.run(
        pipeline, source, refit=True,
        workspace_path=tmp_path / "native", save_artifacts=False, save_charts=False, verbose=0,
    )
    assert np.isfinite(native.best.score())
    _assert_residual_folds(native, "named_residual_rf")
    assert native.best.name == "named_residual_rf"
    dataset = DatasetConfigs(source).get_dataset_at(0)
    features = dataset.x({"partition": "test"}, layout="2d")
    replay = nirs4all.predict(native.export(tmp_path / "named_residual_rf.n4a"), features)
    np.testing.assert_allclose(np.ravel(replay.predicted), _by_hand(dataset, operator, 0.5), rtol=1e-8)
    native.close()


@pytest.mark.parity
def test_residual_nonlinear_learner_signed_gate_replays(tmp_path) -> None:
    """The residual learner may itself be a nonlinear host estimator."""

    source = dataset_path("regression")
    operator = ResidualModel(
        base=PLSRegression(n_components=2),
        learner=RandomForestRegressor(n_estimators=8, max_depth=3, random_state=2),
        lam=-0.5, gate=0.4, name="named_rf_learner",
    )
    pipeline = [KFold(2, shuffle=True, random_state=11), {"model": operator}]
    with nirs4all.run(pipeline, source, refit=True,
                      workspace_path=tmp_path / "native", save_artifacts=False, save_charts=False, verbose=0) as native:
        _assert_residual_folds(native, "named_rf_learner")
        assert np.isfinite(native.best.score())
        dataset = DatasetConfigs(source).get_dataset_at(0)
        features = dataset.x({"partition": "test"}, layout="2d")
        replay = nirs4all.predict(native.export(tmp_path / "named_rf_learner.n4a"), features)
        np.testing.assert_allclose(np.ravel(replay.predicted), _by_hand(dataset, operator, -0.2), rtol=1e-8)
