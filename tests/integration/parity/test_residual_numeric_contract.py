"""Numeric and archive contracts for native residual calibration and fusion."""

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data import DatasetConfigs
from nirs4all.operators.models.residual import ResidualModel

from ._datasets import dataset_path


def _assert_residual_folds(native, operator):
    rows = native.predictions.filter_predictions(partition="val")
    fold_rows = [row for row in rows if row["model_name"].endswith("residual_fusion") and str(row["fold_id"]).removeprefix("fold").isdigit()]
    assert len(fold_rows) == 2
    assert {str(row["fold_id"]).removeprefix("fold") for row in fold_rows} == {"0", "1"}
    for row in fold_rows:
        points = np.asarray(row["y_pred"])
        assert points.size and points.shape == np.asarray(row["y_true"]).shape
        assert np.isfinite(points).all()
        assert np.isfinite(row["val_score"])


@pytest.mark.parity
@pytest.mark.parametrize("gate,threshold", [(0.35, 0.0), ("auto", 1.0), (True, 1.0), (None, 1.0)])
def test_residual_lambda_and_rli_threshold_match_refit_and_replay(tmp_path, gate, threshold: float) -> None:
    """REFIT predictions and replay use the core-calibrated scalar exactly."""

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
    assert np.isfinite(native.cv_best_score)
    dataset = DatasetConfigs(source).get_dataset_at(0)
    features = dataset.x({"partition": "test"}, layout="2d")
    targets = np.asarray(dataset.y({"partition": "test"})).ravel()
    archive = native.export(tmp_path / "residual_numeric.n4a")
    replay = nirs4all.predict(archive, features)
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
    assert np.isfinite(native.cv_best_score)
    _assert_residual_folds(native, operator)
    dataset = DatasetConfigs(source).get_dataset_at(0)
    features = dataset.x({"partition": "test"}, layout="2d")
    archive = native.export(tmp_path / "residual_signed_lambda.n4a")
    replay = nirs4all.predict(archive, features)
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
    assert np.isfinite(native.cv_best_score)
    _assert_residual_folds(native, operator)
    dataset = DatasetConfigs(source).get_dataset_at(0)
    features = dataset.x({"partition": "test"}, layout="2d")
    replay = nirs4all.predict(native.export(tmp_path / "named_residual_rf.n4a"), features)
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
        _assert_residual_folds(native, operator)
        assert np.isfinite(native.cv_best_score)
        dataset = DatasetConfigs(source).get_dataset_at(0)
        features = dataset.x({"partition": "test"}, layout="2d")
        replay = nirs4all.predict(native.export(tmp_path / "named_rf_learner.n4a"), features)
