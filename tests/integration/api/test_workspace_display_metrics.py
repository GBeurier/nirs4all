"""Ranking and display stay tied to measured scopes in live and reopened results."""
from collections import Counter

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.preprocessing import MinMaxScaler

import nirs4all
from nirs4all.data import DatasetConfigs
from nirs4all.data.predictions import Predictions
from tests.fixtures.data_generators import TestDataManager as DataManager


def _rmse(row):
    truth = np.asarray(row["y_true"], dtype=np.float64).ravel()
    points = np.asarray(row["y_pred"], dtype=np.float64).ravel()
    return float(np.sqrt(np.mean(np.square(points - truth))))


def _identity(row):
    return row["model_name"], row["step_idx"], row["fold_id"]


def _assert_checkpoint_display(predictions):
    before = predictions.to_dicts(load_arrays=False)
    assert Counter(row["fold_id"] for row in before if row["partition"] == "test") == {"0": 4, "1": 4, "avg": 4, "w_avg": 4, "final": 4}
    held_out = {_identity(row): _rmse(row) for row in predictions.to_dicts() if row["partition"] == "test"}
    numbered = [row for row in predictions.to_dicts() if row["partition"] == "val" and row["fold_id"] in {"0", "1"}]
    assert len(numbered) == 8
    expected = sorted(numbered, key=_rmse)[:3]
    assert len({round(_rmse(row), 8) for row in expected}) == 3

    options = {"n": 3, "rank_metric": "rmse", "rank_partition": "val", "score_scope": "cv", "display_metrics": ["rmse"]}
    displayed_val = predictions.top(**options, display_partition="val")
    displayed_test = predictions.top(**options, display_partition="test")
    assert [_identity(row) for row in displayed_val] == [_identity(row) for row in expected]
    assert [_identity(row) for row in displayed_test] == [_identity(row) for row in expected]
    np.testing.assert_allclose([row["rmse"] for row in displayed_val], [_rmse(row) for row in expected], rtol=0, atol=1e-8)
    np.testing.assert_allclose([row["rank_score"] for row in displayed_test], [_rmse(row) for row in expected], rtol=0, atol=1e-8)
    np.testing.assert_allclose([row["rmse"] for row in displayed_test], [held_out[_identity(row)] for row in expected], rtol=0, atol=1e-8)
    assert predictions.to_dicts(load_arrays=False) == before


def test_checkpoint_top_keep_numbered_validation_and_final_test_separate(tmp_path):
    manager = DataManager()
    try:
        manager.create_regression_dataset("regression")
        dataset = DatasetConfigs(str(manager.get_temp_directory() / "regression"))
        steps = [
            MinMaxScaler(feature_range=(0.1, 0.8)), roles.MSC(),
            ShuffleSplit(n_splits=2, random_state=42), {"y_processing": MinMaxScaler()},
            {"model": PLSRegression(n_components=10)}, {"model": PLSRegression(n_components=15)},
            {"model": RandomForestRegressor(n_estimators=10, random_state=42)},
            {"model": ElasticNet(random_state=42)},
        ]
        project = tmp_path / "checkpoint"
        with nirs4all.run(steps, dataset, engine="dag-ml", verbose=0, save_charts=False,
                          save_artifacts=False, workspace_path=project) as result:
            _assert_checkpoint_display(result.predictions)
        with Predictions.from_workspace(project) as reopened:
            _assert_checkpoint_display(reopened)
    finally:
        manager.cleanup()


@pytest.mark.parametrize("test_shift", [10.0, -6.0])
def test_refit_order_does_not_depend_on_the_display_partition(tmp_path, test_shift):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(24, 3))
    y = x[:, 0] + 0.4 * x[:, 1]
    y[-6:] += test_shift
    data = x, y, {"train": list(range(18)), "test": list(range(18, 24))}
    project = tmp_path / "refit"

    # The current dense SDK estimator receives the float32 feature projection.
    x_model = x.astype(np.float32)
    held_in = x_model[:18]
    oof = np.empty(18)
    for training, validation in KFold(3).split(held_in):
        oof[validation] = Ridge().fit(held_in[training], y[training]).predict(held_in[validation])
    selection = float(np.sqrt(np.mean(np.square(oof - y[:18]))))
    model = Ridge().fit(held_in, y[:18])
    expected_display = {
        "train": float(np.sqrt(np.mean(np.square(model.predict(held_in) - y[:18])))),
        "test": float(np.sqrt(np.mean(np.square(model.predict(x_model[18:]) - y[18:])))),
    }

    def check(predictions):
        before = predictions.to_dicts(load_arrays=False)
        ordering = {}
        for part in ("test", "train"):
            rows = predictions.top(100, rank_metric="rmse", rank_partition="val", display_partition=part, display_metrics=["rmse"])
            final, = [row for row in rows if row["fold_id"] == "final"]
            assert final["partition"] == part
            assert final["rmse"] == pytest.approx(expected_display[part], abs=1e-6)
            assert final["scores"][part]["rmse"] == pytest.approx(expected_display[part], abs=1e-6)
            assert final["val_score"] == pytest.approx(selection, abs=1e-6)
            assert final["rank_score"] == pytest.approx(selection, abs=1e-6)
            ordering[part] = [_identity(row) for row in rows]
        assert ordering["test"] == ordering["train"]
        for rank, display in (("train", "test"), ("test", "train")):
            diagnostics = predictions.top(100, rank_metric="rmse", rank_partition=rank, display_partition=display, display_metrics=["rmse"])
            final, = [row for row in diagnostics if row["fold_id"] == "final"]
            assert final["rank_score"] == pytest.approx(expected_display[rank], abs=1e-6)
            assert final["rmse"] == pytest.approx(expected_display[display], abs=1e-6)
        first_train, first_val = next(KFold(3).split(held_in))
        fold_model = Ridge().fit(held_in[first_train], y[first_train])
        val_mae = np.mean(np.abs(fold_model.predict(held_in[first_val]) - y[first_val]))
        test_rmse = np.sqrt(np.mean(np.square(fold_model.predict(x_model[18:]) - y[18:])))
        fold, = predictions.top(1, rank_metric="mae", rank_partition="val", score_scope="cv",
                                fold_id="0", display_metrics=["rmse"])
        assert fold["rank_score"] == pytest.approx(val_mae, abs=1e-6)
        assert fold["rmse"] == pytest.approx(test_rmse, abs=1e-6)
        assert predictions.to_dicts(load_arrays=False) == before

    with nirs4all.run([KFold(3), Ridge()], data, engine="dag-ml", verbose=0, save_charts=False,
                      save_artifacts=False, workspace_path=project) as result:
        check(result.predictions)
    with Predictions.from_workspace(project) as reopened:
        check(reopened)
