"""Regression coverage for CV-selected refit accessors and export (API-01)."""

from unittest.mock import patch

import numpy as np
import pytest
from nirs4all_core import native_workspace
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.api.result import RunResult
from nirs4all.data.predictions import Predictions


@pytest.mark.parametrize("per_dataset", [True, False])
def test_refit_accessors_and_export_share_cv_selected_model(tmp_path, per_dataset):
    """The first model wins on held-out labels but loses on validation."""
    x = np.random.default_rng(37).normal(size=(48, 5)).astype(np.float32)
    train = (4 * x[:36, 0] + 2 * x[:36, 1]).astype(np.float32)
    test = np.full(12, train.mean(), dtype=np.float32)
    pipeline = [KFold(3), {"branch": {"first": [DummyRegressor()], "selected": [Ridge(alpha=0.01)]}}]
    scores = {}
    points = {}
    for model in (DummyRegressor(), Ridge(alpha=0.01)):
        name = type(model).__name__
        oof = cross_val_predict(model, x[:36], train, cv=KFold(3))
        scores[name] = float(np.sqrt(np.mean((oof.astype(float) - train) ** 2)))
        points[name] = model.fit(x[:36], train).predict(x[36:])
    assert scores["DummyRegressor"] - scores["Ridge"] > 1
    assert np.max(np.abs(points["DummyRegressor"] - test)) < 1e-6
    expected_test = float(np.sqrt(np.mean((points["Ridge"].astype(float) - test) ** 2)))
    assert expected_test > 1
    project = tmp_path / "workspace"
    native_workspace(project, "create", project_id="cv-selected-refit")
    with nirs4all.run(
        pipeline, (x, np.concatenate([train, test]), {"train": 36}), engine="dag-ml",
        workspace_path=project, save_artifacts=True, save_charts=False, verbose=0,
    ) as result:
        original_rows = result.predictions.to_dicts()
        if per_dataset:
            # Exercise the supported per-dataset accessor with the exact native
            # published rows and IDs, leaving only CV rows in the aggregate.
            cv, finals = Predictions(), Predictions()
            cv.extend_from_list([row for row in original_rows if str(row["fold_id"]) != "final"])
            finals.extend_from_list([row for row in original_rows if str(row["fold_id"]) == "final"])
            assert set(finals.get_models()) == {"DummyRegressor", "Ridge"}
            (dataset,) = result.per_dataset.values()
            dataset["run_predictions"] = finals
            result.predictions = cv
        else:
            assert any(str(row["fold_id"]) == "final" for row in original_rows)
            result.per_dataset = {}
        assert result.best["model_name"] == result.final["model_name"] == "Ridge"
        assert result.final_score == result.best_score == pytest.approx(expected_test, abs=1e-6)
        models = result.models
        assert set(models) == {"DummyRegressor", "Ridge"}
        for name, model in models.items():
            assert model.final_entry["model_name"] == model.cv_entry["model_name"] == name
            assert model.cv_score == pytest.approx(scores[name], abs=1e-6)
            np.testing.assert_allclose(model.final_entry["y_pred"], points[name], rtol=0, atol=1e-6)
        selected_chain = result.final["chain_id"]
        # The workspace exporter checks the complete result's locator table.
        output = tmp_path / "model.n4a"
        complete = Predictions()
        complete.extend_from_list(original_rows)
        result.predictions = complete
        assert result.final["chain_id"] == selected_chain
        with patch("joblib.load", side_effect=AssertionError("copy hydrated fitted state")):
            assert result.export(output) == output
    with patch.object(Ridge, "fit", side_effect=AssertionError("replay refitted Ridge")):
        replay = nirs4all.predict(output, x[36:], verbose=0)
    np.testing.assert_allclose(replay.y_pred, points["Ridge"], rtol=0, atol=1e-6)


def test_per_dataset_and_global_final_candidates_are_ranked_together():
    global_predictions = Predictions()
    local_predictions = Predictions()
    global_predictions.add_prediction(dataset_name="A", model_name="Ridge", fold_id="final", partition="test", metric="rmse", val_score=0.5)
    local_predictions.add_prediction(dataset_name="B", model_name="Ridge", fold_id="final", partition="test", metric="rmse", val_score=0.1)
    result = RunResult(global_predictions, {"B": {"run_predictions": local_predictions}})
    assert result.final["dataset_name"] == "B"


def test_legacy_multimodel_export_replays_selected_refit(tmp_path):
    """Preserve the historical data and compare the selected REFIT independently."""
    rng = np.random.default_rng(37)
    x = rng.normal(size=(48, 5))
    y = x[:, 0] * 4 + x[:, 1] * 2
    x_fit, y_fit = x.astype(np.float32), y.astype(np.float32)
    reference = make_pipeline(StandardScaler(), Ridge(alpha=0.01)).fit(x_fit[:36], y_fit[:36])
    expected = reference.predict(x_fit[36:])
    with nirs4all.run(
        [StandardScaler(), KFold(3), {"branch": {"constant": [DummyRegressor()], "ridge": [Ridge(alpha=0.01)]}}],
        {"train_x": x[:36], "train_y": y[:36], "test_x": x[36:], "test_y": y[36:]},
        engine="dag-ml", workspace_path=tmp_path / "workspace",
        save_artifacts=True, save_charts=False, verbose=0,
    ) as result:
        selected = result.final
        assert selected["model_name"] == result.best["model_name"]
        assert "Ridge" in selected["model_name"]
        assert set(result.predictions.get_models()) == {"DummyRegressor", "Ridge"}
        assert set(result.models) == {"DummyRegressor", "Ridge"}
        for name, model in result.models.items():
            assert model.cv_entry["model_name"] == name
        bundle = result.export(tmp_path / "selected.n4a")
    replay = nirs4all.predict(bundle, x_fit[36:], verbose=0)
    np.testing.assert_allclose(replay.y_pred.ravel(), selected["y_pred"].ravel(), atol=1e-8)
    np.testing.assert_allclose(replay.y_pred.ravel(), expected, rtol=0, atol=1e-6)
    assert np.std(replay.y_pred) > 1.0


def test_models_pairs_refit_with_its_selected_cv_configuration():
    """The same model name can identify multiple hyperparameter variants."""
    cv = Predictions()
    for config, score in [("selected_config", 0.4), ("other_config", 0.1)]:
        cv.add_prediction(dataset_name="data", config_name=config, model_name="Ridge", fold_id="avg", partition="val", metric="rmse", val_score=score)
    finals = Predictions()
    finals.add_prediction(dataset_name="data", config_name="selected_config_refit", model_name="Ridge", fold_id="final", partition="test", metric="rmse", val_score=0.4, test_score=0.3)
    result = RunResult(cv, {"data": {"run_predictions": finals}})
    model = result.models["Ridge"]
    assert model.cv_entry["config_name"] == "selected_config"
    assert model.cv_score == 0.4
