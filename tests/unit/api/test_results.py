"""What `predict` and `explain` return, and the rows, the scores and the files of a run."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold

import nirs4all
from nirs4all import ExplainResult, PredictResult
from nirs4all.api.results import PredictionInterval

X = np.random.default_rng(5).normal(size=(48, 6))
Y = X[:, 0] - 2 * X[:, 1] + 0.1 * np.random.default_rng(6).normal(size=48)


def test_predictions_have_their_values_their_names_and_their_table():
    result = PredictResult([1.0, 2.0, 3.0], model_name="PLS", sample_ids=["a", "b", "c"])
    assert len(result) == 3 and result.shape == (3,) and not result.is_multioutput
    assert result.values is result.to_numpy() is result.y_pred
    assert result.to_list() == [1.0, 2.0, 3.0]
    assert repr(result) == "PredictResult(shape=(3,), model='PLS')" and result.metadata == {}
    pd.testing.assert_frame_equal(result.to_dataframe(), pd.DataFrame({"sample_id": ["a", "b", "c"], "y_pred": [1.0, 2.0, 3.0]}))


def test_several_targets_have_one_column_each():
    result = PredictResult(np.arange(6.0).reshape(3, 2))
    assert result.is_multioutput
    assert list(result.to_dataframe().columns) == ["y_pred_0", "y_pred_1"]
    np.testing.assert_array_equal(result.flatten(), np.arange(6.0))
    assert result.to_list() == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]


def test_intervals_are_read_by_coverage():
    values = np.array([1.0, 2.0])
    result = PredictResult(values, intervals={c: PredictionInterval(c, values - w, values + w) for c, w in ((0.95, 2.0), (0.8, 1.0))})
    assert result.interval_coverages == (0.8, 0.95)
    np.testing.assert_array_equal(result.interval(0.95).lower, values - 2)
    assert list(result.to_dataframe()) == ["y_pred", "interval_0.8_lower", "interval_0.8_upper", "interval_0.95_lower", "interval_0.95_upper"]
    assert repr(result) == "PredictResult(shape=(2,), model='', coverages=(0.8, 0.95))"
    with pytest.raises(KeyError, match="0.8, 0.95"):
        result.interval(0.5)


@pytest.mark.parametrize("wrong", ["lower", "upper"])
def test_a_limit_that_leaves_a_target_out_is_refused(wrong):
    values = np.arange(4.0).reshape(2, 2)
    limits = {"lower": values - 1, "upper": values + 1, wrong: values[:, :1]}
    with pytest.raises(ValueError, match=rf"interval_0.8_{wrong} has the shape \(2, 1\), and the predictions have the shape \(2, 2\)"):
        PredictResult(values, intervals={0.8: PredictionInterval(0.8, **limits)}).to_dataframe()


@pytest.mark.parametrize(("names", "message"), [(["a"], "1 names for 2 rows"), ("ab", "must be a list"), (["a", " "], "empty name")])
def test_names_that_do_not_fit_the_rows_are_refused(names, message):
    with pytest.raises(ValueError, match=message):
        PredictResult([1.0, 2.0], sample_ids=names)


def test_an_explanation_orders_the_features_by_their_effect():
    result = ExplainResult(np.array([[1.0, -4.0], [1.0, 2.0]]), ["1100", "1200"], 0.5, {"schema": "nirs4all.explanation.v1", "rows": ["a", "b"]}, "linear", "Ridge", 2)
    assert result.top_features == ["1200", "1100"] and result.shape == (2, 2)
    assert result.get_feature_importance(normalize=True) == {"1200": 0.75, "1100": 0.25}
    assert result.get_feature_importance(top_n=1) == {"1200": 3.0}
    assert result.get_sample_explanation(0) == {"1100": 1.0, "1200": -4.0}
    with pytest.raises(IndexError, match="2 samples"):
        result.get_sample_explanation(2)
    assert list(result.to_dataframe().columns) == ["1100", "1200"]
    record = result.to_explanation_v1()
    record["rows"].clear()
    assert result.explanation["rows"] == ["a", "b"]
    assert "Most important features: 1200, 1100" in str(result)


@pytest.fixture(scope="module")
def trained():
    steps = [KFold(4), {"model": {"_or_": [PLSRegression(1), Ridge(0.1)]}}]
    return nirs4all.run(steps, {"X": X, "y": Y}, random_state=1, save_artifacts=False, save_charts=False, verbose=0)


def test_a_run_ranks_its_variants_and_gives_the_scores_of_its_final_model(trained):
    held_out = np.empty(len(Y))
    for train, valid in KFold(4).split(X):
        held_out[valid] = Ridge(0.1).fit(X[train], Y[train]).predict(X[valid])
    assert trained.best["model_name"] == trained.final["model_name"] == trained.cv_best["model_name"] == "Ridge"
    assert set(trained.get_models()) == {"PLSRegression", "Ridge"}
    average = next(row for row in trained.filter(partition="val", fold_id="avg") if row["model_name"] == "Ridge")
    np.testing.assert_allclose(np.ravel(average["y_pred"])[np.argsort(average["sample_indices"])], held_out, rtol=1e-9)
    assert average["scores"]["val"]["rmse"] == pytest.approx(root_mean_squared_error(Y, held_out))
    assert average["scores"]["val"]["mae"] == pytest.approx(mean_absolute_error(Y, held_out))
    assert average["scores"]["val"]["r2"] == pytest.approx(r2_score(Y, held_out))
    top = [row["val_score"] for row in trained.top(2)]
    assert top == sorted(top) and top[0] == pytest.approx(trained.cv_best_score)
    assert next(line for line in trained.report() if line["model_name"] == "Ridge")["cv_score"] == pytest.approx(trained.cv_best_score)


def test_the_tables_of_a_run_hold_all_its_rows(trained):
    rows = trained.predictions.to_dicts()
    assert trained.num_predictions == len(rows) == len(trained.predictions.to_dataframe())
    assert {row["fold_id"] for row in trained.filter(partition="val", model_name="Ridge")} == {"fold0", "fold1", "fold2", "fold3", "avg", "w_avg"}
    json.dumps([{key: row[key] for key in ("dataset", "model_name", "partition", "fold_id", "val_score", "scores")} for row in rows])


@pytest.mark.parametrize("stored", [True, False])
def test_the_model_file_of_a_run_predicts_as_the_run(tmp_path, stored):
    options = {"workspace_path": tmp_path / "workspace"} if stored else {"save_artifacts": False}
    result = nirs4all.run([KFold(4), Ridge()], (X, Y), save_charts=False, verbose=0, **options)
    expected = Ridge().fit(X, Y).predict(X[:3])
    for model in (result, result.best, result.export(tmp_path / "model.n4a")):
        np.testing.assert_allclose(np.ravel(nirs4all.predict(model, X[:3]).y_pred), expected, rtol=1e-9)


def test_nothing_can_be_predicted_or_exported_without_a_final_model(tmp_path):
    result = nirs4all.run([KFold(4), Ridge()], (X, Y), refit=False, save_artifacts=False, save_charts=False, verbose=0)
    assert np.isfinite(result.cv_best_score)
    with pytest.raises((ValueError, RuntimeError), match="refit: true"):
        nirs4all.predict(result, X[:3])
    with pytest.raises((ValueError, RuntimeError), match="refit: true"):
        result.export(tmp_path / "model.n4a")
