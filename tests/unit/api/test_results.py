"""What `predict` and `explain` return, and the rows, the scores and the files of a run."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold

import nirs4all
from nirs4all import ExplainResult
from tests._core_reads import lines

X = np.random.default_rng(5).normal(size=(48, 6))
Y = X[:, 0] - 2 * X[:, 1] + 0.1 * np.random.default_rng(6).normal(size=48)


def test_predictions_have_their_values_their_names_and_their_table():
    result = nirs4all.predictions([1.0, 2.0, 3.0], ["a", "b", "c"], name="PLS")
    assert len(result) == 3 and result.predicted.shape == (3,)
    assert result.predicted.tolist() == [1.0, 2.0, 3.0]
    assert result.measured is None and result.probabilities is None and len(result.metadata.columns) == 0
    table = result.table()
    assert table["sample_ids"].tolist() == ["a", "b", "c"] and table["predicted"].tolist() == [1.0, 2.0, 3.0]
    assert "PLS" in repr(result)


def test_several_targets_have_one_column_each():
    result = nirs4all.predictions(np.arange(6.0).reshape(3, 2), targets=["fat", "salt"])
    np.testing.assert_array_equal(result.predicted, np.arange(6.0).reshape(3, 2))
    assert [target["name"] for target in result.targets] == ["fat", "salt"]
    assert result.table()["predicted.fat"].tolist() == [0.0, 2.0, 4.0] and result.table()["predicted.salt"].tolist() == [1.0, 3.0, 5.0]


def test_one_string_is_not_a_list_of_names():
    with pytest.raises(ValueError, match="must be a list"):
        nirs4all.predictions([1.0, 2.0], sample_ids="ab")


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
    assert trained.best.name == "Ridge" and trained.best.refitted and trained.best.chosen
    assert {model.name for model in trained.models} == {"PLSRegression", "Ridge"}
    average = next(row for row in lines(trained, partition="cv", fold="folds") if row["name"] == "Ridge")
    np.testing.assert_allclose(np.ravel(average["predicted"])[np.argsort(average["positions"])], held_out, rtol=1e-9)
    assert average["model"].score("cv.rmse") == pytest.approx(root_mean_squared_error(Y, held_out))
    assert average["model"].score("cv.mae") == pytest.approx(mean_absolute_error(Y, held_out))
    assert average["model"].score("cv.r2") == pytest.approx(r2_score(Y, held_out))
    top = [model.score() for model in trained.models.top(2)]
    assert top == sorted(top) and top[0] == pytest.approx(trained.best.score())
    report = trained.models.report()
    assert report["RMSECV"][list(report["name"]).index("Ridge")] == pytest.approx(trained.best.score())


def test_the_tables_of_a_run_hold_all_its_rows(trained):
    assert len(trained.models) == len(trained.models.table()) == 2
    assert len(trained.models.predictions("cv").table()) == 2 * len(Y)
    assert trained.models.folds()["fold"].tolist() == ["fold0", "fold1", "fold2", "fold3"] * 2
    assert {row["fold"] for row in lines(trained, partition="cv", name="Ridge")} == {"fold0", "fold1", "fold2", "fold3", "folds"}


@pytest.mark.parametrize("stored", [True, False])
def test_the_model_file_of_a_run_predicts_as_the_run(tmp_path, stored):
    options = {"workspace_path": tmp_path / "workspace"} if stored else {"save_artifacts": False}
    result = nirs4all.run([KFold(4), Ridge()], (X, Y), save_charts=False, verbose=0, **options)
    expected = Ridge().fit(X, Y).predict(X[:3])
    for model in (result, result.best, result.export(tmp_path / "model.n4a")):
        np.testing.assert_allclose(np.ravel(nirs4all.predict(model, X[:3]).predicted), expected, rtol=1e-9)


def test_nothing_can_be_predicted_or_exported_without_a_final_model(tmp_path):
    result = nirs4all.run([KFold(4), Ridge()], (X, Y), refit=False, save_artifacts=False, save_charts=False, verbose=0)
    assert np.isfinite(result.best.score())
    with pytest.raises((ValueError, RuntimeError), match="refit: true"):
        nirs4all.predict(result, X[:3])
    with pytest.raises((ValueError, RuntimeError), match="refit: true"):
        result.export(tmp_path / "model.n4a")
