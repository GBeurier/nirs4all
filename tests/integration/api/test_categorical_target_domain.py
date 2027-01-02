"""Classifiers score and replay in their fitted discretizer's class domain."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from n4m import roles
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

import nirs4all
from tests._core_reads import lines, numbers


@pytest.fixture
def data():
    x = np.random.default_rng(29).normal(size=(48, 6))
    y = 3 * x[:, 0] + .1 * x[:, 1]
    return x, y, {"x_train": x[:36], "y_train": y[:36], "x_test": x[36:], "y_test": y[36:]}


def test_scoring_targets_on_a_bin_edge_keep_the_training_class(tmp_path: Path):
    """The median of the training targets is a bin edge that 32-bit rounding would cross."""
    x = np.random.default_rng(5).normal(size=(37, 4))
    y = 0.7 + 0.05 * np.argsort(np.argsort(x[:, 0])) - 0.05 * 18
    y[np.argsort(x[:, 0])[18]] = 0.7
    assert np.median(y) == 0.7 and float(np.float32(0.7)) < 0.7
    pipeline = [{"y_processing": roles.IntegerKBinsDiscretizer(return_centers=True, n_bins=2, strategy="quantile", encode="ordinal")},
                LogisticRegression()]
    with nirs4all.run(pipeline, {"x_train": x, "y_train": y, "x_test": x[:9], "y_test": y[:9]},
                      save_artifacts=False, save_charts=False, verbose=0) as result:
        archive = result.export(tmp_path / "bins.n4a")
        row, = lines(result, partition="test", fold="refit")
    np.testing.assert_array_equal(np.ravel(row["measured"]), (np.r_[y, y[:9]][row["positions"]] >= 0.7).astype(float))
    classes = LogisticRegression().fit(x, y >= 0.7).predict(x)
    np.testing.assert_array_equal(numbers(nirs4all.predict(archive, x).predicted), classes.astype(float))


@pytest.mark.parametrize("mode", ["fixed", "fixed_multiclass", "uniform", "quantile"])
def test_native_class_scores_and_archive_replay_keep_class_ids(mode, data, tmp_path: Path):
    x, y, dataset = data
    original = y.copy()
    fixed = mode.startswith("fixed")
    operator = roles.RangeDiscretizer(edges=[-1., 1.] if mode == "fixed_multiclass" else [0.]) if fixed else roles.IntegerKBinsDiscretizer(return_centers=True, n_bins=2, strategy=mode, encode="ordinal")
    classes = {0, 1, 2} if mode == "fixed_multiclass" else {0, 1}
    train = y[:36]
    edges = {"fixed": [0.], "fixed_multiclass": [-1., 1.], "uniform": [(train.min() + train.max()) / 2], "quantile": [np.median(train)]}[mode]
    labels = np.digitize(y, edges)
    pipeline = [{"y_processing": operator}]
    if fixed:
        pipeline.append(KFold(3, shuffle=True, random_state=7))
    pipeline.append(LogisticRegression())
    result = nirs4all.run(pipeline, dataset, save_artifacts=False, save_charts=False, verbose=0)
    assert _chosen_by(result) == {"balanced_accuracy"}
    assert result.best.task == "classification"
    for row in lines(result):
        truth = np.asarray(row["measured"]).reshape(-1)
        prediction = np.asarray(row["predicted"]).reshape(-1)
        assert set(np.unique(truth)) <= classes
        assert set(np.unique(prediction)) <= classes
        np.testing.assert_array_equal(truth, labels[np.asarray(row["positions"], dtype=int)])
        score = balanced_accuracy_score(truth, prediction)
        assert row["score"] == pytest.approx(score)

    archive = tmp_path / f"{mode}.n4a"
    result.export(archive)
    predicted = nirs4all.predict(archive, x[36:])
    np.testing.assert_array_equal(numbers(predicted.predicted), LogisticRegression().fit(x[:36], labels[:36]).predict(x[36:]))
    np.testing.assert_array_equal(y, original)


@pytest.mark.parametrize("operator", [
    roles.IntegerKBinsDiscretizer(return_centers=True, n_bins=2, strategy="uniform", encode="ordinal"),
    roles.IntegerKBinsDiscretizer(return_centers=True, n_bins=2, strategy="quantile", encode="ordinal"),
    roles.IntegerKBinsDiscretizer(n_bins=2, strategy="uniform", return_centers=True),
], ids=["uniform", "quantile", "centers"])
@pytest.mark.parametrize("model", [LogisticRegression(), {"_or_": [LogisticRegression(), DecisionTreeClassifier(random_state=0)]}], ids=["model", "choice"])
def test_the_folds_share_the_cut_points_of_the_training_rows(operator, model, data):
    """The classes are the question that the model answers: each fold has the same ones, and a notice says so."""
    x, y, dataset = data
    train = y[:36]
    cut = (train.min() + train.max()) / 2 if operator.strategy == "uniform" else np.median(train)
    classes = train >= cut
    result = nirs4all.run([{"y_processing": operator}, KFold(3), model], dataset, save_artifacts=False, save_charts=False, verbose=0)
    assert any("learned the points of its cut once, from the 36 training rows" in notice for notice in result.notices), result.notices
    held_out = cross_val_predict(LogisticRegression(), x[:36], classes, cv=KFold(3))
    scores = [row["score"] for row in lines(result, partition="cv", fold="folds") if row["name"] == "LogisticRegression"]
    assert scores == pytest.approx([balanced_accuracy_score(classes, held_out)])


def test_a_pipeline_that_ends_with_cut_points_is_refused(data):
    operator = Pipeline([("scale", StandardScaler()), ("bins", roles.RangeDiscretizer(edges=[0.]))])
    with pytest.raises(ValueError, match="cannot be used in `y_processing`|Cut the target at points"):
        nirs4all.run([{"y_processing": operator}, KFold(3), LogisticRegression()], data[2],
                     save_artifacts=False, save_charts=False, verbose=0)


def _chosen_by(result) -> set[str]:
    """The metrics of the columns of scores of the table of models."""
    return {name.partition(".")[2] for name in result.models.table() if "." in name}


def test_two_tasks_need_two_pipelines(data):
    bins = {"y_processing": roles.RangeDiscretizer(edges=[0.])}
    with pytest.raises(ValueError, match="write one pipeline for each of the two tasks"):
        nirs4all.run([KFold(3), Ridge(), bins, LogisticRegression()], data[2], save_artifacts=False, save_charts=False, verbose=0)
    result = nirs4all.run([[KFold(3), Ridge()], [bins, KFold(3), LogisticRegression()]], data[2],
                          save_artifacts=False, save_charts=False, verbose=0)
    rows = lines(result)
    assert {row["model"].task for row in rows} == {"regression", "classification"}
    for row in rows:
        metric = {"regression": "rmse", "classification": "balanced_accuracy"}[row["model"].task]
        assert row["score"] == row["rows"].score(metric)


def test_fixed_bin_cv_without_refit_matches_original_studio_trigger(data):
    result = nirs4all.run([{"y_processing": roles.RangeDiscretizer(edges=[0.])}, KFold(3), LogisticRegression()], data[2],
                         refit=False, save_artifacts=False, save_charts=False, verbose=0)
    assert not result.best.refitted and not lines(result, fold="refit")
    assert result.best.task == "classification"
    assert _chosen_by(result) == {"balanced_accuracy"}
    assert np.isfinite(result.best.score())
    for row in lines(result):
        assert set(np.unique(row["measured"])) <= {0, 1}
        assert set(np.unique(row["predicted"])) <= {0, 1}
