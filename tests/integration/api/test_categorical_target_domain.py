"""Classifiers score and replay in their fitted discretizer's class domain."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from n4m import roles
from nirs4all_core import N4mRolePipeline
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

import nirs4all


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
    scoring = nirs4all.predict(archive, x).scoring_targets(y)
    np.testing.assert_array_equal(np.ravel(scoring["values"]), (y >= 0.7).astype(float))


@pytest.mark.parametrize("mode", ["fixed", "fixed_multiclass", "uniform", "quantile"])
def test_native_class_scores_and_archive_replay_keep_class_ids(mode, data, tmp_path: Path):
    x, y, dataset = data
    original = y.copy()
    fixed = mode.startswith("fixed")
    operator = roles.RangeDiscretizer(edges=[-1., 1.] if mode == "fixed_multiclass" else [0.]) if fixed else roles.IntegerKBinsDiscretizer(return_centers=True, n_bins=2, strategy=mode, encode="ordinal")
    classes = {0, 1, 2} if mode == "fixed_multiclass" else {0, 1}
    pipeline = [{"y_processing": operator}]
    if fixed:
        pipeline.append(KFold(3, shuffle=True, random_state=7))
    pipeline.append(LogisticRegression())
    result = nirs4all.run(pipeline, dataset, save_artifacts=False, save_charts=False, verbose=0)
    assert result.best.get("metric") == "balanced_accuracy"
    assert result.best.get("task_type") == "classification"
    for row in result.predictions.filter_predictions():
        truth = np.asarray(row["y_true"]).reshape(-1)
        prediction = np.asarray(row["y_pred"]).reshape(-1)
        assert set(np.unique(truth)) <= classes
        assert set(np.unique(prediction)) <= classes
        indices = np.asarray(row["sample_indices"], dtype=int)
        score = balanced_accuracy_score(truth, prediction)
        native = row.get(f"{row['partition']}_score")
        if native is not None:
            assert native == pytest.approx(score)

    archive = tmp_path / f"{mode}.n4a"
    result.export(archive)
    predicted = nirs4all.predict(archive, x[36:])
    assert set(np.ravel(predicted.y_pred)) <= classes
    np.testing.assert_array_equal(y, original)


@pytest.mark.parametrize("operator", [
    roles.IntegerKBinsDiscretizer(return_centers=True, n_bins=2, strategy="uniform", encode="ordinal"),
    roles.IntegerKBinsDiscretizer(return_centers=True, n_bins=2, strategy="quantile", encode="ordinal"),
    roles.IntegerKBinsDiscretizer(n_bins=2, strategy="uniform", return_centers=True),
    Pipeline([("scale", StandardScaler()), ("bins", roles.RangeDiscretizer(edges=[0.]))]),
])
def test_learned_cv_domains_refused_before_fit(operator, data, monkeypatch):
    monkeypatch.setattr(N4mRolePipeline, "fit_recipe", lambda *args, **kwargs: pytest.fail("unsupported CV must fail before fit"))
    with pytest.raises(ValueError, match="cannot be used in `y_processing`|Cut the target at points"):
        nirs4all.run([{"y_processing": operator}, KFold(3), LogisticRegression()], data[2],
                     save_artifacts=False, save_charts=False, verbose=0)


def test_model_task_is_resolved_for_each_public_checkpoint(data):
    result = nirs4all.run([KFold(3), Ridge(), {"y_processing": roles.RangeDiscretizer(edges=[0.])}, LogisticRegression()], data[2],
                         save_artifacts=False, save_charts=False, verbose=0)
    rows = result.predictions.filter_predictions()
    assert {row["task_type"] for row in rows} == {"regression", "classification"}
    assert {row["metric"] for row in rows} == {"rmse", "balanced_accuracy"}


def test_fixed_bin_cv_without_refit_matches_original_studio_trigger(data):
    result = nirs4all.run([{"y_processing": roles.RangeDiscretizer(edges=[0.])}, KFold(3), LogisticRegression()], data[2],
                         refit=False, save_artifacts=False, save_charts=False, verbose=0)
    assert result.best["task_type"] == "classification"
    assert result.best["metric"] == "balanced_accuracy"
    assert np.isfinite(result.cv_best_score)
    for row in result.predictions.filter_predictions():
        assert set(np.unique(row["y_true"])) <= {0, 1}
        assert set(np.unique(row["y_pred"])) <= {0, 1}


def test_raw_classifier_model_choices_cannot_bypass_target_domain_admission(data, monkeypatch):
    models = [LogisticRegression(), DecisionTreeClassifier()]
    for model in models:
        monkeypatch.setattr(type(model), "fit", lambda *args, **kwargs: pytest.fail("unqualified model-choice CV fitted"))
    pipeline = [{"y_processing": roles.IntegerKBinsDiscretizer(return_centers=True, n_bins=2, encode="ordinal")}, KFold(3), {"_or_": models}]
    with pytest.raises(ValueError, match="cannot be used in `y_processing`|Cut the target at points"):
        nirs4all.run(pipeline, data[2], save_artifacts=False, save_charts=False, verbose=0)
