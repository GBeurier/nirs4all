"""What the last model of a stack reads from classifiers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data import SpectroDataset
from nirs4all.data.predictions import Predictions
from nirs4all.operators.models import MetaModel, StackingConfig, TestAggregation
from nirs4all.pipeline.dagml.rt import RtError

pytestmark = pytest.mark.sklearn

TRAIN, TOTAL = 90, 150


def _splitter() -> StratifiedKFold:
    return StratifiedKFold(3, shuffle=True, random_state=1)


def _bases() -> list[Any]:
    return [GaussianNB(), LogisticRegression(C=0.3, max_iter=2000)]


def _last() -> LogisticRegression:
    return LogisticRegression(C=0.7, max_iter=2000)


def _cohort(names: list[Any]) -> tuple[np.ndarray, np.ndarray, SpectroDataset]:
    """Samples of one class per name. The names change nothing else."""
    codes = np.arange(TOTAL) % len(names)
    x = (np.eye(len(names), 6)[codes] * 1.7 + np.random.default_rng(0).normal(size=(TOTAL, 6))).astype(np.float32)
    y = np.array(names)[codes]
    dataset = SpectroDataset("classes")
    for partition, rows in (("train", slice(0, TRAIN)), ("test", slice(TRAIN, TOTAL))):
        dataset.add_samples(x[rows], {"partition": partition})
        dataset.add_targets(y[rows])
    dataset.set_task_type("binary" if len(names) == 2 else "multiclass")
    return x, y, dataset


@pytest.mark.parametrize("names", [[0, 1], [0, 1, 2], ["b", "c", "a"], [0, 1, 2, 3]], ids=["two", "three", "three-renamed", "four"])
def test_probability_stack_equals_scikit_learn(names: list[Any], tmp_path: Path) -> None:
    """Every class of every base model reaches the last model, in training and prediction."""
    x, y, dataset = _cohort(names)
    with nirs4all.run([_splitter(), *_bases(), {"model": MetaModel(_last(), use_proba=True)}], dataset, random_state=0,
                      workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
        final = [row for row in result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)
                 if row["model_name"].startswith("MetaModel")][-1]
        replayed = np.ravel(nirs4all.predict(result.export(tmp_path / "stack.n4a"), x[TRAIN:]).y_pred)
    reference = StackingClassifier([(str(index), model) for index, model in enumerate(_bases())], final_estimator=_last(),
                                   cv=_splitter(), stack_method="predict_proba").fit(x[:TRAIN], y[:TRAIN])
    ids = np.asarray(final["sample_indices"])
    np.testing.assert_allclose(np.asarray(final["y_proba"]).reshape(len(ids), -1), reference.predict_proba(x[ids]), rtol=0, atol=1e-5)
    np.testing.assert_array_equal(replayed, reference.predict(x[TRAIN:]))
    assert final["test_score"] == pytest.approx(balanced_accuracy_score(y[ids], reference.predict(x[ids])), abs=1e-6)


def test_probability_stack_comes_back_from_the_workspace_and_trains_again(tmp_path: Path) -> None:
    """Three classes: the reopened run predicts the same classes, and ``retrain`` equals scikit-learn on new rows."""
    x, _, dataset = _cohort(["b", "c", "a"])
    project = tmp_path / "workspace"
    with nirs4all.run([_splitter(), *_bases(), {"model": MetaModel(_last(), use_proba=True)}], dataset, random_state=0,
                      workspace_path=project, save_charts=False, verbose=0) as result:
        archive = result.export(tmp_path / "stack.n4a")
    (row,) = Predictions.from_workspace(project).filter_predictions(partition="test", fold_id="final", load_arrays=False)
    reopened = nirs4all.predict(chain_id=row["chain_id"], data=x[TRAIN:], workspace_path=project, trust_host_state=True)
    np.testing.assert_array_equal(np.ravel(reopened.y_pred), np.ravel(nirs4all.predict(archive, x[TRAIN:]).y_pred))

    codes = np.random.default_rng(5).permutation(TOTAL) % 3
    new_x = (np.eye(3, 6)[codes] * 1.7 + np.random.default_rng(6).normal(size=(TOTAL, 6))).astype(np.float32)
    new_y = np.array(["b", "c", "a"])[codes]
    with nirs4all.retrain(archive, (new_x[:TRAIN], new_y[:TRAIN]), engine="dag-ml", verbose=0) as retrained:
        again = np.ravel(nirs4all.predict(retrained.export(tmp_path / "again.n4a"), new_x[TRAIN:]).y_pred)
    reference = StackingClassifier([(str(index), model) for index, model in enumerate(_bases())], final_estimator=_last(),
                                   cv=_splitter(), stack_method="predict_proba").fit(new_x[:TRAIN], new_y[:TRAIN])
    np.testing.assert_array_equal(again, reference.predict(new_x[TRAIN:]))


def _weighted(use_proba: bool, **options: Any) -> dict[str, Any]:
    return {"model": MetaModel(_last(), use_proba=use_proba, stacking_config=StackingConfig(test_aggregation=TestAggregation.WEIGHTED_MEAN), **options)}


@pytest.mark.parametrize("steps", [
    [*_bases(), _weighted(False)],
    [GaussianNB(), RidgeClassifier(), _weighted(True)],
    [*_bases(), {"model": MetaModel(_last(), name="first")}, _weighted(False, name="second", source_models=["first"])],
], ids=["labels", "one-model-without-probabilities", "second-level"])
def test_class_numbers_are_not_averaged(steps: list[Any], tmp_path: Path) -> None:
    """The mean of classes 0 and 2 would be class 1."""
    with pytest.raises(RtError, match="cannot average the class predictions"):
        nirs4all.run([_splitter(), *steps], _cohort([0, 1, 2])[2], workspace_path=tmp_path, save_charts=False, verbose=0)


@pytest.mark.parametrize("names, use_proba", [([0, 1], False), ([0, 1, 2], True)], ids=["two-classes", "probabilities"])
def test_weighted_fold_models_do_not_depend_on_the_class_names(names: list[int], use_proba: bool, tmp_path: Path) -> None:
    """The share of votes for one of two classes and the mean probabilities stay valid."""
    predictions = []
    for order in (names, names[::-1]):
        _, _, dataset = _cohort(order)
        with nirs4all.run([_splitter(), *_bases(), _weighted(use_proba)], dataset, random_state=0,
                          workspace_path=tmp_path / str(order[0]), save_charts=False, verbose=0) as result:
            final = [row for row in result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)
                     if row["model_name"].startswith("MetaModel")][-1]
        codes = np.argsort(order)[np.ravel(final["y_pred"]).astype(int)]
        predictions.append(dict(zip(final["sample_indices"], codes, strict=True)))
    assert predictions[0] == predictions[1]


def test_branch_probabilities_and_labels_come_back_from_the_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Classifiers in branches, read as probabilities: the stored rows and the stored model give the classes of scikit-learn."""
    x, y, dataset = _cohort(["b", "c", "a"])
    project = tmp_path / "workspace"
    branches = [[{"model": model}] for model in _bases()]
    merge = {"predictions": [{"branch": 0, "proba": True}, {"branch": 1, "proba": True}]}
    nirs4all.run([StandardScaler(), _splitter(), {"branch": branches}, {"merge": merge}, {"model": _last(), "name": "Last"}], dataset,
                 workspace_path=project, save_charts=False, verbose=0).close()
    fit, bases = slice(0, TRAIN), [make_pipeline(StandardScaler(), model) for model in _bases()]
    columns = np.hstack([cross_val_predict(base, x[fit], y[fit], cv=_splitter(), method="predict_proba") for base in bases])
    reference = _last().fit(columns, y[fit])
    probabilities = reference.predict_proba(np.hstack([base.fit(x[fit], y[fit]).predict_proba(x) for base in bases]))
    labels = reference.classes_[probabilities.argmax(axis=1)]

    (row,) = [row for row in Predictions.from_workspace(project).filter_predictions(partition="test", fold_id="final", load_arrays=True) if row["model_name"] == "Last"]
    ids = np.asarray(row["sample_indices"])
    np.testing.assert_array_equal(Predictions.classification_labels(row), labels[ids])
    np.testing.assert_allclose(np.asarray(row["y_proba"]).reshape(len(ids), -1), probabilities[ids], rtol=0, atol=1e-5)
    for model in (GaussianNB, LogisticRegression, StandardScaler):
        monkeypatch.setattr(model, "fit", lambda *args, **kwargs: pytest.fail("a replay must not fit"))
    replay = nirs4all.predict(data=x[TRAIN:][::-1], chain_id=row["chain_id"], workspace_path=project, trust_host_state=True, verbose=0)
    np.testing.assert_array_equal(np.ravel(replay.y_pred), labels[TRAIN:][::-1])
