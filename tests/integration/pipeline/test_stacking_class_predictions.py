"""What the last model of a stack reads from classifiers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB

import nirs4all
from nirs4all.data import SpectroDataset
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
