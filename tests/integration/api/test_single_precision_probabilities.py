"""Classifiers whose float32 probabilities sum to one only within float32 rounding."""

import numpy as np
import pytest
from nirs4all_io import MultimodalDataset, TensorSource
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.naive_bayes import GaussianNB

import nirs4all
from nirs4all.data import SpectroDataset
from nirs4all.operators.models import MetaModel
from tests._core_reads import lines

TRAIN = 60


class SinglePrecisionNB(GaussianNB):
    """A classifier that computes in float32, as neural networks and XGBoost do."""

    def fit(self, X, y, sample_weight=None):
        return super().fit(np.asarray(X, dtype=np.float32), y, sample_weight)

    def predict(self, X):
        return super().predict(np.asarray(X, dtype=np.float32))

    def predict_proba(self, X):
        return super().predict_proba(np.asarray(X, dtype=np.float32))


def _spectra():
    """Rows for which GaussianNB of scikit-learn misses a sum of one by more than 1e-6."""
    rng = np.random.default_rng(3)
    classes = np.arange(TRAIN + 3000) % 3
    X = (np.eye(3, 8)[classes] * 1.7 + rng.normal(size=(len(classes), 8))).astype(np.float32)
    expected = GaussianNB().fit(X[:TRAIN], classes[:TRAIN]).predict_proba(X[TRAIN:])
    if expected.dtype != np.float32:
        pytest.skip("GaussianNB of this scikit-learn release returns float64 probabilities")
    assert np.abs(expected.astype(float).sum(axis=1) - 1).max() > 1e-6
    return X, classes, expected


def _dataset(X, classes):
    dataset = SpectroDataset("single_precision")
    dataset.add_samples(X[:TRAIN], {"partition": "train"})
    dataset.add_samples(X[TRAIN:], {"partition": "test"})
    dataset.add_targets(classes)
    dataset.set_task_type("multiclass")
    return dataset


@pytest.mark.parametrize("splitter", [StratifiedKFold(4), RepeatedStratifiedKFold(n_splits=3, n_repeats=2, random_state=0)],
                         ids=["folds", "repeated_folds"])
def test_float32_probabilities_equal_scikit_learn(splitter, tmp_path):
    X, classes, expected = _spectra()
    with nirs4all.run([splitter, {"model": SinglePrecisionNB()}], _dataset(X, classes), verbose=0, save_charts=False,
                      random_state=0, workspace_path=tmp_path / "run") as result:
        row = next(item for item in lines(result, partition="test")
                   if str(item["fold"]) == "refit")
        np.testing.assert_allclose(row["probabilities"], expected, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(np.ravel(row["predicted"]), expected.argmax(axis=1))


def test_float32_probabilities_feed_a_stack(tmp_path):
    X, classes, _ = _spectra()
    pipeline = [StratifiedKFold(4), {"model": SinglePrecisionNB()}, {"model": MetaModel(LogisticRegression(), use_proba=True)}]
    with nirs4all.run(pipeline, _dataset(X, classes), verbose=0, save_charts=False, random_state=0,
                      workspace_path=tmp_path / "run") as result:
        assert 0.4 < result.best.score(partition="test") <= 1


@pytest.mark.parametrize("model", [SinglePrecisionNB, lambda: LogisticRegression(max_iter=1000)], ids=["naive_bayes", "logistic"])
def test_float32_classifiers_of_a_partial_source_feed_a_stack(model, tmp_path):
    rng = np.random.default_rng(3)
    classes = np.arange(36) % 3
    ids = [f"s{row:02d}" for row in range(36)]
    present = ~np.isin(np.arange(36), [4, 11, 19, 26])

    def source(name, width, **options):
        values = (np.eye(3, width)[classes] * 1.5 + rng.normal(size=(36, width))).astype(np.float32)
        return TensorSource(values, ids, representation_id="tabular_numeric",
                            feature_names=[f"{name}{column}" for column in range(width)], **options)

    cohort = MultimodalDataset(
        {"nir": source("a", 6), "lab": source("b", 5, presence_mask=present)}, sample_ids=ids, y=classes,
        groups=[f"g{row // 3}" for row in range(36)], partitions=["train"] * 27 + ["test"] * 9, target_names=["class"], name="partial")
    pipeline = [GroupKFold(3), {"branch": {"by_source": True, "missing_source_policy": "zero_with_indicator",
                                           "steps": {"nir": [model()], "lab": [model()]}}},
                {"merge": "predictions"}, LogisticRegression(max_iter=1000)]
    with nirs4all.run(pipeline, cohort, verbose=0, save_charts=False, random_state=0, workspace_path=tmp_path / "run") as result:
        assert 0.4 < result.best.score(partition="test") <= 1
