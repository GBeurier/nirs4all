"""``{"merge": "mean"}`` of classifier branches averages class numbers: it is refused, and the forms it names run."""

import numpy as np
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

import nirs4all
from nirs4all.api.result import _DagmlExportedModel, _DagmlNativeFusionModel
from nirs4all.data import SpectroDataset

TRAIN = 90


def _models():
    return [LogisticRegression(max_iter=500), DecisionTreeClassifier(max_depth=3, random_state=0), KNeighborsClassifier(1)]


def _cohort(labels, *, sources=False):
    rng = np.random.default_rng(4)
    codes = np.arange(150) % len(labels)
    X = (np.eye(len(labels), 6)[codes] * 1.4 + rng.normal(size=(150, 6))).astype(np.float32)
    y = np.array(labels)[codes]
    dataset = SpectroDataset("classes")
    for rows, partition in ((X[:TRAIN], "train"), (X[TRAIN:], "test")):
        dataset.add_samples([rows[:, :3], rows[:, 3:]] if sources else rows, {"partition": partition})
    dataset.add_targets(y)
    return dataset, X, codes, y


def _run(pipeline, dataset, tmp_path):
    return nirs4all.run(pipeline, dataset, verbose=0, save_charts=False, random_state=0, workspace_path=tmp_path / "run")


def test_the_mean_of_class_numbers_names_classes_that_no_model_chose():
    """Why the merge is refused, computed with scikit-learn only."""
    _, X, codes, _ = _cohort([0, 1, 2])
    chosen = np.array([model.fit(X[:TRAIN], codes[:TRAIN]).predict(X[TRAIN:]) for model in _models()])
    rounded = np.floor(chosen.mean(axis=0) + 0.5)
    assert np.all(chosen != rounded, axis=0).sum() == 9


@pytest.mark.parametrize("by_source", [False, True], ids=["branches", "sources"])
@pytest.mark.parametrize("labels", [[0, 1], [3, 7], [5, 8, 11], ["barley", "oat", "wheat"]], ids=["two", "two-numbers", "three", "text"])
def test_mean_merge_of_classifiers_is_refused(labels, by_source, tmp_path):
    dataset, *_ = _cohort(labels, sources=by_source)
    branch = {"by_source": True, "steps": [LogisticRegression()]} if by_source else [[model] for model in _models()]
    with pytest.raises(Exception, match="VotingClassifier"):
        _run([KFold(3), {"branch": branch}, {"merge": "mean"}], dataset, tmp_path)


def test_a_saved_mean_of_classifiers_no_longer_predicts():
    """SDK 1.10.0 returned 5.0 for the classes 3 and 7 from such an archive."""
    _, X, _, y = _cohort([3, 7])
    members = [_DagmlExportedModel(model.fit(X[:TRAIN], y[:TRAIN]), None) for model in _models()[:2]]
    saved = _DagmlNativeFusionModel.__new__(_DagmlNativeFusionModel)
    saved.__setstate__({"members": members})
    with pytest.raises(ValueError, match="average.* class numbers"):
        saved.predict(X[TRAIN:])


class _RegressorWithClasses(BaseEstimator, RegressorMixin):
    def fit(self, X, y):
        self.fitted_ = Ridge().fit(X, y)
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X):
        return self.fitted_.predict(X)


def test_a_mean_of_regressors_with_an_attribute_classes_predicts(tmp_path):
    rng = np.random.default_rng(4)
    X = rng.normal(size=(60, 5))
    y = X @ np.arange(5) + rng.normal(size=60)
    with _run([KFold(3), {"branch": [[_RegressorWithClasses()], [Ridge(50.0)]]}, {"merge": "mean"}], (X[:45], y[:45]), tmp_path) as result:
        predicted = nirs4all.predict(model=result.export(tmp_path / "model.n4a"), data=X[45:]).y_pred
    expected = np.mean([Ridge(alpha).fit(X[:45], y[:45]).predict(X[45:]) for alpha in (1.0, 50.0)], axis=0)
    np.testing.assert_allclose(np.ravel(predicted), expected, rtol=1e-4)


@pytest.mark.parametrize("voting", ["hard", "soft"])
def test_the_voting_classifier_that_the_refusal_names_runs(voting, tmp_path):
    dataset, X, _, y = _cohort(["barley", "oat", "wheat"])
    ensemble = VotingClassifier([(str(index), model) for index, model in enumerate(_models())], voting=voting)
    with _run([KFold(3), ensemble], dataset, tmp_path) as result:
        predicted = nirs4all.predict(model=result.export(tmp_path / "model.n4a"), data=X[TRAIN:]).y_pred
    np.testing.assert_array_equal(np.ravel(predicted), ensemble.fit(X[:TRAIN], y[:TRAIN]).predict(X[TRAIN:]))


@pytest.mark.parametrize("by_source", [False, True], ids=["branches", "sources"])
def test_the_stack_that_the_refusal_names_runs(by_source, tmp_path):
    dataset, X, _, y = _cohort(["barley", "oat", "wheat"], sources=by_source)
    branch = {"by_source": True, "steps": [LogisticRegression()]} if by_source else [[model] for model in _models()[:2]]
    with _run([KFold(3), {"branch": branch}, {"merge": "predictions"}, LogisticRegression()], dataset, tmp_path) as result:
        predicted = nirs4all.predict(model=result.export(tmp_path / "model.n4a"), data=X[TRAIN:]).y_pred
    assert set(np.ravel(predicted)) <= {"barley", "oat", "wheat"}
    assert np.mean(np.ravel(predicted) == y[TRAIN:]) > 0.5
