"""``{"merge": "mean"}`` of classifier branches, compared with scikit-learn fits of the same branches."""

import numpy as np
import pytest
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

import nirs4all
from nirs4all.data import SpectroDataset

TRAIN = 90
PUBLISHED_TEST_ACCURACY = {2: 0.8, 3: 49 / 60}


def _models(count):
    return [LogisticRegression(max_iter=500), DecisionTreeClassifier(max_depth=3, random_state=0), KNeighborsClassifier(1)][:count]


def _cohort(labels):
    rng = np.random.default_rng(4)
    codes = np.arange(150) % len(labels)
    X = (np.eye(len(labels), 6)[codes] * 1.4 + rng.normal(size=(150, 6))).astype(np.float32)
    return X, codes, np.array(labels)[codes]


def _run(pipeline, X, y, tmp_path):
    data = {"train_x": X[:TRAIN], "train_y": y[:TRAIN], "test_x": X[TRAIN:], "test_y": y[TRAIN:]}
    return nirs4all.run(pipeline, data, verbose=0, save_charts=False, random_state=0, workspace_path=tmp_path / "run")


def _votes(models, X, codes, fit, evaluate):
    """The second class when at least half of the branches choose it, as in SDK 1.10.0."""
    chosen = np.array([model.fit(X[fit], codes[fit]).predict(X[evaluate]) for model in models])
    return (2 * chosen.sum(axis=0) >= len(models)).astype(int)


@pytest.mark.parametrize("branches", [2, 3])
@pytest.mark.parametrize("labels", [[0, 1], [3, 7], ["no", "yes"]], ids=["codes", "numbers", "text"])
def test_mean_of_two_classes_is_the_vote_of_the_branches(labels, branches, tmp_path):
    X, codes, y = _cohort(labels)
    pipeline = [KFold(3), {"branch": [[model] for model in _models(branches)]}, {"merge": "mean"}]
    with _run(pipeline, X, y, tmp_path) as result:
        rows = {(str(row["fold_id"]), row["partition"]): row for row in result.predictions.filter_predictions(load_arrays=True)}
        archive = result.export(tmp_path / "model.n4a")
    for fold, (fit, validation) in enumerate(KFold(3).split(X[:TRAIN])):
        expected = _votes(_models(branches), X, codes, fit, validation)
        assert rows[str(fold), "val"]["scores"]["val"]["accuracy"] == pytest.approx(accuracy_score(codes[validation], expected))
    expected = _votes(_models(branches), X, codes, np.arange(TRAIN), np.arange(TRAIN, 150))
    accuracy = rows["final", "test"]["scores"]["test"]["accuracy"]
    assert accuracy == pytest.approx(accuracy_score(codes[TRAIN:], expected)) == pytest.approx(PUBLISHED_TEST_ACCURACY[branches])
    # SDK 1.10.0 returned means of the labels, such as 5.0 for the classes 3 and 7.
    predicted = nirs4all.predict(model=archive, data=X[TRAIN:]).y_pred
    np.testing.assert_array_equal(np.ravel(predicted), np.array(labels)[expected])


def test_mean_of_two_classes_by_source(tmp_path):
    X, codes, y = _cohort(["no", "yes"])
    dataset = SpectroDataset("sources")
    dataset.add_samples([X[:TRAIN, :3], X[:TRAIN, 3:]], {"partition": "train"})
    dataset.add_samples([X[TRAIN:, :3], X[TRAIN:, 3:]], {"partition": "test"})
    dataset.add_targets(y)
    pipeline = [KFold(3), {"branch": {"by_source": True, "steps": [LogisticRegression()]}}, {"merge": "mean"}]
    with nirs4all.run(pipeline, dataset, verbose=0, save_charts=False, random_state=0, workspace_path=tmp_path / "run") as result:
        archive = result.export(tmp_path / "model.n4a")
    chosen = [LogisticRegression().fit(X[:TRAIN, part], codes[:TRAIN]).predict(X[TRAIN:, part]) for part in (slice(0, 3), slice(3, 6))]
    predicted = nirs4all.predict(model=archive, data=X[TRAIN:]).y_pred
    np.testing.assert_array_equal(np.ravel(predicted), np.array(["no", "yes"])[np.max(chosen, axis=0)])


@pytest.mark.parametrize("labels", [[0, 1, 2], [5, 8, 11], ["barley", "oat", "wheat"]], ids=["codes", "numbers", "text"])
def test_mean_of_three_classes_is_refused_and_a_voting_classifier_runs(labels, tmp_path):
    X, codes, y = _cohort(labels)
    # The rounded mean of the class numbers names classes that no branch chose.
    chosen = np.array([model.fit(X[:TRAIN], codes[:TRAIN]).predict(X[TRAIN:]) for model in _models(3)])
    mean = np.floor(chosen.mean(axis=0) + 0.5)
    assert np.all(chosen != mean, axis=0).sum() == 9

    with pytest.raises(Exception, match="VotingClassifier"):
        _run([KFold(3), {"branch": [[model] for model in _models(3)]}, {"merge": "mean"}], X, y, tmp_path / "mean")
    ensemble = VotingClassifier([(str(index), model) for index, model in enumerate(_models(3))])
    with _run([KFold(3), ensemble], X, y, tmp_path / "vote") as result:
        predicted = nirs4all.predict(model=result.export(tmp_path / "model.n4a"), data=X[TRAIN:]).y_pred
    np.testing.assert_array_equal(np.ravel(predicted), ensemble.fit(X[:TRAIN], y[:TRAIN]).predict(X[TRAIN:]))
