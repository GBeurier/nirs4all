"""A classifier on a measured target that y_processing cuts into classes, against scikit-learn."""

from pathlib import Path

import numpy as np
import pytest
from n4m import roles
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import KBinsDiscretizer

import nirs4all
from nirs4all.data import SpectroDataset

RNG = np.random.default_rng(3)
CONTENT = RNG.normal(10, 2, 120)
X = RNG.normal(size=(120, 6))
X[:, 0] += CONTENT - 10
FOLDS = KFold(4, shuffle=True, random_state=0)


def _dataset() -> SpectroDataset:
    data = SpectroDataset("content")
    for partition, rows in (("train", slice(0, 90)), ("test", slice(90, 120))):
        data.add_samples(X[rows], {"partition": partition})
        data.add_targets(CONTENT[rows])
    return data


def _learned() -> KBinsDiscretizer:
    return KBinsDiscretizer(3, encode="ordinal", strategy="quantile")


@pytest.mark.parametrize("case", ["fixed cut points", "a bin without rows", "learned without folds"])
def test_archive_returns_the_probability_of_each_bin(tmp_path: Path, case: str) -> None:
    edges = {"fixed cut points": [9.0, 11.0], "a bin without rows": [9.0, 11.0, 50.0]}.get(case)
    cut = roles.RangeDiscretizer(edges=edges) if edges else _learned()
    classes = np.digitize(CONTENT[:90], edges) if edges else _learned().fit_transform(CONTENT[:90, None]).ravel().astype(int)
    model = LogisticRegression().fit(X[:90], classes)
    expected = np.zeros((30, len(edges) + 1 if edges else 3))
    expected[:, model.classes_] = model.predict_proba(X[90:])

    recipe = [{"y_processing": cut}, *([FOLDS] if edges else []), {"model": LogisticRegression()}]
    with nirs4all.run(recipe, _dataset(), verbose=0, save_charts=False) as result:
        archive = result.export(tmp_path / "model.n4a")
    prediction = nirs4all.predict(str(archive), X[90:])
    np.testing.assert_array_equal(np.ravel(prediction.y_pred), model.predict(X[90:]))
    assert prediction.class_names == list(range(expected.shape[1]))
    np.testing.assert_allclose(prediction.y_proba, expected, atol=1e-5)


def test_bins_learned_in_each_fold_say_that_they_have_no_probabilities(tmp_path: Path) -> None:
    message = "No class probabilities: the run learned its bins in each fold"
    with pytest.warns(UserWarning, match=message):
        result = nirs4all.run([{"y_processing": _learned()}, FOLDS, {"model": LogisticRegression()}], _dataset(), verbose=0, save_charts=False)
    with result:
        archive = result.export(tmp_path / "model.n4a")
    with pytest.warns(UserWarning, match=message):
        prediction = nirs4all.predict(str(archive), X[90:])
    assert prediction.y_proba is None
    classes = _learned().fit_transform(CONTENT[:90, None]).ravel()
    np.testing.assert_array_equal(np.ravel(prediction.y_pred), LogisticRegression().fit(X[:90], classes).predict(X[90:]))


def test_stack_on_a_cut_target_names_the_cut_target() -> None:
    """1.10.0 refused this stack too, as a "richer stacking shape"."""
    stack = [{"branch": [[{"model": GaussianNB()}], [{"model": LogisticRegression()}]]}, {"merge": "predictions"}, {"model": GaussianNB()}]
    with pytest.raises(Exception, match="a stack cannot learn a target that y_processing cuts into classes"):
        nirs4all.run([{"y_processing": roles.RangeDiscretizer(edges=[9.0, 11.0])}, FOLDS, *stack], _dataset(), verbose=0, save_charts=False)
