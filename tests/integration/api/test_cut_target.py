"""A classifier on a measured target that y_processing cuts into classes, against scikit-learn."""

from pathlib import Path

import numpy as np
import pytest
from n4m import roles
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import KBinsDiscretizer

import nirs4all
from nirs4all.data import SpectroDataset
from tests._core_reads import lines, numbers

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


def test_recipes_with_other_classes_or_tasks_give_their_results_without_a_common_best_one() -> None:
    def recipe(bins: int) -> list[object]:
        return [{"y_processing": KBinsDiscretizer(bins, encode="ordinal", strategy="quantile")}, FOLDS, {"model": LogisticRegression()}]

    for recipes in ([recipe(2), recipe(3)], [recipe(3), [FOLDS, {"model": Ridge()}]]):
        result = nirs4all.run(recipes, (X, CONTENT), verbose=0, save_artifacts=False, save_charts=False)
        for model, one in zip(result.models, recipes, strict=True):
            alone = nirs4all.run(one, (X, CONTENT), verbose=0, save_artifacts=False, save_charts=False)
            assert model.score() == alone.best.score()
        with pytest.raises(ValueError, match="other classes|different metrics"):
            _ = result.best
        assert any("other classes" in text or "different metrics" in text for text in result.notices)
        assert "best" not in repr(result).lower()


@pytest.mark.parametrize("case", ["fixed cut points", "a bin without rows", "learned without folds"])
def test_archive_returns_the_probability_of_each_bin(tmp_path: Path, case: str) -> None:
    edges = {"fixed cut points": [9.0, 11.0], "a bin without rows": [9.0, 11.0, 50.0]}.get(case)
    cut = roles.RangeDiscretizer(edges=edges) if edges else _learned()
    classes = np.digitize(CONTENT[:90], edges) if edges else _learned().fit_transform(CONTENT[:90, None]).ravel().astype(int)
    model = LogisticRegression().fit(X[:90], classes)
    expected = model.predict_proba(X[90:])

    recipe = [{"y_processing": cut}, *([FOLDS] if edges else []), {"model": LogisticRegression()}]
    with nirs4all.run(recipe, _dataset(), verbose=0, save_charts=False) as result:
        archive = result.export(tmp_path / "model.n4a")
    prediction = nirs4all.predict(str(archive), X[90:])
    np.testing.assert_array_equal(numbers(prediction.predicted), model.predict(X[90:]))
    np.testing.assert_array_equal(numbers(prediction.classes), model.classes_)  # As in scikit-learn, a bin without rows has no column.
    np.testing.assert_allclose(prediction.probabilities, expected, atol=1e-5)


@pytest.mark.parametrize("cut", [_learned(), roles.RangeDiscretizer(edges=[9.0, 11.0])], ids=["learned", "written"])
def test_new_measurements_are_scored_with_the_classes_of_the_training(tmp_path: Path, cut: object) -> None:
    points = _learned().fit(CONTENT[:90, None]).bin_edges_[0][1:-1] if isinstance(cut, KBinsDiscretizer) else [9.0, 11.0]
    with nirs4all.run([{"y_processing": cut}, {"model": LogisticRegression()}], _dataset(), verbose=0, save_charts=False) as result:
        archive = result.export(tmp_path / "model.n4a")
        predictions = [nirs4all.predict(result, X[90:]), nirs4all.predict(archive, X[90:])]
    measured = CONTENT[90:].copy()
    measured[3] = np.nan  # Not measured: no class.
    known = np.arange(30) != 3
    for prediction in predictions:
        classes = np.digitize(CONTENT[90:], points)
        for given in (measured, np.ma.array(CONTENT[90:], mask=~known)):
            scored = prediction.with_measured(given)
            assert [value is not None for value in scored.measured] == known.tolist()
            np.testing.assert_array_equal(numbers(scored.measured[known]), classes[known])
            assert scored.score("accuracy") == pytest.approx(np.mean(numbers(prediction.predicted)[known] == classes[known]))
        with pytest.raises(ValueError, match="7 measured values for 30 predicted rows"):
            prediction.with_measured(CONTENT[:7])
        with pytest.raises(ValueError, match="no measured value is one of"):
            prediction.with_measured(np.c_[CONTENT[90:], CONTENT[90:]])
    plain = nirs4all.run([Ridge()], (X[:90], CONTENT[:90]), verbose=0, save_charts=False)
    np.testing.assert_array_equal(nirs4all.predict(plain, X[90:]).with_measured(measured).measured, measured)


@pytest.mark.parametrize("strategy", ["uniform", "quantile"])
@pytest.mark.parametrize("package", ["n4m", "sklearn"])
def test_the_points_of_a_cut_are_learned_once_before_the_folds(package: str, strategy: str) -> None:
    """Every fold learns the classes of the same points, and the targets of the test rows move none of them."""
    low, high = CONTENT[:90].min(), CONTENT[:90].max()
    edges = low + (high - low) * np.arange(1, 3) / 3 if strategy == "uniform" else np.percentile(CONTENT[:90], [100 / 3, 200 / 3])
    cut = roles.IntegerKBinsDiscretizer(n_bins=3, strategy=strategy, encode="ordinal")
    if package == "sklearn":
        cut = KBinsDiscretizer(3, encode="ordinal", strategy=strategy)
        edges = cut.fit(CONTENT[:90, None]).bin_edges_[0][1:-1]
    result = nirs4all.run([{"y_processing": cut}, FOLDS, {"model": LogisticRegression()}], _dataset(), verbose=0, save_charts=False)
    classes = np.digitize(CONTENT, edges)
    rows = {str(row["fold"]): row for row in lines(result, partition="cv")}
    for fold, (train, held) in enumerate(FOLDS.split(X[:90])):
        model = LogisticRegression().fit(X[train], classes[train])
        np.testing.assert_array_equal(np.ravel(rows[f"fold{fold}"]["measured"]), classes[held])
        np.testing.assert_array_equal(np.ravel(rows[f"fold{fold}"]["predicted"]), model.predict(X[held]))
        np.testing.assert_allclose(rows[f"fold{fold}"]["probabilities"], model.predict_proba(X[held]), atol=1e-5)
    final, = [row for row in lines(result, partition="test") if row["fold"] == "refit"]
    np.testing.assert_array_equal(np.ravel(final["measured"]), classes[90:])
    np.testing.assert_array_equal(np.ravel(final["predicted"]), LogisticRegression().fit(X[:90], classes[:90]).predict(X[90:]))


def test_a_stack_on_a_cut_target_is_the_stack_on_the_classes() -> None:
    stack = [FOLDS, {"branch": [[{"model": GaussianNB()}], [{"model": LogisticRegression()}]]}, {"merge": "predictions"}, {"model": GaussianNB()}]
    cut = nirs4all.run([{"y_processing": roles.RangeDiscretizer(edges=[9.0, 11.0])}, *stack], _dataset(), verbose=0, save_charts=False)
    known = nirs4all.run(stack, (X[:90], np.digitize(CONTENT[:90], [9.0, 11.0])), verbose=0, save_charts=False)
    assert cut.best.score() == pytest.approx(known.best.score(), abs=1e-12)
