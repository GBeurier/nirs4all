"""Public CV training-prediction parity, including fold-model ensembles."""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.datasets import make_classification, make_regression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, RepeatedKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

import nirs4all
from nirs4all.data import SpectroDataset
from tests._core_reads import lines

from ._reference import reference_lines


def test_cv_train_predictions_match_legacy_fold_and_ensemble_surface(cv_training_reference):
    x, y = make_regression(n_samples=36, n_features=6, noise=0.1, random_state=42)
    pipeline = [KFold(3, shuffle=True, random_state=42), {"model": Ridge(alpha=1)}]
    common = {"refit": False, "save_artifacts": False, "save_charts": False, "verbose": 0}
    reference = cv_training_reference["regression"]
    native = nirs4all.run(pipeline, (x, y), **common)
    try:
        assert native.best.score() == pytest.approx(reference["cv_best_score"], abs=1e-5)

        def rows(result):
            return {(row["fold"], row["partition"]): row for row in lines(result)}

        expected = {(row["fold"], row["partition"]): row for row in reference_lines(reference["rows"])}
        # A held-out row has one prediction, so weights of the folds change nothing there.
        del expected["weighted_average", "cv"]
        actual = rows(native)
        assert actual.keys() == expected.keys()
        for key in expected:
            left, right = expected[key], actual[key]
            assert set(left["positions"]) == set(right["positions"])
            left_by_id = dict(zip(left["positions"], np.asarray(left["predicted"]).reshape(-1), strict=True))
            right_by_id = dict(zip(right["positions"], np.asarray(right["predicted"]).reshape(-1), strict=True))
            assert np.asarray([right_by_id[index] for index in left_by_id]) == pytest.approx(
                np.asarray(list(left_by_id.values())), abs=1e-5, rel=1e-7
            )
            assert right["score"] == pytest.approx(left["score"], abs=1e-5)
        assert {key for key in actual if key[1] == "train"} == {
            ("fold0", "train"), ("fold1", "train"), ("fold2", "train"), ("average", "train"), ("weighted_average", "train")
        }
    finally:
        native.close()


def test_cv_classification_train_ensemble_uses_class_votes(cv_training_reference):
    x, y = make_classification(n_samples=36, n_features=6, n_informative=3, n_redundant=0, random_state=42)
    pipeline = [StratifiedKFold(3, shuffle=True, random_state=42), {"model": LogisticRegression(max_iter=200)}]
    common = {"refit": False, "save_artifacts": False, "save_charts": False, "verbose": 0}
    reference = cv_training_reference["classification"]
    native = nirs4all.run(pipeline, (x, y), **common)
    try:
        assert native.best.score() == pytest.approx(reference["cv_best_score"])
        for name, fold in (("avg", "average"), ("w_avg", "weighted_average")):
            (actual,), expected = lines(native, partition="train", fold=fold), reference["rows"][name]
            expected_labels = dict(zip(expected["sample_indices"], np.asarray(expected["y_pred"]).ravel(), strict=True))
            actual_labels = dict(zip(actual["positions"], np.asarray(actual["predicted"]).ravel(), strict=True))
            assert actual_labels == expected_labels
            assert set(actual_labels.values()) <= {0.0, 1.0}
    finally:
        native.close()


@pytest.mark.parametrize("folds", [KFold(3), RepeatedKFold(n_splits=3, n_repeats=2, random_state=0)], ids=["folds", "repeated"])
@pytest.mark.parametrize(("base", "other"), [(PLSRegression(1), Ridge()), (KNeighborsClassifier(5), LogisticRegression())], ids=["regression", "classification"])
def test_the_training_average_of_a_base_model_holds_only_the_folds_of_the_run(base, other, folds):
    """A stack also fits its base models on folds inside each training part."""
    rng = np.random.default_rng(0)
    blocks = [rng.normal(size=(60, 12)) + 3, rng.normal(size=(60, 7))]
    y = blocks[0][:, 0] * 2 + rng.normal(size=60)
    if classes := hasattr(base, "predict_proba"):
        y = (y > 6).astype(int)
    dataset = SpectroDataset("blocks")
    dataset.add_samples(blocks, {"partition": "train"})
    dataset.add_targets(y)
    stack = [{"branch": {"by_source": True, "steps": {"source_0": [base], "source_1": [other]}}}, {"merge": "predictions"}, other]
    with nirs4all.run([folds, *stack], dataset, verbose=0, save_artifacts=False, save_charts=False) as result:
        rows = {row["fold"]: row for row in lines(result, partition="train") if type(base).__name__ in row["name"]}

    x = blocks[0]
    models = [(clone(base).fit(x[train], y[train]), validation) for train, validation in folds.split(x)]
    predictions = np.array([model.predict_proba(x)[:, 1] if classes else np.ravel(model.predict(x)) for model, _ in models])
    weights = {"average": np.ones(len(models))}
    if not classes:
        weights["weighted_average"] = [1 / np.sqrt(np.mean((np.ravel(model.predict(x[validation])) - y[validation]) ** 2)) for model, validation in models]
    for fold, weight in weights.items():
        expected = np.average(predictions, axis=0, weights=weight)[np.ravel(rows[fold]["positions"]).astype(int)]
        if classes:
            np.testing.assert_allclose(np.asarray(rows[fold]["probabilities"])[:, 1], expected, atol=1e-6)
            expected = expected > 0.5
        np.testing.assert_allclose(np.ravel(rows[fold]["predicted"]), expected, atol=1e-4)
