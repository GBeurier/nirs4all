"""Public oracle for a sequential classifier followed by a MetaModel."""

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

from nirs4all.operators.models import MetaModel


def test_named_probability_source_metamodel_uses_native_oof():
    import nirs4all

    rng = np.random.default_rng(79)
    features = rng.normal(size=(30, 6))
    targets = (features[:, 0] + features[:, 1] > 0).astype(int)
    pipeline = [
        StratifiedKFold(2, shuffle=True, random_state=42),
        LogisticRegression(max_iter=300),
        {"model": MetaModel(
            model=LogisticRegression(max_iter=300), use_proba=True,
            source_models=["LogisticRegression"],
        )},
    ]
    native = nirs4all.run(
        pipeline, (features, targets), refit=False,
        save_artifacts=False, save_charts=False, verbose=0,
    )
    assert np.isfinite(native.cv_best_score)
    assert native.cv_best["model_name"] == "MetaModel_LogisticRegression"


@pytest.mark.parametrize("source_models", ["all", ["RandomForestClassifier"]])
def test_multiple_probability_sources_feed_native_metamodel(source_models):
    import nirs4all

    rng = np.random.default_rng(79)
    features = rng.normal(size=(40, 6))
    targets = (features[:, 0] + features[:, 1] > 0).astype(int)
    pipeline = [
        StratifiedKFold(2, shuffle=True, random_state=42),
        LogisticRegression(max_iter=300),
        RandomForestClassifier(n_estimators=10, random_state=42),
        {"model": MetaModel(
            model=LogisticRegression(max_iter=300), use_proba=True,
            source_models=source_models,
        )},
    ]
    native = nirs4all.run(
        pipeline, (features, targets), refit=False,
        save_artifacts=False, save_charts=False, verbose=0,
    )
    assert np.isfinite(native.cv_best_score)
    scores = {row["model_name"]: row["val_score"] for row in native.filter(partition="val", fold_id="avg")}
    assert set(scores) == {"LogisticRegression", "RandomForestClassifier", "MetaModel_LogisticRegression"}
    # A stack stands for the models that it reads. It competes with the logistic regression when it does not read it.
    competing = ["MetaModel_LogisticRegression"] + ["LogisticRegression"] * (source_models != "all")
    assert native.cv_best["model_name"] == max(competing, key=scores.__getitem__)


def test_sequential_classification_metamodel_learns_from_the_probabilities():
    import nirs4all

    rng = np.random.default_rng(79)
    features = rng.normal(size=(30, 6))
    targets = (features[:, 0] + features[:, 1] > 0).astype(int)
    pipeline = [
        StratifiedKFold(2, shuffle=True, random_state=42),
        LogisticRegression(max_iter=300),
        {"model": MetaModel(model=LogisticRegression(max_iter=300))},
    ]
    native = nirs4all.run(pipeline, (features, targets), refit=False, save_artifacts=False, save_charts=False, verbose=0)
    # The same stack with scikit-learn. DAG-ML deals the training rows of each class to the two inner folds
    # in turn, in the order of their IDs, which are texts ("0", "1", "10", "2").
    expected = np.empty(30, dtype=int)
    for train, valid in pipeline[0].split(features, targets):
        ordered = sorted(train, key=lambda row: (targets[row], str(row)))
        halves = [np.asarray(ordered[start::2]) for start in (0, 1)]
        levels = {}
        for fit, rows in ((halves[1], halves[0]), (halves[0], halves[1]), (train, valid)):
            base = LogisticRegression(max_iter=300).fit(features[fit], targets[fit])
            levels.update(zip(rows, base.predict_proba(features[rows])[:, 1], strict=True))
        meta = LogisticRegression(max_iter=300).fit([[levels[row]] for row in train], targets[train])
        expected[valid] = meta.predict([[levels[row]] for row in valid])
    row, = [row for row in native.predictions.filter_predictions(partition="val", fold_id="avg") if row["model_name"].startswith("MetaModel")]
    np.testing.assert_array_equal(np.ravel(row["y_pred"]), expected[row["sample_indices"]])
    assert row["val_score"] == pytest.approx(balanced_accuracy_score(targets, expected), abs=1e-12)
