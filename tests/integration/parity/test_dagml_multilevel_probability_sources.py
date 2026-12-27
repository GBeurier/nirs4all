"""Mixed prior-meta and historical-base probability sources replay exactly."""

import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

import nirs4all
from nirs4all.operators.models import MetaModel


def _out_of_fold(result, model: str) -> np.ndarray:
    """The validation probabilities of the second class, in the order of the data."""
    (row,) = result.filter(model_name=model, partition="val", fold_id="avg")
    return np.asarray(row["y_proba"], float)[np.argsort(row["sample_indices"]), 1]


@pytest.mark.parity
@pytest.mark.parametrize("first_probability", [False, True])
def test_second_named_meta_reuses_base_probability_columns(
    tmp_path, monkeypatch: pytest.MonkeyPatch, first_probability: bool,
) -> None:
    """A later meta sees prior-meta class-1 and base class-1 probabilities in that order. The first one reads probabilities in both cases."""
    features, targets = make_classification(
        n_samples=60, n_features=6, n_informative=4, n_redundant=0, random_state=19,
    )
    pipeline = [
        StratifiedKFold(3, shuffle=True, random_state=11),
        LogisticRegression(max_iter=300),
        RandomForestClassifier(n_estimators=12, random_state=11),
        {"model": MetaModel(LogisticRegression(max_iter=300),
                            source_models=["LogisticRegression", "RandomForestClassifier"],
                            use_proba=first_probability, name="first")},
        {"model": MetaModel(LogisticRegression(max_iter=300),
                            source_models=["first", "RandomForestClassifier"],
                            use_proba=True, name="second")},
    ]
    native = nirs4all.run(pipeline, (features, targets),
                          refit=True, workspace_path=tmp_path / "native", save_artifacts=True,
                          save_charts=False, verbose=0)
    try:
        path = Path(__file__).with_name("fixtures") / "historical-multilevel-oof.json"
        historical = json.loads(path.read_text(encoding="utf-8"))["classification"][str(first_probability)]
        indices = historical["sample_indices"]
        assert sorted(indices) == list(range(len(targets)))
        np.testing.assert_array_equal(historical["y_true"], np.asarray(targets[indices], dtype=np.float32))
        assert balanced_accuracy_score(historical["y_true"], historical["y_pred"]) == pytest.approx(historical["val_score"])
        assert historical["val_score"] == pytest.approx(0.9166666666666667 if first_probability else 0.8333333333333334)
        assert np.isfinite(native.cv_best_score)
        # Independently check the active nested-CV observations against
        # their outer split and report the score at the same sample grain.
        validation = {str(row["fold_id"]): row for row in native.predictions.filter_predictions(partition="val") if ".inner." not in row["fold_id"]}
        folds = list(StratifiedKFold(3, shuffle=True, random_state=11).split(features, targets))
        assert set(validation) == {"fold0", "fold1", "fold2", "avg", "w_avg"}
        for label, row in validation.items():
            samples = row["sample_indices"]
            expected_ids = folds[int(label.removeprefix("fold"))][1] if label.removeprefix("fold").isdigit() else range(len(targets))
            assert sorted(samples) == sorted(expected_ids)
            assert len(set(row["sample_ids"])) == len(samples)
            truth = np.asarray(row["y_true"]).ravel()
            predicted = np.asarray(row["y_pred"]).ravel()
            np.testing.assert_array_equal(truth, np.asarray(targets[samples], dtype=np.float32))
            assert np.isfinite(predicted).all()
            assert row["val_score"] == pytest.approx(balanced_accuracy_score(truth, predicted), abs=1e-6)
        x = features[:7]
        bases = [LogisticRegression(max_iter=300).fit(features, targets), RandomForestClassifier(n_estimators=12, random_state=11).fit(features, targets)]
        first = LogisticRegression(max_iter=300).fit(
            np.column_stack([_out_of_fold(native, name) for name in ("LogisticRegression", "RandomForestClassifier")]), targets)
        first_new = first.predict_proba(np.column_stack([base.predict_proba(x)[:, 1] for base in bases]))[:, 1]
        second = LogisticRegression(max_iter=300).fit(
            np.column_stack([_out_of_fold(native, name) for name in ("first", "RandomForestClassifier")]), targets)
        expected = second.predict_proba(np.column_stack([first_new, bases[1].predict_proba(x)[:, 1]]))
        archive = native.export(tmp_path / "multi_source_probability.n4a")
        def forbid_fit(*args, **kwargs):
            pytest.fail("explicit archive replay refitted a stacking producer")

        with monkeypatch.context() as no_fit:
            for model in (LogisticRegression, RandomForestClassifier):
                no_fit.setattr(model, "fit", forbid_fit)
            replayed = nirs4all.predict(archive, x)
        np.testing.assert_array_equal(np.ravel(replayed.y_pred), expected.argmax(axis=1))
        np.testing.assert_allclose(replayed.y_proba, expected, rtol=0, atol=1e-6)
    finally:
        native.close()
