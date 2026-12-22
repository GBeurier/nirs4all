"""A missing fold-local class keeps its training-vocabulary probability column."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsClassifier

import nirs4all
from nirs4all.data import SpectroDataset
from nirs4all.workspace.store import WorkspaceStore


@pytest.mark.sklearn
@pytest.mark.parametrize("test_labels", [(0, 1), (2, 0)], ids=["test-truth", "perturbed-test-truth"])
def test_fixed_training_vocabulary_survives_grouped_classifier_folds(tmp_path: Path, test_labels: tuple[int, int]) -> None:
    rng = np.random.default_rng(216)
    groups = np.repeat(np.arange(8), 3)
    y = np.repeat([0, 1, 0, 2, 0, 2, *test_labels], 3)
    x = rng.normal(size=(len(y), 4)).astype(np.float32)
    train_count = 18
    test = np.arange(train_count, len(y))
    classes = np.unique(y[:train_count])
    np.testing.assert_array_equal(classes, [0, 1, 2])

    dataset = SpectroDataset("fold-class-axis")
    dataset.add_samples(x[:train_count], {"partition": "train"})
    dataset.add_samples(x[test], {"partition": "test"})
    dataset.add_targets(y)
    dataset.add_metadata(groups[:, None], headers=["specimen"])
    dataset.set_repetition("specimen")
    dataset.set_aggregate("specimen")
    dataset.set_aggregate_method("vote")
    dataset.set_task_type("classification")

    expected = {}
    test_probabilities, fold_weights = [], []
    oof = {}
    for fold, (fit_groups, val_groups) in enumerate(KFold(3).split(np.arange(6))):
        fit = np.flatnonzero(np.isin(groups, fit_groups))
        val = np.flatnonzero(np.isin(groups, val_groups))
        estimator = KNeighborsClassifier(3).fit(x[fit], y[fit])
        np.testing.assert_array_equal(estimator.classes_, [0, 2] if fold == 0 else classes)
        columns = np.searchsorted(classes, estimator.classes_)
        for role, indices in (("train", fit), ("val", val), ("test", test)):
            values = np.zeros((len(indices), len(classes)), dtype=np.float64)
            values[:, columns] = estimator.predict_proba(x[indices])
            labels = estimator.predict(x[indices])
            expected[str(fold), role] = {
                sample: (label, distribution)
                for sample, label, distribution in zip(indices, labels, values, strict=True)
            }
            if role == "val":
                oof.update(expected[str(fold), role])
                fold_weights.append(balanced_accuracy_score(y[val], labels))
            elif role == "test":
                test_probabilities.append(values)

    project = tmp_path / "workspace"
    with nirs4all.run(
        [KFold(3), KNeighborsClassifier(3)], dataset, workspace_path=project, engine="dag-ml",
        save_artifacts=False, save_charts=False, verbose=0,
    ) as result:
        (run,) = result.per_dataset.values()
        rows = {(str(row["fold_id"]), row["partition"]): row for row in result.predictions.to_dicts(load_arrays=True)}

    for scope, reference in expected.items():
        row = rows[scope]
        indices = row["sample_indices"]
        assert set(indices) == reference.keys()
        assert row["result_metadata"]["class_labels"] == classes.tolist()
        np.testing.assert_array_equal(row["y_true"], y[indices])
        np.testing.assert_array_equal(row["y_pred"], [reference[i][0] for i in indices])
        np.testing.assert_array_equal(row["y_proba"], [reference[i][1] for i in indices])

    for label in ("avg", "w_avg"):
        validation = rows[label, "val"]
        indices = validation["sample_indices"]
        assert set(indices) == oof.keys() == set(range(train_count))
        np.testing.assert_array_equal(validation["y_pred"], [oof[i][0] for i in indices])
        np.testing.assert_array_equal(validation["y_proba"], [oof[i][1] for i in indices])
        np.testing.assert_array_equal(validation["metadata"]["specimen"], groups[indices])
        labels = [oof[i][0] for i in indices]
        assert validation["val_score"] == pytest.approx(balanced_accuracy_score(y[indices], labels), abs=1e-14)
        # The public per-specimen presentation aggregates distributions. It
        # reports a different grain from selection on the OOF hard labels.
        group_probabilities = np.asarray([
            np.mean([oof[i][1] for i in np.flatnonzero(groups == g)], axis=0)
            for g in range(6)
        ])
        grouped = rows[f"{label}_agg", "val"]
        assert grouped["result_metadata"]["aggregate_evidence"]["source_prediction_id"] == validation["id"]
        np.testing.assert_allclose(grouped["y_proba"], group_probabilities, atol=1e-14, rtol=0)
        np.testing.assert_array_equal(grouped["y_pred"], classes[group_probabilities.argmax(axis=1)])

        probabilities = np.asarray(test_probabilities)
        weights = None if label == "avg" else probabilities.max(axis=2) * np.asarray(fold_weights)[:, None]
        if weights is None:
            average = probabilities.mean(axis=0)
        else:
            assert np.all(weights.sum(axis=0) > 0)
            average = (probabilities * weights[:, :, None]).sum(axis=0) / weights.sum(axis=0)[:, None]
        held = rows[label, "test"]
        order = {index: position for position, index in enumerate(test)}
        assert set(held["sample_indices"]) == order.keys()
        average = average[[order[index] for index in held["sample_indices"]]]
        np.testing.assert_allclose(held["y_proba"], average, rtol=0, atol=1e-14)
        np.testing.assert_allclose(held["y_proba"].sum(axis=1), 1.0, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(held["y_pred"], classes[average.argmax(axis=1)])

    checked_scopes = set(expected) | {(label, role) for label in ("avg", "w_avg") for role in ("val", "test")}
    with patch("joblib.load", side_effect=AssertionError("reading measurements hydrated a fitted predictor")):
        with WorkspaceStore.open_readonly(project) as store:
            store.check_identity(run["workspace_id"], run["workspace_revision"])
            records = {(str(row["fold_id"]), row["partition"]): row for row in store.iter_prediction_records(run_id=run["run_id"])}
        assert checked_scopes <= records.keys()
        for scope in checked_scopes:
            row, record = rows[scope], records[scope]
            assert record["prediction_id"] == row["id"]
            assert record["sample_ids"] == row["metadata"]["physical_sample_id"]
            assert len(set(record["sample_ids"])) == len(record["sample_ids"])
            assert record["result_metadata"]["class_labels"] == classes.tolist()
            assert record["scores"] == row["scores"]
            for field in ("sample_indices", "y_true", "y_pred", "y_proba"):
                np.testing.assert_array_equal(np.asarray(record[field]).reshape(np.shape(row[field])), row[field])


@pytest.mark.sklearn
@pytest.mark.parametrize("retain", [False, True])
def test_unseen_test_labels_are_measurements_only(tmp_path: Path, retain: bool) -> None:
    from sklearn.metrics import accuracy_score, f1_score

    from nirs4all.core.metrics import prediction_scores

    x = np.random.default_rng(128).normal(size=(30, 5)).astype(np.float32)
    train = np.tile([11, 13, 16], 8)
    test = np.array([17, 13, 11, 7, 17, 16])
    dataset = SpectroDataset("test-only-labels")
    dataset.add_samples(x[:24], {"partition": "train"})
    dataset.add_targets(train)
    dataset.add_samples(x[24:], {"partition": "test"})
    dataset.add_targets(test)
    dataset.set_task_type("classification")
    project = tmp_path / "workspace"
    expected = KNeighborsClassifier(3).fit(x[:24], train)
    decision = expected.predict(x[24:])
    with nirs4all.run(
        [KFold(3), KNeighborsClassifier(3)], dataset, workspace_path=project, engine="dag-ml",
        save_artifacts=retain, save_charts=False, verbose=0,
    ) as result:
        (run,) = result.per_dataset.values()
        (row,) = result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)
        np.testing.assert_array_equal(row["y_true"], [3, 1, 0, 4, 3, 2])
        np.testing.assert_array_equal(expected.classes_[np.asarray(row["y_pred"], dtype=int)], decision)
        np.testing.assert_array_equal(row["y_proba"], expected.predict_proba(x[24:]))
        scores = prediction_scores(row["y_true"], row["y_pred"], ["accuracy", "balanced_accuracy", "f1", "roc_auc"],
                                   probabilities=row["y_proba"], class_labels=[0, 1, 2], multiclass=True)
        assert scores["roc_auc"] is None
        for key, value in {
            "accuracy": accuracy_score(test, decision),
            "balanced_accuracy": balanced_accuracy_score(test, decision),
            "f1": f1_score(test, decision, average="weighted"),
        }.items():
            assert row["scores"]["test"][key] == pytest.approx(value, rel=0, abs=1e-14)
            assert scores[key] == pytest.approx(value, rel=0, abs=1e-14)
    with WorkspaceStore.open_readonly(project) as store:
        records = list(store.iter_prediction_records(run_id=run["run_id"]))
    (test_row,) = [item for item in records if item["partition"] == "test" and item["fold_id"] == "final"]
    axis = test_row["result_metadata"]["dagml_projection"]["classification_axis"]
    assert axis["schema_version"] == 2
    assert axis["label_names"] == ["11", "13", "16"]
    assert axis["held_out_label_names"] == ["17", "7"]
    assert axis["class_labels"] == [0, 1, 2]
    np.testing.assert_array_equal(np.asarray(test_row["y_true"]).ravel(), row["y_true"])
    np.testing.assert_array_equal(np.asarray(test_row["y_proba"]).reshape(6, 3), row["y_proba"])
    assert all(np.max(item["y_pred"]) < 3 for item in records)
