"""The scores of a run count each experimental unit once, and its rows keep each scan."""

import numpy as np
import pytest
from nirs4all_io import MultimodalDataset, TensorSource
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.operators.models.multimodal import MultimodalClassifier, MultimodalRegressor


def _shuffled_cohort(task_type: str, *, first_test_unit: int = 24) -> MultimodalDataset:
    """Units of one to four scans in random row order; units 24 and 35 have one scan."""
    rng = np.random.default_rng(71)
    counts = rng.integers(1, 5, size=36)
    counts[[24, 35]] = 1
    order = rng.permutation(counts.sum())
    unit = np.repeat(np.arange(36), counts)[order]
    signal = rng.normal(size=(36, 5))
    score = signal @ [1.0, -2.0, 0.5, 0.0, 3.0]
    y = score if task_type == "regression" else np.asarray(["low", "mid", "high"])[np.digitize(score, [-1.5, 1.5])]
    ids = [f"scan.{index:03d}" for index in range(len(unit))]
    names = [f"unit.{value:02d}" for value in unit]
    return MultimodalDataset(
        {"nir": TensorSource(signal[unit] + rng.normal(scale=0.9, size=(len(unit), 5)), ids, representation_id="tabular_numeric")},
        sample_ids=ids, y=y[unit], task_type=task_type, target_names=["y"], groups=names,
        partitions=["test" if value >= first_test_unit else "train" for value in unit], independent_unit_ids=names, repetition_ids=ids,
    )


def _unit_scores(row: dict, unit_of: dict[str, str]) -> dict[str, float]:
    """Score one point per unit with NumPy only: the mean, or the vote where the first label wins a tie."""
    units = np.asarray([unit_of[key] for key in row["sample_ids"]])
    names = np.unique(units)
    truth = np.asarray([row["y_true"][units == name][0] for name in names])
    if row["task_type"] == "regression":
        points = np.asarray([row["y_pred"][units == name].mean() for name in names])
        squares = np.sum((truth - points) ** 2)
        return {"rmse": np.sqrt(squares / len(names)), "r2": 1 - squares / np.sum((truth - truth.mean()) ** 2)}
    points = []
    for name in names:
        labels, votes = np.unique(row["y_pred"][units == name], return_counts=True)
        points.append(labels[np.argmax(votes)])
    hits = truth == np.asarray(points)
    return {"accuracy": hits.mean(), "balanced_accuracy": np.mean([hits[truth == label].mean() for label in np.unique(truth)])}


@pytest.mark.parametrize("task_type", ["regression", "classification"])
def test_validation_and_test_scores_count_each_unit_once(tmp_path, task_type):
    cohort = _shuffled_cohort(task_type)
    unit_of = dict(zip(cohort.sample_ids, cohort.independent_unit_ids, strict=True))
    model = (MultimodalRegressor({"nir": StandardScaler()}, Ridge()) if task_type == "regression"
             else MultimodalClassifier({"nir": StandardScaler()}, LogisticRegression()))
    metric = "rmse" if task_type == "regression" else "balanced_accuracy"
    with nirs4all.run([GroupKFold(3), {"model": model}], cohort, save_charts=False, verbose=0, random_state=1, workspace_path=tmp_path) as result:
        best = result.best
        assert (best["partition"], len(best["y_pred"])) == ("test", list(cohort.partitions).count("test"))
        test = _unit_scores(best, unit_of)
        assert [result.best_score, result.final_score] == pytest.approx([test[metric]] * 2, abs=1e-10)
        for name, value in test.items():
            assert getattr(result, f"best_{name}", value) == pytest.approx(value, abs=1e-10)
        # The row describes its own arrays: one point for each scan.
        if task_type == "regression":
            assert best["test_score"] == pytest.approx(np.sqrt(np.mean((best["y_true"] - best["y_pred"]) ** 2)), abs=1e-10)
        assert abs(best["test_score"] - test[metric]) > 0.02
        assert result.cv_best_score == pytest.approx(_unit_scores(result.cv_best, unit_of)[metric], abs=1e-10)


def test_without_a_test_set_only_the_validation_has_a_unit_score(tmp_path):
    cohort = _shuffled_cohort("regression", first_test_unit=36)
    unit_of = dict(zip(cohort.sample_ids, cohort.independent_unit_ids, strict=True))
    with nirs4all.run(
        [GroupKFold(3), {"model": MultimodalRegressor({"nir": StandardScaler()}, Ridge())}], cohort,
        save_charts=False, verbose=0, random_state=1, workspace_path=tmp_path,
    ) as result:
        assert result.cv_best_score == pytest.approx(_unit_scores(result.cv_best, unit_of)["rmse"], abs=1e-10)
        assert np.isnan([result.best_score, result.best_rmse, result.best_r2]).all()
        assert np.isnan(result.final_score)


def test_a_test_unit_without_truth_is_left_out_of_the_unit_score(tmp_path):
    cohort = _shuffled_cohort("regression")
    units = np.asarray(cohort.independent_unit_ids)
    observed = ~np.isin(units, ["unit.25", "unit.35"])
    observed[np.flatnonzero(units == "unit.26")[0]] = False
    hidden = MultimodalDataset(
        cohort.sources, sample_ids=cohort.sample_ids, y=np.where(observed, cohort.y, 0.0), target_mask=observed,
        task_type="regression", target_names=["y"], groups=cohort.groups, partitions=cohort.partitions,
        independent_unit_ids=cohort.independent_unit_ids, repetition_ids=cohort.repetition_ids,
    )
    with nirs4all.run(
        [GroupKFold(3), {"model": MultimodalRegressor({"nir": StandardScaler()}, Ridge())}], hidden,
        save_charts=False, verbose=0, random_state=1, workspace_path=tmp_path,
    ) as result:
        row, score = result.best, result.best_score
    of_row = np.asarray([dict(zip(cohort.sample_ids, units, strict=True))[key] for key in row["sample_ids"]])
    truth, points = [], []
    for name in np.unique(of_row):
        known = row["y_true"][(of_row == name) & np.isfinite(row["y_true"])]
        if len(known):
            truth.append(known[0])
            points.append(row["y_pred"][of_row == name].mean())
    assert len(truth) == len(np.unique(of_row)) - 2
    assert score == pytest.approx(np.sqrt(np.mean(np.square(np.subtract(truth, points)))), abs=1e-10)
