"""The scores of a run count each experimental unit once, and its rows keep each scan."""

import numpy as np
import pytest
from nirs4all_io import MultimodalDataset, TensorSource
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all import open_workspace
from nirs4all.operators.models.multimodal import MultimodalClassifier, MultimodalRegressor
from tests._core_reads import lines
from tests.integration.api.test_multimodal_experimental_units import _cohort, _pipeline, _weight_oracle


def test_workspace_retains_experimental_unit_scores_and_physical_sample_rows(tmp_path):
    cohort = _cohort()
    ids = list(cohort.sample_ids)
    units = np.asarray(cohort.independent_unit_ids)
    train = np.flatnonzero(np.asarray(cohort.partitions) == "train")
    test = np.flatnonzero(np.asarray(cohort.partitions) == "test")
    truth = np.asarray(cohort.y).ravel()
    train_weights = _weight_oracle(cohort, [ids[i] for i in train])
    sources = cohort.source_values(source_names=["nir", "metadata"])
    features = np.hstack([StandardScaler().fit(x[train], sample_weight=train_weights).transform(x) for x in sources])
    expected = Ridge(alpha=0.4).fit(features[train], truth[train], sample_weight=train_weights).predict(features)

    path = tmp_path / "workspace"
    nirs4all.create_workspace(path, name="experimental-units").close()
    with nirs4all.run(_pipeline(), cohort, save_charts=False, verbose=0, random_state=23, workspace_path=path) as result:
        live = result.best.score(), result.best.score("test.rmse")

    with open_workspace(path) as workspace:
        model = workspace.results().best
        by_unit = {(row["partition"], row["fold"]): row["score"] for row in lines(workspace.results())}
        predictions = lines(workspace.results().models.score_on("scan"))
        scans = {(row["partition"], row["fold"]): row["score"] for row in predictions}
        grouped = model.average_scans().predictions("test")

    final_test, = (row for row in predictions if row["partition"] == "test" and row["fold"] == "refit")
    assert list(final_test["sample_ids"]) == [ids[i] for i in test] and len(test) == 10
    assert list(final_test["rows"].sample_ids) == units[test].tolist()
    test_units = np.unique(units[test])
    assert test_units.tolist() == ["unit.12", "unit.13", "unit.14", "unit.15"]
    assert len(grouped) == len(test_units)
    group_errors = []
    for unit in test_units:
        members = test[units[test] == unit]
        group_errors.append(np.mean(expected[members]) - truth[members[0]])
    sample_rmse = np.sqrt(np.mean(np.square(expected[test] - truth[test])))
    group_rmse = np.sqrt(np.mean(np.square(group_errors)))
    assert sample_rmse - group_rmse > 0.2
    assert scans["test", "refit"] == pytest.approx(sample_rmse, abs=1e-10)
    assert by_unit["test", "refit"] == pytest.approx(group_rmse, abs=1e-10)

    expected_order = list(dict.fromkeys(units[test]))
    assert list(grouped.sample_ids) == expected_order
    np.testing.assert_allclose(grouped.predicted, [expected[test[units[test] == unit]].mean() for unit in expected_order], atol=1e-10, rtol=0)
    np.testing.assert_array_equal(grouped.measured, [truth[test[units[test] == unit][0]] for unit in expected_order])
    np.testing.assert_array_equal(final_test["measured"], truth[test])
    np.testing.assert_allclose(final_test["predicted"], expected[test], atol=1e-10, rtol=0)
    assert not (path / "store.sqlite").exists()

    # The stored out-of-fold rows hold the physical points of both scores.
    oof, = (row for row in predictions if (row["partition"], row["fold"]) == ("cv", "folds"))
    # Independently computed from weighted GroupKFold fits on the IO measurements.
    assert by_unit["cv", "folds"] == pytest.approx(0.8463547925303633, abs=1e-10)
    assert scans["cv", "folds"] == pytest.approx(0.9761627629466693, abs=1e-10)
    assert sorted(oof["sample_ids"]) == sorted(ids[i] for i in train)
    assert len(oof["sample_ids"]) == 30
    assert scans["cv", "folds"] == pytest.approx(np.sqrt(np.mean(np.subtract(oof["measured"], oof["predicted"]) ** 2)), abs=1e-10)
    assert by_unit["cv", "folds"] == pytest.approx(_unit_scores(oof, dict(zip(ids, units, strict=True)))["rmse"], abs=1e-10)
    assert live == (by_unit["cv", "folds"], by_unit["test", "refit"]) == (model.score(), model.score("test.rmse"))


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
    truth = np.asarray([row["measured"][units == name][0] for name in names])
    if row["model"].task == "regression":
        points = np.asarray([row["predicted"][units == name].mean() for name in names])
        squares = np.sum((truth - points) ** 2)
        return {"rmse": np.sqrt(squares / len(names)), "r2": 1 - squares / np.sum((truth - truth.mean()) ** 2)}
    points = []
    for name in names:
        labels, votes = np.unique(row["predicted"][units == name], return_counts=True)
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
        best, scans = result.best, result.models.score_on("scan")
        (final,), (held_out,) = lines(scans, partition="test", fold="refit"), lines(scans, partition="cv", fold="folds")
        assert len(final["predicted"]) == list(cohort.partitions).count("test")
        test, validation = _unit_scores(final, unit_of), _unit_scores(held_out, unit_of)[metric]
        assert best.score(partition="test") == pytest.approx(test[metric], abs=1e-10)
        for name, value in test.items():
            assert best.score(f"test.{name}") == pytest.approx(value, abs=1e-10)
        if task_type == "regression":
            assert abs(np.sqrt(np.mean(np.subtract(final["measured"], final["predicted"]) ** 2)) - test[metric]) > 0.02
        assert best.score() == pytest.approx(validation, abs=1e-10)
    with open_workspace(tmp_path) as workspace:
        stored = workspace.results(run=best.run).best
        assert [stored.score(), stored.score(partition="test")] == pytest.approx([validation, test[metric]], abs=1e-10)


def test_without_a_test_set_only_the_validation_has_a_unit_score(tmp_path):
    cohort = _shuffled_cohort("regression", first_test_unit=36)
    unit_of = dict(zip(cohort.sample_ids, cohort.independent_unit_ids, strict=True))
    with nirs4all.run(
        [GroupKFold(3), {"model": MultimodalRegressor({"nir": StandardScaler()}, Ridge())}], cohort,
        save_charts=False, verbose=0, random_state=1, workspace_path=tmp_path,
    ) as result:
        held_out, = lines(result.models.score_on("scan"), partition="cv", fold="folds")
        assert result.best.score() == pytest.approx(_unit_scores(held_out, unit_of)["rmse"], abs=1e-10)
        assert np.isnan([result.best.score(partition="test"), result.best.score("test.rmse"), result.best.score("test.r2")]).all()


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
        found, score = result.best.score_on("scan").predictions("test"), result.best.score(partition="test")
    of_row = np.asarray([dict(zip(cohort.sample_ids, units, strict=True))[key] for key in found.scan_ids])
    y_true = np.asarray(found.measured, dtype=float)
    truth, points = [], []
    for name in np.unique(of_row):
        known = y_true[(of_row == name) & np.isfinite(y_true)]
        if len(known):
            truth.append(known[0])
            points.append(found.predicted[of_row == name].mean())
    assert len(truth) == len(np.unique(of_row)) - 2
    assert score == pytest.approx(np.sqrt(np.mean(np.square(np.subtract(truth, points)))), abs=1e-10)
