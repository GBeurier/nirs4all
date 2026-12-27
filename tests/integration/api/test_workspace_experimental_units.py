"""The scores of a run count each experimental unit once, and its rows keep each scan."""

import numpy as np
import pytest
from nirs4all_core import native_workspace, open_workspace
from nirs4all_io import MultimodalDataset, TensorSource
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.operators.models.multimodal import MultimodalClassifier, MultimodalRegressor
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
    native_workspace(path, "create", project_id="experimental-units")
    with nirs4all.run(_pipeline(), cohort, save_charts=False, verbose=0, random_state=23, workspace_path=path) as result:
        live_selection = result.cv_best_score
        live_refit = result.final

    with open_workspace(path) as workspace:
        run, = workspace.runs()
        run_id = run["run_id"]
        view = workspace.experiment(run_id).view
        assert view["manifest"]["score_links"] == "dag-ml.score-links.v3"
        assert view["manifest"]["independent_units"]["unit_by_sample"] == dict(zip(ids, units, strict=True))
        reports = view["score_set"]["reports"]
        predictions = workspace.query_predictions(run_id)

    heldout_reports = {report["level"]: report for report in reports if report["partition"] == "test" and report["fold_id"] is None}
    assert set(heldout_reports) == {"sample", "group"}
    sample, grouped = heldout_reports["sample"], heldout_reports["group"]
    assert grouped["grouping_key"] == {"kind": "relation_metadata", "key": "independent_unit_id"}
    for report in (sample, grouped):
        assert report["target_names"] == ["a"]
        assert report["target_width"] == 1
    assert (grouped["producer_node"], grouped["producer_port"], grouped["variant_id"]) == (
        sample["producer_node"], sample["producer_port"], sample["variant_id"],
    )
    assert grouped["prediction_id"] != sample["prediction_id"]
    assert sample["row_count"] == len(test) == 10
    test_units = np.unique(units[test])
    assert test_units.tolist() == ["unit.12", "unit.13", "unit.14", "unit.15"]
    assert grouped["row_count"] == len(test_units)
    group_errors = []
    for unit in test_units:
        members = test[units[test] == unit]
        group_errors.append(np.mean(expected[members]) - truth[members[0]])
    sample_rmse = np.sqrt(np.mean(np.square(expected[test] - truth[test])))
    group_rmse = np.sqrt(np.mean(np.square(group_errors)))
    assert sample_rmse - group_rmse > 0.2
    assert sample["metrics"]["rmse"] == pytest.approx(sample_rmse, abs=1e-10)
    assert grouped["metrics"]["rmse"] == pytest.approx(group_rmse, abs=1e-10)

    final_test, = (row for row in predictions if row["partition"] == "test" and row["fold_id"] == "final")
    assert final_test["sample_ids"] == [ids[i] for i in test]
    assert final_test["score_links"]["test"]["report"]["level"] == "sample"
    block = final_test["independent_units"]
    expected_order = list(dict.fromkeys(units[test]))
    assert block["predictions"]["prediction_id"] == grouped["prediction_id"]
    assert block["predictions"]["unit_ids"] == block["y_true"]["unit_ids"] == [
        {"level": "group", "id": unit} for unit in expected_order
    ]
    np.testing.assert_allclose(
        block["predictions"]["values"], [[expected[test[units[test] == unit]].mean()] for unit in expected_order],
        atol=1e-10, rtol=0,
    )
    np.testing.assert_array_equal(block["y_true"]["values"], [[truth[test[units[test] == unit][0]]] for unit in expected_order])
    np.testing.assert_array_equal(final_test["y_true"], truth[test])
    np.testing.assert_allclose(final_test["y_pred"], expected[test], atol=1e-10, rtol=0)
    assert not (path / "store.sqlite").exists()

    average = {r["level"]: r for r in reports if r["partition"] == "validation" and r["fold_id"] == "avg"}
    assert average["group"]["row_count"] == 12
    assert average["sample"]["row_count"] == 30
    # Independently computed from weighted GroupKFold fits on the IO measurements.
    assert average["group"]["metrics"]["rmse"] == pytest.approx(0.8463547925303633, abs=1e-10)
    assert average["sample"]["metrics"]["rmse"] == pytest.approx(0.9761627629466693, abs=1e-10)
    assert live_selection == average["group"]["metrics"]["rmse"] == live_refit["rank_score"]
    # The stored out-of-fold row holds the physical points of both scores.
    oof, = (row for row in predictions if (row["partition"], row["fold_id"]) == ("val", "avg"))
    assert sorted(oof["sample_ids"]) == sorted(ids[i] for i in train)
    assert oof["val_score"] == average["sample"]["metrics"]["rmse"] == pytest.approx(np.sqrt(np.mean(np.subtract(oof["y_true"], oof["y_pred"]) ** 2)), abs=1e-10)
    assert live_selection == pytest.approx(_unit_scores(oof, dict(zip(ids, units, strict=True)))["rmse"], abs=1e-10)
    # Every stored row has its units, averages of the fold models included. The result shows their score.
    assert all("independent_units" in row for row in predictions)
    assert final_test["test_score"] == sample["metrics"]["rmse"]
    assert live_refit["test_score"] == live_refit["scores"]["test"]["rmse"] == grouped["metrics"]["rmse"]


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
    row = {**row, "y_true": np.asarray(row["y_true"]), "y_pred": np.asarray(row["y_pred"])}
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
        assert [result.best_score, result.final_score, best["test_score"]] == pytest.approx([test[metric]] * 3, abs=1e-10)
        for name, value in test.items():
            assert getattr(result, f"best_{name}", value) == pytest.approx(value, abs=1e-10)
        if task_type == "regression":
            assert abs(np.sqrt(np.mean((np.subtract(best["y_true"], best["y_pred"])) ** 2)) - test[metric]) > 0.02
        validation = _unit_scores(result.cv_best, unit_of)[metric]
        assert result.cv_best_score == pytest.approx(validation, abs=1e-10)
        model, = result.models.values()
        assert [model["cv_score"], model["final_score"]] == pytest.approx([validation, test[metric]], abs=1e-10)
        run_id = result.run_id
    with open_workspace(tmp_path) as workspace:
        stored, = workspace.predictions(run_id).filter_predictions(partition="test", fold_id="final")
    assert [stored["val_score"], stored["test_score"]] == pytest.approx([validation, test[metric]], abs=1e-10)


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
    y_true = np.asarray(row["y_true"], dtype=float)
    truth, points = [], []
    for name in np.unique(of_row):
        known = y_true[(of_row == name) & np.isfinite(y_true)]
        if len(known):
            truth.append(known[0])
            points.append(np.asarray(row["y_pred"])[of_row == name].mean())
    assert len(truth) == len(np.unique(of_row)) - 2
    assert score == pytest.approx(np.sqrt(np.mean(np.square(np.subtract(truth, points)))), abs=1e-10)
