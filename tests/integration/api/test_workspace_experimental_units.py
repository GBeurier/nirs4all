"""Native workspace reports preserve both sample and experimental-unit measurements."""

from contextlib import nullcontext

import numpy as np
import pytest
from nirs4all_core import native_workspace, open_workspace
from nirs4all_io import MultimodalDataset, TensorSource
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data.predictions import Predictions
from nirs4all.operators.models.multimodal import MultimodalClassifier, MultimodalRegressor
from nirs4all.pipeline.dagml.full_train import NoSplitEvaluationWarning
from nirs4all.workspace.store import WorkspaceStore
from tests.integration.api.test_multimodal_experimental_units import _cohort, _pipeline, _weight_oracle


@pytest.mark.parametrize("with_cv", [True, False], ids=["group-cv", "full-train"])
def test_workspace_retains_experimental_unit_scores_and_physical_sample_rows(tmp_path, with_cv):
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
    no_split = nullcontext() if with_cv else pytest.warns(NoSplitEvaluationWarning, match="no cross-validation")
    with no_split, nirs4all.run(
        _pipeline(split=with_cv), cohort, engine="dag-ml", refit=True, save_artifacts=True,
        save_charts=False, verbose=0, random_state=23, workspace_path=path,
    ) as result:
        live_selection = result.cv_best_score
        live_refit = result.best_final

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

    with WorkspaceStore.open_readonly(path) as store:
        summary, = store.query_chain_summaries(metric="rmse").to_dicts()
    assert summary["selection_level"] == "group"
    assert summary["final_test_score"] == pytest.approx(sample_rmse, abs=1e-10)
    if with_cv:
        assert len(predictions) == 17
        assert sum("independent_units" in row for row in predictions) == 13
        average = {r["level"]: r for r in reports if r["partition"] == "validation" and r["fold_id"] == "avg"}
        assert average["group"]["row_count"] == 12
        assert average["sample"]["row_count"] == 30
        group_oof = average["group"]["metrics"]["rmse"]
        # Independently computed from weighted GroupKFold fits on the IO measurements.
        assert group_oof == pytest.approx(0.8463547925303633, abs=1e-10)
        assert average["sample"]["metrics"]["rmse"] == pytest.approx(0.9761627629466693, abs=1e-10)
        assert average["sample"]["metrics"]["rmse"] - group_oof > 0.12
        assert summary["selection_basis"] == "oof"
        assert summary["selection_val_score"] == pytest.approx(group_oof, abs=1e-10)
        assert live_selection == group_oof == live_refit["rank_score"]
        loaded = Predictions.from_workspace(path)
        for scope, fold in (("folds", "avg"), ("refit", "final")):
            best, = loaded.top(1, score_scope=scope, fold_id=fold)
            assert best["rank_score"] == group_oof
            assert best["selection_level"] == "group"
            assert best["val_score"] == average["sample"]["metrics"]["rmse"]
        physical_oof, = (row for row in view["predictions"] if (row["partition"], row["fold_id"]) == ("val", "avg"))
        with WorkspaceStore.open_readonly(path) as store:
            row, = store.query_aggregated_predictions(run_id=run_id).to_dicts()
            ranked, = store.query_top_aggregated_predictions(metric="rmse", run_id=run_id).to_dicts()
            oof, = store.get_chain_predictions(summary["chain_id"], partition="val", fold_id="avg").to_dicts()
            with pytest.raises(ValueError, match="Invalid score_scope"):
                store.query_top_aggregated_predictions(metric="rmse", run_id=run_id, score_scope="refit")
        for aggregate in (row, ranked):
            assert (aggregate["chain_id"], aggregate["prediction_id"]) == (summary["chain_id"], oof["prediction_id"])
            assert (aggregate["selection_level"], aggregate["selection_val_score"]) == ("group", group_oof)
            assert aggregate["avg_val_score"] == summary["cv_val_score"]
            assert aggregate["prediction_basis"] == "oof"
            points = aggregate["point_prediction"]
            assert points["score_links"]["val"]["report"]["level"] == "sample"
            assert points["sample_ids"] == physical_oof["sample_ids"]
            np.testing.assert_array_equal(points["y_true"], physical_oof["y_true"])
            np.testing.assert_array_equal(points["y_pred"], physical_oof["y_pred"])
    else:
        assert np.isnan(live_selection)
        assert {(r["partition"], r["fold_id"], r["level"]) for r in reports} == {
            (partition, None, level) for partition in ("final", "test") for level in ("sample", "group")
        }
        assert summary["selection_val_score"] is None
        with WorkspaceStore.open_readonly(path) as store:
            assert store.query_aggregated_predictions(run_id=run_id).is_empty()
            assert store.query_top_aggregated_predictions(metric="rmse", run_id=run_id).is_empty()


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
    units = np.asarray([unit_of[key] for key in row["metadata"]["physical_sample_id"]])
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


@pytest.mark.parametrize("with_cv", [True, False], ids=["group-cv", "full-train"])
@pytest.mark.parametrize("task_type", ["regression", "classification"])
def test_validation_and_test_scores_count_each_unit_once(tmp_path, task_type, with_cv):
    cohort = _shuffled_cohort(task_type)
    unit_of = dict(zip(cohort.sample_ids, cohort.independent_unit_ids, strict=True))
    model = (MultimodalRegressor({"nir": StandardScaler()}, Ridge()) if task_type == "regression"
             else MultimodalClassifier({"nir": StandardScaler()}, LogisticRegression()))
    metric = "rmse" if task_type == "regression" else "balanced_accuracy"
    no_split = nullcontext() if with_cv else pytest.warns(NoSplitEvaluationWarning, match="no cross-validation")
    with no_split, nirs4all.run(
        [*([GroupKFold(3)] if with_cv else []), {"model": model}], cohort, engine="dag-ml",
        save_charts=False, verbose=0, random_state=1, workspace_path=tmp_path,
    ) as result:
        best = result.best
        assert (best["partition"], len(best["y_pred"])) == ("test", list(cohort.partitions).count("test"))
        test = _unit_scores(best, unit_of)
        refit, = result.models.values()
        assert [result.best_score, result.final_score, refit.final_score] == pytest.approx([test[metric]] * 3, abs=1e-10)
        for name, value in test.items():
            assert getattr(result, f"best_{name}", value) == pytest.approx(value, abs=1e-10)
        # The row describes its own arrays: one point for each scan.
        if task_type == "regression":
            assert best["test_score"] == pytest.approx(np.sqrt(np.mean((best["y_true"] - best["y_pred"]) ** 2)), abs=1e-10)
        assert abs(best["test_score"] - test[metric]) > 0.02
        validation = None
        if with_cv:
            validation = _unit_scores(result.cv_best, unit_of)[metric]
            assert [result.cv_best_score, refit.cv_score] == pytest.approx([validation] * 2, abs=1e-10)

    with WorkspaceStore.open_readonly(tmp_path) as store:
        stored, = store.list_pipelines().iter_rows(named=True)
    assert stored["best_test"] == pytest.approx(test[metric], abs=1e-10)
    assert stored["best_val"] == (None if validation is None else pytest.approx(validation, abs=1e-10))


def test_without_a_test_set_only_the_validation_has_a_unit_score(tmp_path):
    cohort = _shuffled_cohort("regression", first_test_unit=36)
    unit_of = dict(zip(cohort.sample_ids, cohort.independent_unit_ids, strict=True))
    with nirs4all.run(
        [GroupKFold(3), {"model": MultimodalRegressor({"nir": StandardScaler()}, Ridge())}], cohort, engine="dag-ml",
        save_charts=False, verbose=0, random_state=1, workspace_path=tmp_path,
    ) as result:
        assert result.cv_best_score == pytest.approx(_unit_scores(result.cv_best, unit_of)["rmse"], abs=1e-10)
        assert np.isnan([result.best_score, result.best_rmse, result.best_r2]).all()
        assert result.final_score is None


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
        [GroupKFold(3), {"model": MultimodalRegressor({"nir": StandardScaler()}, Ridge())}], hidden, engine="dag-ml",
        save_charts=False, verbose=0, random_state=1, workspace_path=tmp_path,
    ) as result:
        row, score = result.best, result.best_score
    of_row = np.asarray([dict(zip(cohort.sample_ids, units, strict=True))[key] for key in row["metadata"]["physical_sample_id"]])
    truth, points = [], []
    for name in np.unique(of_row):
        known = row["y_true"][(of_row == name) & np.isfinite(row["y_true"])]
        if len(known):
            truth.append(known[0])
            points.append(row["y_pred"][of_row == name].mean())
    assert len(truth) == len(np.unique(of_row)) - 2
    assert score == pytest.approx(np.sqrt(np.mean(np.square(np.subtract(truth, points)))), abs=1e-10)
