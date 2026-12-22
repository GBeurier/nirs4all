"""Native workspace reports preserve both sample and experimental-unit measurements."""

from contextlib import nullcontext

import numpy as np
import pytest
from nirs4all_core import native_workspace, open_workspace
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data.predictions import Predictions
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
            with pytest.raises(ValueError, match="requires a CV validation score"):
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
