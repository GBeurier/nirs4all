"""Read native experimental-unit points, target masks and votes after reopening."""

from collections import Counter

import numpy as np
import pytest
from nirs4all_core import open_workspace
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler

import nirs4all
from nirs4all.operators.models.multimodal import MultimodalClassifier
from tests.integration.api.test_multimodal_experimental_units import _cohort, _pipeline, _weight_oracle
from tests.integration.api.test_multimodal_partial_targets import _updated

_REPORT_FIELDS = ("producer_node", "producer_port", "variant_id", "partition", "fold_id")


def _reopen(path, pipeline, cohort):
    with nirs4all.run(
        pipeline, cohort, engine="dag-ml", refit=True, save_artifacts=True,
        save_charts=False, verbose=0, random_state=23, workspace_path=path,
    ) as result:
        raw_reports = result._dagml_score_set["reports"]
    with open_workspace(path) as workspace:
        (run,) = workspace.runs()
        view = workspace.experiment(run["run_id"]).view
        rows = workspace.query_predictions(run["run_id"])
    assert view["manifest"]["score_links"] == "dag-ml.score-links.v3"
    for row in rows:
        if row["partition"] in {"train", "test"} and row["fold_id"] in {"avg", "w_avg"}:
            assert row.get("independent_units") is None
    return rows, view["score_set"]["reports"], raw_reports


def _check_axis(row, reports, cohort):
    link = row["score_links"][row["partition"]]["report"]
    assert link["level"] == "sample"
    matched = [report for report in reports if all(report.get(key) == link.get(key) for key in _REPORT_FIELDS)]
    sample, = [report for report in matched if report["level"] == "sample"]
    group, = [report for report in matched if report["level"] == "group"]
    assert group["grouping_key"] == {"kind": "relation_metadata", "key": "independent_unit_id"}
    unit_points, unit_truth = (row["independent_units"][key] for key in ("predictions", "y_true"))
    target_names = list(cohort.target_names)
    assert row["target_names"] == sample["target_names"] == group["target_names"] == target_names
    assert unit_points["target_names"] == unit_truth["target_names"] == target_names
    assert unit_points["prediction_id"] == group["prediction_id"]
    if row["fold_id"] == "avg":
        # A pooled OOF report has no originating single fitted block.
        assert sample["prediction_id"] is group["prediction_id"] is None
        assert link["fold_id"] == unit_points["fold_id"] == "avg"
        assert unit_points["partition"] == "validation"
    else:
        assert sample["prediction_id"]
        assert unit_points["prediction_id"] == sample["prediction_id"] + ":group_agg"

    positions = {sample_id: index for index, sample_id in enumerate(cohort.sample_ids)}
    indices = [positions[sample_id] for sample_id in row["sample_ids"]]
    np.testing.assert_array_equal(row["sample_indices"], indices)
    assert len(indices) == len(set(indices)) == sample["row_count"]
    units = np.asarray(cohort.independent_unit_ids)[indices]
    order = list(dict.fromkeys(units))
    assert unit_points["unit_ids"] == unit_truth["unit_ids"] == [{"level": "group", "id": unit} for unit in order]
    assert len(order) == group["row_count"]
    return indices, [units == unit for unit in order], sample, group, unit_points, unit_truth


def _check_rmse(report, points, truth, mask):
    rmses = [np.sqrt(np.mean(np.square(points[valid, col] - truth[valid, col]))) for col, valid in enumerate(mask.T)]
    for name, value in zip(report["target_names"], rmses, strict=True):
        assert report["metrics"][f"rmse:{name}"] == pytest.approx(value, rel=1e-10)
    assert report["metrics"]["rmse"] == pytest.approx(np.mean(rmses), rel=1e-10)


def test_partial_late_targets_preserve_missing_truth_at_the_unit_level(tmp_path):
    original = _cohort(partial=True)
    mask = original.target_mask.copy()
    # Hide target b for every member of one held-out unit; other held-out units
    # still have observed b, so its score has a real, smaller denominator.
    mask[np.asarray(original.independent_unit_ids) == "unit.14", 1] = False
    cohort = _updated(
        original, y=np.where(mask, original.y, -1e6), target_mask=mask,
        independent_unit_ids=original.independent_unit_ids, repetition_ids=original.repetition_ids,
    )
    rows, reports, _ = _reopen(tmp_path / "partial-units", _pipeline(partial=True), cohort)
    for partition, fold in (("val", "0"), ("val", "avg"), ("test", "final")):
        (row,) = [
            row for row in rows if (row["partition"], row["fold_id"]) == (partition, fold)
            and row["score_links"][partition]["report"]["producer_node"] == "merge:stack"
        ]
        indices, members, sample, group, unit_points, unit_truth = _check_axis(row, reports, cohort)
        truth = np.asarray(original.y)[indices]
        observed = mask[indices]
        points = np.asarray(row["y_pred"]).reshape(truth.shape)
        np.testing.assert_array_equal(np.asarray(row["y_true_mask"]).reshape(truth.shape), observed)
        np.testing.assert_array_equal(np.asarray(row["y_true"]).reshape(truth.shape), np.where(observed, truth, 0))

        unit_mask = np.asarray([observed[membership].any(axis=0) for membership in members])
        expected_truth = np.asarray([
            [truth[membership & observed[:, col], col][0] if valid else 0.0 for col, valid in enumerate(validity)]
            for membership, validity in zip(members, unit_mask, strict=True)
        ])
        expected_points = np.asarray([points[membership].mean(axis=0) for membership in members])
        np.testing.assert_array_equal(unit_truth.get("validity_masks", np.ones_like(unit_mask)), unit_mask)
        np.testing.assert_array_equal(unit_truth["values"], expected_truth)
        np.testing.assert_allclose(unit_points["values"], expected_points, rtol=0, atol=1e-12)
        _check_rmse(sample, points, truth, observed)
        _check_rmse(group, expected_points, expected_truth, unit_mask)
        if partition == "test":
            assert indices == [index for index, label in enumerate(cohort.partitions) if label == "test"]
            assert unit_mask.tolist() == [[True, True], [True, True], [True, False], [True, True]]


def test_reopened_classification_preserves_vote_tie_and_distinct_scores(tmp_path):
    original = _cohort()
    labels = np.asarray(["healthy", "mild", "severe"])
    y = labels[[int(unit.rsplit(".", 1)[1]) % len(labels) for unit in original.independent_unit_ids]]
    cohort = _updated(
        original, y=y, task_type="classification", target_names=["diagnosis"],
        independent_unit_ids=original.independent_unit_ids, repetition_ids=original.repetition_ids,
    )
    model = MultimodalClassifier({name: StandardScaler() for name in cohort.sources}, LogisticRegression(C=0.4, max_iter=500))
    rows, reports, raw_reports = _reopen(tmp_path / "vote-units", [GroupKFold(3), {"model": model}], cohort)
    assert {(row["partition"], row["fold_id"]) for row in rows} >= {
        (partition, fold) for partition in ("train", "test") for fold in ("avg", "w_avg")
    }
    (row,) = [row for row in rows if (row["partition"], row["fold_id"]) == ("test", "final")]
    indices, members, sample, group, unit_points, unit_truth = _check_axis(row, reports, cohort)
    expected_scopes = Counter(
        (level, partition, fold)
        for level in ("sample", "group")
        for partition in ("train", "train_pool", "validation", "test")
        for fold in ("fold0", "fold1", "fold2")
    )
    for level in ("sample", "group"):
        expected_scopes.update((level, partition, None) for partition in ("final", "test"))
        expected_scopes.update((level, "validation", fold) for fold in ("avg", "w_avg"))
    expected_scopes.update(("sample", partition, fold) for partition in ("train", "test") for fold in ("avg", "w_avg"))
    class_metrics = {f"{metric}{suffix}" for metric in ("accuracy", "balanced_accuracy", "f1") for suffix in ("", ":diagnosis")}
    for surface, output_reports in (("runtime", raw_reports), ("reopened", reports)):
        selected = [
            report for report in output_reports
            if all(report.get(key) == sample.get(key) for key in ("producer_node", "producer_port"))
        ]
        assert Counter((report["level"], report["partition"], report["fold_id"]) for report in selected) == expected_scopes, surface
        for report in selected:
            assert report["target_names"] == ["diagnosis"]
            assert set(report["metrics"]) == class_metrics, (surface, report["level"], report["partition"], report["fold_id"])
    train = np.flatnonzero(np.asarray(cohort.partitions) == "train")
    assert indices == [index for index, label in enumerate(cohort.partitions) if label == "test"]
    weights = _weight_oracle(cohort, [cohort.sample_ids[i] for i in train])
    features = np.hstack([StandardScaler().fit(x[train], sample_weight=weights).transform(x) for x in cohort.source_values()])
    vocabulary = LabelEncoder().fit(y[train])
    estimator = LogisticRegression(C=0.4, max_iter=500).fit(features[train], vocabulary.transform(y[train]), sample_weight=weights)
    points, truth = estimator.predict(features[indices]), vocabulary.transform(y[indices])
    np.testing.assert_array_equal(row["y_pred"], points)
    np.testing.assert_array_equal(row["y_true"], truth)
    votes = [Counter(points[membership]) for membership in members]
    tied = votes[1]
    assert len(tied) == 2 and len(set(tied.values())) == 1
    expected_points = [min(counts, key=lambda label: (-counts[label], label)) for counts in votes]
    expected_truth = [truth[membership][0] for membership in members]
    np.testing.assert_array_equal(np.asarray(unit_points["values"]).ravel(), expected_points)
    np.testing.assert_array_equal(np.asarray(unit_truth["values"]).ravel(), expected_truth)
    assert sample["metrics"]["accuracy"] == np.mean(points == truth) == 0.4
    assert group["metrics"]["accuracy"] == np.mean(np.equal(expected_points, expected_truth)) == 0.25
