"""Public SDK runs retain report-only scientific evidence in native Core projects."""

from collections import Counter
from unittest.mock import patch

import numpy as np
import pytest
from n4m import roles
from nirs4all_core import native_workspace, open_workspace
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data import SpectroDataset
from nirs4all.pipeline.dagml.full_train import NoSplitEvaluationWarning

_REPORT_KEY = ("producer_node", "producer_port", "variant_id", "partition", "fold_id", "level")


@pytest.fixture
def project(tmp_path):
    path = tmp_path / "core"
    native_workspace(path, "create", project_id="sdk-report-projection")
    return path


def _run(pipeline, data, project):
    return nirs4all.run(
        pipeline, data, engine="dag-ml", workspace_path=project, save_artifacts=False, save_charts=False, verbose=0,
    )


@pytest.mark.parametrize("with_cv", [True, False])
def test_refit_false_persists_the_declared_training_scope(project, with_cv):
    features = np.random.default_rng(42).normal(size=(30, 4))
    target = features[:, 1] + 0.4 * features[:, 3]
    pipeline = [KFold(3), Ridge()] if with_cv else [Ridge()]
    with nirs4all.run(
        pipeline, (features, target), engine="dag-ml", workspace_path=project, save_artifacts=True,
        refit=False, save_charts=False, verbose=0,
    ) as result, open_workspace(project) as workspace:
        run, = workspace.runs()
        assert run["model_retained"] is (not with_cv)
        assert workspace.experiment(run["run_id"]).view["score_set"] == result._dagml_score_set
        rows = workspace.query_predictions(run["run_id"])
        summary, = workspace.score_summaries(run["run_id"])
        if with_cv:
            assert summary["selection_basis"] == "oof"
            assert summary["selection_val_score"] == result.cv_best_score
            assert not result._dagml_refit_artifacts
            assert {row["fold_id"] for row in rows if row["partition"] == "val"} >= {"0", "1", "2"}
            assert all(row["fold_id"] != "final" for row in rows)
        else:
            assert summary["selection_val_score"] is None
            assert len(result._dagml_refit_artifacts) == 1
            assert {(row["fold_id"], row["partition"]) for row in rows} == {("final", "train")}


def _read_report(project, result):
    with open_workspace(project) as workspace:
        run, = workspace.runs()
        assert run["model_retained"] is False
        experiment = workspace.experiment(run["run_id"])
        rows = workspace.query_predictions(run["run_id"])
        score_set = experiment.view["score_set"]
        winner = experiment.winner_variant_id
    assert not (project / "store.sqlite").exists()
    assert score_set == result._dagml_score_set
    reports = {tuple(report.get(k) for k in _REPORT_KEY): report for report in score_set["reports"]}
    for row, source in zip(rows, result.predictions.to_dicts(), strict=True):
        assert (row["dataset"], row["config_name"], row["model_name"], row["partition"], row["fold_id"]) == (
            source["dataset_name"], source["config_name"], source["model_name"], source["partition"], str(source["fold_id"]),
        )
        assert row["sample_indices"] == list(source.get("sample_indices", []))
        assert row["sample_ids"] == list((source.get("metadata") or {}).get("physical_sample_id", []))
        for field in ("y_true", "y_pred", "y_proba"):
            values = np.asarray(source[field]) if source.get(field) is not None else np.array([])
            assert row[field + "_shape"] == (list(values.shape) if values.size else [])
            np.testing.assert_array_equal(row[field], values.ravel())
        assert row["scores"] == source["scores"]
        provenance = source["result_metadata"]["dagml_projection"].get("score_provenance")
        if provenance is not None:
            assert row["score_links"] == {
                role: {"purpose": link["purpose"], "report": {k: link.get(k) for k in _REPORT_KEY}}
                for role, link in provenance.items()
            }
        for role, link in row["score_links"].items():
            report = reports[tuple(link["report"].get(k) for k in _REPORT_KEY)]
            assert row["scores"][role] == {metric: report["metrics"][metric] for metric in row["scores"][role]}
            assert row[role + "_score"] == report["metrics"][row["metric"]]
            assert row["target_names"] == report["target_names"]
    return rows, reports, winner


def _assert_folds(rows, splitter, x, *, test_indices=None):
    for fold_id, (train, validation) in enumerate(splitter.split(x)):
        fold = {row["partition"]: row for row in rows if row["fold_id"] == str(fold_id)}
        assert fold["train"]["sample_indices"] == train.tolist()
        assert fold["val"]["sample_indices"] == validation.tolist()
        if test_indices is not None:
            assert fold["test"]["sample_indices"] == test_indices


def test_native_report_retains_macro_selection_without_prediction_arrays(project, monkeypatch):
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    x = np.random.default_rng(29).normal(size=(48, 6))
    y = 3 * x[:, 0] + 0.1 * x[:, 1]
    cv = KFold(3, shuffle=True, random_state=7)
    pipeline = [
        {"y_processing": roles.IntegerKBinsDiscretizer(return_centers=True, n_bins=3, strategy="quantile")},
        cv,
        LogisticRegression(),
    ]
    data = {"x_train": x[:36], "y_train": y[:36], "x_test": x[36:], "y_test": y[36:]}
    with _run(pipeline, data, project) as result:
        rows, reports, winner = _read_report(project, result)
    assert len(rows) == 12 and len(reports) == 15
    assert winner == "variant:base"
    _assert_folds(rows, cv, x[:36], test_indices=list(range(36, 48)))
    macro, = [row for row in rows if not row["arrays_present"]]
    assert (macro["partition"], macro["fold_id"], macro["metric"]) == ("val", "macro", "balanced_accuracy")
    for field in ("y_true", "y_pred", "y_proba", "y_true_shape", "y_pred_shape", "y_proba_shape", "sample_ids", "sample_indices"):
        assert macro[field] == []
    scope = ("model:compat.1", "oof", winner, "validation", "macro", "sample")
    assert macro["score_links"] == {"val": {"purpose": "model_selection", "report": dict(zip(_REPORT_KEY, scope, strict=True))}}
    assert reports[scope].get("prediction_id") is None
    fold_scores = [row["val_score"] for row in rows if row["partition"] == "val" and row["fold_id"] != "macro"]
    assert macro["val_score"] == pytest.approx(sum(fold_scores) / 3, rel=0, abs=1e-14)
    assert macro["train_score"] is None and macro["test_score"] is None


def test_native_report_retains_full_training_measurement_and_sample_ids(project):
    x = np.random.default_rng(42).normal(size=(24, 4))
    y = x[:, 0] * 1.37 + 2.1
    dataset = SpectroDataset("train-only")
    dataset.set_task_type("regression")
    dataset.add_samples(x, {"partition": "train"})
    dataset.add_targets(y)
    with _run([Ridge()], dataset, project) as result:
        assert np.isnan(result.cv_best_score)
        rows, reports, winner = _read_report(project, result)
    row, = rows
    assert (row["partition"], row["fold_id"], row["variant_id"]) == ("train", "final", winner)
    assert row["sample_indices"] == list(range(24))
    assert len(set(row["sample_ids"])) == 24
    np.testing.assert_array_equal(row["y_true"], y.astype(np.float32))
    expected = Ridge().fit(x.astype(np.float32), y.astype(np.float32)).predict(x.astype(np.float32))
    np.testing.assert_allclose(row["y_pred"], expected, rtol=0, atol=1e-6)
    assert row["val_score"] is None and row["test_score"] is None
    rmse = np.sqrt(np.mean((np.array(row["y_pred"]) - row["y_true"]) ** 2))
    assert row["train_score"] == pytest.approx(rmse, rel=0, abs=1e-14)
    scope, = reports
    assert scope == ("model:compat.0", "oof", "variant:base", "final", None, "sample")
    assert reports[scope]["prediction_id"] == "pred:model:compat.0:REFIT:variant:base:refit:final"
    assert row["score_links"] == {"train": {"purpose": "measurement", "report": dict(zip(_REPORT_KEY, scope, strict=True))}}


def test_native_report_keeps_holdout_measurement_without_validation_alias(project, monkeypatch):
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    x = np.random.default_rng(42).normal(size=(32, 4)).astype(np.float32)
    y = (2 * x[:, 0] + x[:, 1] ** 2).astype(np.float32)
    dataset = SpectroDataset("train-and-holdout")
    dataset.set_task_type("regression")
    dataset.add_samples(x[:24], {"partition": "train"})
    dataset.add_samples(x[24:], {"partition": "test"})
    dataset.add_targets(y)
    fingerprint = dataset.content_hash()
    expected = Ridge().fit(x[:24], y[:24]).predict(x)

    with (
        patch("joblib.dump", side_effect=AssertionError("report-only publication serialized fitted state")),
        patch("joblib.load", side_effect=AssertionError("report-only read restored fitted state")),
    ):
        with pytest.warns(NoSplitEvaluationWarning, match="no cross-validation or independent model-selection holdout"):
            result = _run([Ridge()], dataset, project)
        with result:
            assert np.isnan(result.cv_best_score)
            sdk_reports = result.to_rt_result().reports
            sdk_rows = {r["partition"]: r for r in result.predictions.to_dicts()}
        before = native_workspace(project, "list", read_only=True)
        with open_workspace(project) as workspace:
            run, = workspace.runs()
            assert run["model_retained"] is False
            assert "host_state" not in run["members"]
            experiment = workspace.experiment(run["run_id"])
            stored_rows = workspace.query_predictions(run["run_id"])
            stored_reports = experiment.view["score_set"]["reports"]
        assert native_workspace(project, "list", read_only=True) == before

    assert set(sdk_rows) == {"train", "val", "test"}
    validation, test = sdk_rows["val"], sdk_rows["test"]
    assert validation["val_score"] == test["test_score"]
    assert validation["scores"]["val"] == test["scores"]["test"]
    assert validation["sample_indices"] == test["sample_indices"]
    assert validation["metadata"]["physical_sample_id"] == test["metadata"]["physical_sample_id"]
    np.testing.assert_array_equal(validation["y_pred"], test["y_pred"])
    np.testing.assert_array_equal(validation["y_true"], test["y_true"])

    assert len(stored_rows) == len(stored_reports) == 2
    assert {row["partition"] for row in stored_rows} == {"train", "test"}
    assert stored_reports == sdk_reports
    reports = {report["partition"]: report for report in stored_reports}
    assert set(reports) == {"final", "test"}
    assert len({report["prediction_id"] for report in stored_reports}) == 2
    for row in stored_rows:
        role = row["partition"]
        indices = list(range(24)) if role == "train" else list(range(24, 32))
        assert row["fold_id"] == "final"
        assert row["sample_indices"] == indices
        assert row["sample_ids"] == [f"{fingerprint}.s{index}" for index in indices]
        assert row["y_pred_shape"] == row["y_true_shape"] == [len(indices)]
        np.testing.assert_array_equal(row["y_true"], y[indices])
        np.testing.assert_allclose(row["y_pred"], expected[indices], rtol=0, atol=1e-6)
        assert row["val_score"] is None
        assert set(row["scores"]) == set(row["score_links"]) == {"train", "test"}
        for label, scope in (("train", "final"), ("test", "test")):
            report = reports[scope]
            assert row["score_links"][label] == {
                "purpose": "measurement", "report": {key: report.get(key) for key in _REPORT_KEY},
            }
            assert row["scores"][label] == report["metrics"]
        measurement = reports["final" if role == "train" else "test"]
        assert measurement["row_count"] == len(indices)
        rmse = np.sqrt(np.mean((np.asarray(row["y_pred"]) - y[indices]) ** 2))
        assert measurement["metrics"]["rmse"] == pytest.approx(rmse, rel=0, abs=1e-14)


def test_native_report_retains_all_six_variant_scopes(project):
    x = np.random.default_rng(42).normal(size=(36, 12))
    y = x[:, 0] - 0.5 * x[:, 1]
    cv = KFold(3, shuffle=True, random_state=42)
    pipeline = [
        {"_or_": [None, StandardScaler()]},
        cv,
        {"model": "sklearn.cross_decomposition.PLSRegression", "param": "n_components", "_range_": [1, 3]},
    ]
    with _run(pipeline, (x, y), project) as result:
        rows, reports, winner = _read_report(project, result)
    assert len(reports) == 79
    by_variant = Counter(row["variant_id"] for row in rows)
    assert set(by_variant) == {"variant:base", "variant:v0", "variant:v1", "variant:v3", "variant:v4", "variant:v5"}
    assert by_variant == {variant: 11 if variant == winner else 10 for variant in by_variant}
    final, = [row for row in rows if row["fold_id"] == "final"]
    assert final["variant_id"] == winner and final["partition"] == "train"
    for variant in by_variant:
        variant_rows = [row for row in rows if row["variant_id"] == variant]
        assert len({row["config_name"].removesuffix("_refit") for row in variant_rows}) == 1
        _assert_folds(variant_rows, cv, x)
        for row in variant_rows:
            assert row["arrays_present"]
            np.testing.assert_array_equal(row["y_true"], y.astype(np.float32)[row["sample_indices"]])
            assert all(link["report"]["variant_id"] in (variant, None) for link in row["score_links"].values())
