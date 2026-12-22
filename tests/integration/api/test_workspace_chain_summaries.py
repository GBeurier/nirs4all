"""Read SDK chain summaries and drill-down from a native Core project."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from n4m import roles
from nirs4all_core import native_workspace, open_workspace
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.pipeline.storage import WorkspaceStore
from nirs4all.pipeline.storage.target_domain_summary import TargetDomainComparisonError


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    path = tmp_path / "core"
    native_workspace(path, "create", project_id="chain-summaries")
    return path


def _snapshot(project):
    return {path.relative_to(project): path.read_bytes() for path in project.rglob("*") if path.is_file()}


def _run(project, pipeline, data, *, retain=False):
    return nirs4all.run(
        pipeline, data, engine="dag-ml", workspace_path=project, save_artifacts=retain, save_charts=False, verbose=0,
    )


def test_native_ridge_chain_summary_uses_mean_fold_scores(project):
    rng = np.random.default_rng(16)
    x = rng.normal(size=(64, 5)).astype(np.float32)
    y = (10 + 1.2 * x[:, 0] + 1.5 * np.sin(2 * x[:, 1]) + rng.normal(0, 0.6, len(x))).astype(np.float32)
    split = KFold(3, shuffle=True, random_state=42)
    residuals = []
    for train, val in split.split(x[:48]):
        fitted = make_pipeline(StandardScaler(), Ridge()).fit(x[train], y[train])
        residuals.append(y[val].astype(float) - fitted.predict(x[val]))
    expected_mean = np.mean([np.sqrt(np.mean(err**2)) for err in residuals])
    expected_pooled = np.sqrt(np.mean(np.concatenate(residuals) ** 2))
    assert abs(expected_pooled - expected_mean) > 1e-3
    refit = make_pipeline(StandardScaler(), Ridge()).fit(x[:48], y[:48])
    expected_test = np.sqrt(np.mean((y[48:].astype(float) - refit.predict(x[48:])) ** 2))

    with _run(project, [StandardScaler(), split, Ridge()], (x, y, {"train": 48}), retain=True) as result:
        public = result.predictions.to_dicts()
        selected = result.best
        (dataset,) = result.per_dataset.values()
    before = _snapshot(project)
    with patch("joblib.load", side_effect=AssertionError("chain reader hydrated fitted state")):
        with open_workspace(project) as workspace:
            (entry,) = workspace.runs()
            assert entry["model_retained"]
            native_rows = workspace.query_predictions(entry["run_id"])
        with WorkspaceStore.open_readonly(project) as store:
            (summary,) = store.query_chain_summaries(run_id=dataset["run_id"], metric="rmse").to_dicts()
            chain_id = summary["chain_id"]
            assert chain_id == selected["chain_id"]
            chain = store.get_chain(chain_id)
            assert chain is not None
            assert chain["pipeline_id"] == summary["pipeline_id"]
            assert chain["fold_artifacts"].get("final")
            rows = store.get_chain_predictions(chain_id).to_dicts()
            (final,) = store.get_chain_predictions(chain_id, partition="test", fold_id="final").to_dicts()
            (ranked,) = store.query_top_aggregated_predictions(metric="rmse").to_dicts()
            assert store.query_aggregated_predictions(chain_id=chain_id).to_dicts() == [ranked]
            (by_final,) = store.query_top_aggregated_predictions(metric="rmse", score_scope="final").to_dicts()
            assert by_final["chain_id"] == chain_id and by_final["score_scope"] == "final"
            assert by_final["avg_test_score"] == summary["final_test_score"]
            (by_test,) = store.query_top_aggregated_predictions(metric="rmse", score_column="avg_test_score").to_dicts()
            assert by_test["avg_test_score"] == summary["cv_test_score"]
            assert store.get_chain("missing-chain") is None
            assert store.get_chain_predictions("missing-chain").is_empty()

    assert summary["model_name"] == "Ridge"
    assert summary["model_class"].endswith(".Ridge")
    assert summary["preprocessings"] == "StandardScaler"
    assert summary["cv_fold_count"] == 3
    assert summary["cv_val_score"] == pytest.approx(expected_mean, abs=2e-6)
    pooled, = [r for r in native_rows if (r["partition"], r["fold_id"]) == ("val", "avg")]
    assert pooled["val_score"] == pytest.approx(expected_pooled, abs=2e-6)
    public_avg, = [row for row in public if (row["partition"], row["fold_id"]) == ("val", "avg")]
    assert ranked["prediction_basis"] == "oof"
    assert ranked["avg_val_score"] == summary["cv_val_score"]
    assert ranked["prediction_id"] == public_avg["id"]
    assert ranked["point_prediction"] == pooled
    native_final, = [r for r in native_rows if (r["partition"], r["fold_id"]) == ("test", "final")]
    assert summary["final_test_score"] == final["test_score"] == native_final["test_score"]
    assert final["test_score"] == pytest.approx(expected_test, abs=2e-6)
    assert final["prediction_id"] == selected["id"]
    assert {(row["prediction_id"], row["partition"], row["fold_id"]) for row in rows} == {
        (row["id"], row["partition"], str(row["fold_id"])) for row in public
    }
    assert len({row["prediction_id"] for row in rows}) == len(rows) == len(public)
    assert {row["chain_id"] for row in rows} == {chain_id}
    assert _snapshot(project) == before
    assert not (project / "store.sqlite").exists()


def test_native_macro_chain_summary_keeps_score_only_validation_row(project):
    # Same real target-domain recipe as test_workspace_report_projection.
    x = np.random.default_rng(29).normal(size=(48, 6))
    y = 3 * x[:, 0] + 0.1 * x[:, 1]
    pipeline = [
        {"y_processing": roles.IntegerKBinsDiscretizer(return_centers=True, n_bins=3, strategy="quantile")},
        KFold(3, shuffle=True, random_state=7),
        LogisticRegression(),
    ]
    data = {"x_train": x[:36], "y_train": y[:36], "x_test": x[36:], "y_test": y[36:]}
    with _run(project, pipeline, data) as result:
        public = result.predictions.to_dicts()
        sdk_macro, = [r for r in public if r["fold_id"] == "macro"]
    before = _snapshot(project)
    with patch("joblib.load", side_effect=AssertionError("report reader hydrated fitted state")):
        with WorkspaceStore.open_readonly(project) as store:
            (summary,) = store.query_chain_summaries(metric="balanced_accuracy").to_dicts()
            chain_id = summary["chain_id"]
            store.update_chain_summary(chain_id)
            store.bulk_update_chain_summaries([chain_id])
            assert store.query_top_chains(metric="balanced_accuracy").to_dicts() == [summary]
            (ranked,) = store.query_top_aggregated_predictions(metric="balanced_accuracy").to_dicts()
            assert ranked["avg_val_score"] == summary["cv_val_score"]
            assert ranked["prediction_basis"] == "macro"
            assert ranked["point_prediction"] is None and ranked["prediction_id"] is None
            with pytest.raises(TargetDomainComparisonError, match="aggregate prediction arrays"):
                store.query_aggregated_predictions(metric="balanced_accuracy")
            with pytest.raises(TargetDomainComparisonError, match="no pooled scope"):
                store.query_top_aggregated_predictions(metric="balanced_accuracy", score_scope="all")
            chain = store.get_chain(chain_id)
            assert chain is not None and not chain["fold_artifacts"]
            (macro,) = store.get_chain_predictions(chain_id, partition="val", fold_id="macro").to_dicts()
            rows = store.get_chain_predictions(chain_id).to_dicts()

    assert summary["cv_fold_count"] == 3
    assert summary["cv_val_score"] == macro["val_score"] == sdk_macro["val_score"]
    assert summary["cv_summary_fold_id"] == "macro"
    assert summary["target_domain_context"] == sdk_macro["result_metadata"]["dagml_projection"]["target_domain_context"]
    assert macro["prediction_id"] == sdk_macro["id"]
    assert macro["n_samples"] in (None, 0)
    assert macro["train_score"] is None and macro["test_score"] is None
    assert {(row["prediction_id"], row["partition"], row["fold_id"]) for row in rows} == {
        (row["id"], row["partition"], str(row["fold_id"])) for row in public
    }
    assert len({row["prediction_id"] for row in rows}) == len(rows) == len(public)
    assert _snapshot(project) == before
    assert not (project / "store.sqlite").exists()

    pipeline[0] = {"y_processing": roles.IntegerKBinsDiscretizer(return_centers=True, n_bins=3, strategy="uniform")}
    with _run(project, pipeline, data), WorkspaceStore.open_readonly(project) as store:
        assert store.count_chain_summaries(metric="balanced_accuracy") == 2
        with pytest.raises(TargetDomainComparisonError, match="Cannot rank results"):
            store.query_top_chains(metric="balanced_accuracy", n=1)
        with pytest.raises(TargetDomainComparisonError, match="Cannot rank results"):
            store.query_top_aggregated_predictions(metric="balanced_accuracy", n=1)


def test_native_report_only_variants_keep_separate_chains(project):
    x = np.random.default_rng(41).normal(size=(30, 5))
    y = x[:, 0] - x[:, 1] ** 2
    pipeline = [KFold(3), {"model": {"_or_": [Ridge(alpha=0.1), Ridge(alpha=40.0)]}}]
    with _run(project, pipeline, (x, y)) as result:
        public_ids = {row["id"] for row in result.predictions.to_dicts()}
        selected = result.best
    with pytest.warns(UserWarning, match="resubstitution"), _run(project, [Ridge()], (x, y)):
        pass
    before = _snapshot(project)
    with patch("joblib.load", side_effect=AssertionError("report reader hydrated fitted state")):
        with WorkspaceStore.open_readonly(project) as store:
            summaries = store.query_chain_summaries(metric="rmse").to_dicts()
            assert store.count_chain_summaries(metric="rmse") == len(summaries) == 3
            ranked = store.query_top_chains(metric="rmse").to_dicts()
            # As in 1.10.0, the run without folds has no validation score and comes last.
            assert len(ranked) == len({row["chain_id"] for row in ranked}) == 3
            assert ranked[0]["cv_val_score"] < ranked[1]["cv_val_score"] and ranked[2]["cv_val_score"] is None
            assert store.query_top_chains(metric="rmse", offset=1, n=1).to_dicts() == ranked[1:2]
            ranked = ranked[:2]
            aggregates = store.query_aggregated_predictions(metric="rmse").to_dicts()
            assert {row["chain_id"] for row in aggregates} == {row["chain_id"] for row in ranked}
            assert all(row["prediction_basis"] == "oof" and row["point_prediction"]["sample_ids"] for row in aggregates)
            by_train = store.query_top_chains(metric="rmse", score_column="final_train_score")["final_train_score"].to_list()
            measured = [score for score in by_train if score is not None]
            assert len(by_train) == 3 and measured == sorted(measured) and by_train[:len(measured)] == measured
            with pytest.raises(ValueError, match="Invalid score column"):
                store.query_top_chains(metric="rmse", score_column="final_val_score")
            seen = set()
            for summary in ranked:
                chain_id = summary["chain_id"]
                chain = store.get_chain(chain_id)
                assert chain is not None and not chain["fold_artifacts"]
                assert summary["cv_fold_count"] == 3
                rows = store.get_chain_predictions(chain_id).to_dicts()
                assert {row["chain_id"] for row in rows} == {chain_id}
                ids = {row["prediction_id"] for row in rows}
                assert len(ids) == len(rows) and seen.isdisjoint(ids)
                seen.update(ids)
                final = store.get_chain_predictions(chain_id, fold_id="final").to_dicts()
                assert [row["prediction_id"] for row in final] == ([selected["id"]] if chain_id == selected["chain_id"] else [])
    assert seen == public_ids
    assert _snapshot(project) == before
    assert not (project / "store.sqlite").exists()
