"""Native macro reports remain authoritative across workspace revisions."""
import json

import numpy as np
import pytest
from n4m import roles
from nirs4all_core import open_workspace
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.pipeline.dagml.target_domains import fold_local_domains_available
from nirs4all.pipeline.storage.target_domain_summary import TargetDomainComparisonError
from nirs4all.pipeline.storage.workspace_store import WorkspaceStore
from tests._core_reads import needs_read_at_revision


def run_native(workspace, strategy="quantile", *, seed=29, store_run_id=None):
    x = np.random.default_rng(seed).normal(size=(48, 6))
    y = 3 * x[:, 0] + .1 * x[:, 1]
    return nirs4all.run(
        [{"y_processing": roles.IntegerKBinsDiscretizer(return_centers=True, n_bins=3, strategy=strategy)},
         KFold(3, shuffle=True, random_state=7), LogisticRegression()],
        {"x_train": x[:36], "y_train": y[:36], "x_test": x[36:], "y_test": y[36:]},
        workspace_path=workspace, store_run_id=store_run_id, engine="dag-ml", save_artifacts=False, save_charts=False, verbose=0,
    )


pytestmark = pytest.mark.skipif(not fold_local_domains_available(), reason="native fold-local target domains required")


def test_real_native_macro_copied_exactly_without_extra_fold_or_pooled_scores(tmp_path, monkeypatch):
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    with WorkspaceStore(tmp_path) as writer:
        parent = writer.begin_run("Fold-local classification", {}, [])
    with run_native(tmp_path, store_run_id=parent) as result:
        macro = result.cv_best
        expected_context = macro["result_metadata"]["dagml_projection"]["target_domain_context"]
        expected_rows = result.predictions.to_dicts()
    with WorkspaceStore.open_readonly(tmp_path) as store, open_workspace(tmp_path) as project:
        assert store.get_run(parent)["status"] == "running"
        (summary,) = store.query_chain_summaries(run_id=parent).to_dicts()
        assert summary["cv_fold_count"] == 3
        assert summary["cv_val_score"] == summary["selection_val_score"] == macro["val_score"]
        assert summary["cv_test_score"] is None and summary["cv_train_score"] is None
        assert json.loads(summary["cv_scores"]) == macro["scores"]
        assert summary["target_domain_context"] == expected_context
        assert summary["cv_summary_fold_id"] == "macro"
        (entry,) = project.runs()
        _assert_measurements(list(store.iter_prediction_records(run_id=parent)), expected_rows)
        store.update_chain_summary(summary["chain_id"])
        store.bulk_update_chain_summaries([summary["chain_id"]])
        assert store.query_chain_summaries(run_id=parent).to_dicts() == [summary]
    with WorkspaceStore(tmp_path) as writer:
        writer.complete_run(parent, {"parent_completed": True})
    with WorkspaceStore.open_readonly(tmp_path) as store, open_workspace(tmp_path) as project:
        group = store.get_run(parent)
        assert group["status"] == "completed"
        assert group["summary"] == {"parent_completed": True}
        assert project.runs() == [entry]
        _assert_measurements(list(store.iter_prediction_records(run_id=parent)), expected_rows)
        assert store.query_top_chains(run_id=parent, metric="balanced_accuracy").to_dicts() == [summary]
        (ranked,) = store.query_top_aggregated_predictions(run_id=parent, metric="balanced_accuracy").to_dicts()
        assert ranked["prediction_basis"] == "macro"
        assert ranked["point_prediction"] is None and ranked["prediction_id"] is None
        with pytest.raises(TargetDomainComparisonError, match="aggregate prediction arrays"):
            store.query_aggregated_predictions(run_id=parent)


def _assert_measurements(rows, expected_rows):
    def key(row, id_key):
        return row[id_key], row["partition"], str(row["fold_id"])

    expected = {key(row, "id"): row for row in expected_rows}
    assert len(rows) == len(expected) == len(expected_rows) == 12
    assert {key(row, "prediction_id") for row in rows} == expected.keys()
    for row in rows:
        original = expected[key(row, "prediction_id")]
        assert row["scores"] == original["scores"]
        if row["fold_id"] == "macro":
            assert row.get("y_true") is None and row.get("y_pred") is None
            continue
        assert row["sample_ids"] == original["metadata"]["physical_sample_id"]
        for field in ("y_true", "y_pred", "y_proba"):
            np.testing.assert_array_equal(row[field], original[field])


def test_real_same_context_ranked_but_different_recipes_refused_before_limit(tmp_path, monkeypatch):
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    first = run_native(tmp_path)
    second = run_native(tmp_path)
    with WorkspaceStore(tmp_path) as store:
        assert store.query_top_chains(metric="balanced_accuracy", n=10).height == 2
        assert store.query_top_aggregated_predictions(metric="balanced_accuracy", n=10).height == 2
    x = np.random.default_rng(29).normal(size=(48, 6))
    ordinary = nirs4all.run(
        [KFold(3, shuffle=True, random_state=7), LogisticRegression()],
        {"x_train": x[:36], "y_train": (x[:36, 0] > 0).astype(int),
         "x_test": x[36:], "y_test": (x[36:, 0] > 0).astype(int)},
        workspace_path=tmp_path, engine="dag-ml", save_artifacts=False, save_charts=False, verbose=0,
    )
    with WorkspaceStore(tmp_path) as store:
        with pytest.raises(TargetDomainComparisonError, match="Cannot rank results"):
            store.query_top_chains(metric="balanced_accuracy", n=1)
    third = run_native(tmp_path, "uniform")
    with WorkspaceStore(tmp_path) as store:
        for query in (store.query_top_chains, store.query_top_aggregated_predictions):
            with pytest.raises(TargetDomainComparisonError, match="Cannot rank results"):
                query(metric="balanced_accuracy", n=1)
        first_run = first.cv_best["chain_id"]
        assert store.query_chain_summaries(chain_id=first_run).height == 1
    for result in (first, second, ordinary, third):
        result.close()


def test_existing_macro_without_context_remains_visible_but_cannot_be_ranked(tmp_path, monkeypatch):
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    from nirs4all.pipeline.dagml import workspace_record

    # Omit only the host ranking context from the real experiment's presentation.
    output_chain = workspace_record._output_chain

    def without_ranking_context(*args, **kwargs):
        chain = output_chain(*args, **kwargs)
        assert chain.pop("target_domain_context")
        return chain

    monkeypatch.setattr(workspace_record, "_output_chain", without_ranking_context)
    with run_native(tmp_path) as result, WorkspaceStore.open_readonly(tmp_path) as store:
        _assert_measurements(list(store.iter_prediction_records()), result.predictions.to_dicts())
        assert store.query_predictions().height == 12
        (summary,) = store.query_chain_summaries().to_dicts()
        assert summary["cv_summary_fold_id"] == "macro"
        assert summary["target_domain_context"] is None
        assert summary["selection_val_score"] == result.cv_best["val_score"]
        for query in (store.query_top_chains, store.query_top_aggregated_predictions):
            with pytest.raises(TargetDomainComparisonError, match="lack captured target-domain context"):
                query(metric="balanced_accuracy", n=1)


@needs_read_at_revision
def test_context_validation_and_rank_query_share_one_snapshot(tmp_path, monkeypatch):
    from nirs4all.pipeline.storage import target_domain_summary

    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    with run_native(tmp_path) as result:
        macro = result.cv_best
        context = macro["result_metadata"]["dagml_projection"]["target_domain_context"]
    validate = target_domain_summary.validate_comparison
    writes = []

    def concurrent_writer(contexts):
        validate(contexts)
        assert contexts == {macro["chain_id"]: {"target_domain_context": context}}
        assert not writes
        with run_native(tmp_path, "uniform") as new:
            writes.append(new.cv_best)

    with WorkspaceStore.open_readonly(tmp_path) as reader, open_workspace(tmp_path) as pinned:
        before = pinned.revision
        workspace_id = pinned.workspace_id
        with monkeypatch.context() as during_rank:
            during_rank.setattr(target_domain_summary, "validate_comparison", concurrent_writer)
            (row,) = reader.query_top_chains(metric="balanced_accuracy").to_dicts()
        assert row["chain_id"] == macro["chain_id"]
        assert row["target_domain_context"] == context
        assert row["selection_val_score"] == macro["val_score"]
        assert reader.query_top_chains(metric="balanced_accuracy").to_dicts() == [row]

    (new,) = writes
    with WorkspaceStore.open_readonly(tmp_path) as fresh, open_workspace(tmp_path) as updated:
        assert updated.workspace_id == workspace_id
        assert updated.revision > before
        summaries = {row["chain_id"]: row for row in fresh.query_chain_summaries().to_dicts()}
        assert summaries.keys() == {macro["chain_id"], new["chain_id"]}
        assert summaries[macro["chain_id"]] == row
        assert summaries[new["chain_id"]]["selection_val_score"] == new["val_score"]
        assert summaries[new["chain_id"]]["target_domain_context"] != context
        with pytest.raises(TargetDomainComparisonError, match="Cannot rank results"):
            fresh.query_top_chains(metric="balanced_accuracy", n=1)
