"""A selected workspace REFIT belongs to exactly one measured DAG producer."""

import sys

import numpy as np
import pytest
from nirs4all_core import native_workspace, open_workspace
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.data.dataset import SpectroDataset
from nirs4all.workspace.store import WorkspaceStore


def _rmse(truth, points):
    return float(np.sqrt(np.mean(np.square(truth - points))))


@pytest.mark.parametrize("transport", ["pyo3", "cli"])
@pytest.mark.parametrize("position", ["before_duplication", "inside_feature_merge"])
def test_workspace_retains_only_the_validation_winning_producer(tmp_path, monkeypatch, transport, position):
    if transport == "cli" and sys.platform == "win32":
        pytest.skip("the adapter launcher of dag-ml-cli is a shell script")
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1" if transport == "pyo3" else "0")
    rng = np.random.default_rng(433)
    train = rng.normal(size=(27, 4)) * [1, 3, 0.5, 2]
    truth = 2 * train[:, 0] - train[:, 1] + train[:, 2] ** 2 + rng.normal(0, 0.1, len(train))
    heldout = rng.normal(size=(6, 4)) * [1, 3, 0.5, 2]
    splitter = KFold(3, shuffle=True, random_state=17)
    branch = {"branch": [[StandardScaler()], [MinMaxScaler()]]}
    early, late = 0.3, 40.0
    checkpoint, endpoint = {"model": Ridge(alpha=early)}, {"model": Ridge(alpha=late)}
    estimators = {}
    if position == "before_duplication":
        pipeline = [splitter, checkpoint, branch, endpoint]
        estimators["model:checkpoint_before_branch"] = Ridge(alpha=early)
        for index, scaler in enumerate((StandardScaler, MinMaxScaler)):
            estimators[f"branch:{index}.node:1"] = make_pipeline(scaler(), Ridge(alpha=late))
    else:
        pipeline = [splitter, branch, checkpoint, {"merge": "features"}, endpoint]
        for index, scaler in enumerate((StandardScaler, MinMaxScaler)):
            estimators[f"branch:{index}.node:1"] = make_pipeline(scaler(), Ridge(alpha=early))
        # The last model is fitted once, on the features of both branches.
        merged = FeatureUnion([("standard", StandardScaler()), ("minmax", MinMaxScaler())])
        estimators["branch:2.node:1"] = make_pipeline(merged, Ridge(alpha=late))

    folds = list(splitter.split(train))
    fold_scores = {
        producer: [_rmse(truth[val], model.fit(train[fit], truth[fit]).predict(train[val])) for fit, val in folds]
        for producer, model in estimators.items()
    }
    expected_cv = {producer: np.mean(scores) for producer, scores in fold_scores.items()}
    expected_points = {producer: model.fit(train, truth).predict(heldout) for producer, model in estimators.items()}
    ranked = sorted(expected_cv, key=expected_cv.__getitem__)
    winner = ranked[0]
    loser = max(expected_cv, key=expected_cv.__getitem__)
    assert np.min(np.diff([expected_cv[producer] for producer in ranked])) > 1e-3
    assert np.max(np.abs(expected_points[winner] - expected_points[loser])) > 0.1

    # Held-out labels favor the worst validation producer. They cannot select the REFIT.
    test_truth = expected_points[loser]
    dataset = SpectroDataset("producer-cohort")
    dataset.set_task_type("regression")
    dataset.add_samples(train, indexes={"partition": "train"})
    dataset.add_samples(heldout, indexes={"partition": "test"})
    dataset.add_targets(np.concatenate([truth, test_truth]))
    path = tmp_path / "workspace"
    native_workspace(path, "create", project_id="selected-producer")
    with nirs4all.run(pipeline, dataset, engine="dag-ml", workspace_path=path, save_artifacts=True, save_charts=False, verbose=0) as result:
        selected = result.best_final
        chain_id = selected["chain_id"]
        pooled = np.sqrt(np.average(np.square(fold_scores[winner]), weights=[len(val) for _, val in folds]))
        assert result.cv_best_score == pytest.approx(pooled, abs=2e-6)

    archive = tmp_path / "winner.n4a"
    refused = tmp_path / "loser.n4a"
    with WorkspaceStore.open_readonly(path) as store, open_workspace(path) as project:
        summaries = store.query_chain_summaries(metric="rmse").to_dicts()
        assert len(summaries) == len(estimators)
        assert len({row["chain_id"] for row in summaries}) == len(estimators)
        assert {row["producer_node"] for row in summaries} == estimators.keys()
        finals = {}
        for row in summaries:
            producer = row["producer_node"]
            assert row["cv_fold_count"] == len(folds)
            assert row["cv_val_score"] == pytest.approx(expected_cv[producer], abs=2e-6)
            assert row["final_test_score"] == pytest.approx(_rmse(test_truth, expected_points[producer]), abs=2e-6)
            chain = store.get_chain(row["chain_id"])
            assert chain is not None
            assert set(chain["fold_artifacts"]) == ({"final"} if producer == winner else set())
            final, = (
                block for block in project.query_predictions(row["native_run_id"])
                if (block["partition"], block["fold_id"]) == ("test", "final")
                and block["score_links"]["test"]["report"]["producer_node"] == producer
            )
            finals[producer] = final
            order = np.asarray(final["sample_indices"]) - len(train)
            np.testing.assert_array_equal(np.sort(order), np.arange(len(heldout)))
            np.testing.assert_allclose(np.ravel(final["y_pred"]), expected_points[producer][order], atol=2e-6, rtol=2e-6)
            if producer == winner:
                assert row["chain_id"] == chain_id
                assert store.export_chain(chain_id, archive) == archive
            else:
                with pytest.raises(ValueError, match="no retained Python host REFIT"):
                    store.export_chain(row["chain_id"], refused)
        assert not refused.exists()

    order = np.array([3, 0, 5, 1, 4, 2])
    ids = ["scan.10", "scan.2", "scan.9", "scan.21", "scan.1", "scan.4"]
    request = {"X": heldout[order], "sample_ids": ids}

    def forbid_refit(*args, **kwargs):
        pytest.fail("A retained REFIT must replay without training")

    monkeypatch.setattr(Ridge, "fit", forbid_refit)
    for replay in (
        nirs4all.predict(archive, request, verbose=0),
        nirs4all.predict(data=request, chain_id=chain_id, workspace_path=path, trust_host_state=True, verbose=0),
    ):
        assert replay.sample_ids == ids
        np.testing.assert_allclose(np.ravel(replay.y_pred), expected_points[winner][order], rtol=2e-6, atol=2e-6)

    metadata = selected["result_metadata"]
    projection = metadata["dagml_projection"]
    confused = {
        **selected,
        "result_metadata": {
            **metadata,
            "dagml_projection": {**projection, "score_provenance": {"test": finals[loser]["score_links"]["test"]["report"]}},
        },
    }
    with pytest.raises(ValueError, match="does not identify this retained workspace REFIT"):
        nirs4all.predict(confused, request, workspace_path=path, trust_host_state=True, verbose=0)
