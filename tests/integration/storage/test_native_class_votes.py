"""Hard-vote evidence and retained classifier replay in the native workspace."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from nirs4all_core import open_workspace
from sklearn.model_selection import KFold
from sklearn.svm import LinearSVC

import nirs4all
from nirs4all.pipeline.dagml.rt import RtError
from nirs4all.workspace.store import WorkspaceStore


@pytest.mark.sklearn
def test_native_fold_votes_preserve_labels_and_sample_order(tmp_path: Path) -> None:
    """Each training pair omission dissents on a different physical holdout row."""
    expected_votes = np.array([[7, 7, 7], [-2, -2, 7], [-2, 7, -2]])
    directions = np.where(expected_votes == 7, 1, -1)
    # At small feature magnitudes LinearSVC stays in its linear margin region.
    # The complementary training pairs sum to the requested separating directions.
    groups = 0.1 * (directions.sum(axis=0) / 2 - directions)
    train = np.asarray([pair for group in groups for pair in (-group, group)])
    target = np.tile([-2, 7], len(groups))
    heldout = np.eye(3)[::-1]
    test_ids = np.arange(len(train), len(train) + len(heldout))
    splitter = KFold(3)
    direct_votes = [LinearSVC(dual=False).fit(train[rows], target[rows]).predict(heldout)
                    for rows, _ in splitter.split(train)]
    np.testing.assert_array_equal(direct_votes, expected_votes[:, ::-1], strict=True)
    majority = np.array([7, 7, -2], dtype=target.dtype)
    assert all(not np.array_equal(vote, majority) for vote in direct_votes)

    project = tmp_path / "workspace"
    recipe = [splitter, LinearSVC(dual=False)]
    data = {"x_train": train, "y_train": target, "x_test": heldout, "y_test": np.array([-2, 7, -2])}
    with nirs4all.run(recipe, data, workspace_path=project, refit=False, save_artifacts=False, save_charts=False, verbose=0) as result:
        original = {str(row["fold_id"]): row for row in result.predictions.to_dicts() if row["partition"] == "test"}
        archive = tmp_path / "unretained.n4a"
        with pytest.raises(RtError, match="requires captured native artifacts") as refused:
            result.export(archive)
        assert (refused.value.verb, refused.value.cause) == ("export", "unsupported_capability")
        assert not archive.exists()

    with (
        patch.object(LinearSVC, "fit", side_effect=AssertionError("reading votes attempted training")),
        patch("joblib.load", side_effect=AssertionError("reading votes hydrated fitted state")),
        WorkspaceStore.open_readonly(project) as workspace,
    ):
        scored = {row["fold_id"]: row for row in workspace.iter_prediction_records()
                  if row["partition"] == "test"}
        assert {"0", "1", "2", "avg"} <= scored.keys()
        assert "final" not in scored
        for fold, expected in zip(("0", "1", "2", "avg"), (*direct_votes, majority), strict=True):
            row = scored[fold]
            projection = row["result_metadata"]["dagml_projection"]
            axis = projection["classification_axis"]
            assert axis["label_type"] == "int64" and axis["ensemble"] == "hard_vote"
            labels = np.asarray(axis["label_names"], dtype=np.int64)
            np.testing.assert_array_equal(labels, [-2, 7], strict=True)
            np.testing.assert_array_equal(row["sample_indices"], test_ids)
            assert row["sample_ids"] == original[fold]["metadata"]["physical_sample_id"]
            decisions = np.asarray(row["y_pred"]).ravel()
            assert set(decisions) <= set(axis["class_labels"]) == {0, 1}
            np.testing.assert_array_equal(labels[decisions.astype(int)], expected, strict=True)


@pytest.mark.sklearn
@pytest.mark.parametrize("with_cv", [False, True], ids=["fold-all", "refit-final"])
def test_standalone_replays_single_fitted_model(tmp_path: Path, with_cv: bool) -> None:
    x_train = np.asarray([[-2, 0], [1, 0], [-1, 1], [1, -1], [0, -2], [0, 2]], dtype=np.float64)
    y_train = np.array([-2, 7, -2, 7, -2, 7])
    x_test = np.array([[1, 1], [-1, -1], [1, -1]], dtype=np.float64)[::-1]
    expected = LinearSVC(dual=False).fit(x_train, y_train).predict(x_test)
    y_test = np.array([7, -2, -2])
    assert not np.array_equal(expected, y_test)
    ids = ["hold.2", "hold.1", "hold.0"]
    project = tmp_path / "workspace"
    recipe = [KFold(3), LinearSVC(dual=False)] if with_cv else [LinearSVC(dual=False)]
    with nirs4all.run(
        recipe, {"x_train": x_train, "y_train": y_train, "x_test": x_test, "y_test": y_test},
        workspace_path=project, save_artifacts=True, save_charts=False, verbose=0,
    ) as trained:
        if not with_cv:
            (alias,) = trained.predictions.filter_predictions(partition="val", fold_id="final", load_arrays=True)
            (observed,) = trained.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)
            alias_projection = alias["result_metadata"]["dagml_projection"]
            measured_projection = observed["result_metadata"]["dagml_projection"]
            assert alias_projection["score_provenance"] == measured_projection["score_provenance"]
            assert "val" not in alias_projection["score_provenance"]
            axis = alias_projection["classification_axis"]
            assert axis == measured_projection["classification_axis"]
            assert axis["label_type"] == "int64" and axis["label_names"] == ["-2", "7"] and axis["class_labels"] == [0, 1]
            np.testing.assert_array_equal(alias["sample_indices"], observed["sample_indices"])
            np.testing.assert_array_equal(alias["y_pred"], observed["y_pred"])
            decisions = np.asarray(alias["y_pred"]).ravel()
            assert set(decisions) <= {0, 1}
            labels = np.asarray(axis["label_names"], dtype=np.int64)
            np.testing.assert_array_equal(labels[decisions.astype(int)], expected, strict=True)
        with open_workspace(project) as workspace:
            (entry,) = workspace.runs()
            assert entry["model_retained"]
            (summary,) = workspace.score_summaries(entry["run_id"])
            assert summary["task_type"] == "classification"
        with WorkspaceStore.open_readonly(project) as store:
            (chain,) = store.query_chain_summaries().to_dicts()
            assert chain["cv_fold_count"] == (3 if with_cv else 0)
            chain_id = chain["chain_id"]
            if not with_cv:
                measures = {(row["partition"], row["fold_id"]) for row in store.iter_prediction_records()}
                assert measures == {("train", "final"), ("test", "final")}
                assert chain["selection_val_score"] is None
                assert store.query_top_chains(metric="balanced_accuracy").is_empty()
                reopened = store.get_prediction(alias["id"], load_arrays=True)
                assert reopened["partition"] == "val" and reopened["native_partition"] == "test"
                assert reopened["sample_ids"] == observed["metadata"]["physical_sample_id"]
                persisted_projection = reopened["result_metadata"]["dagml_projection"]
                assert persisted_projection["classification_axis"] == axis
                assert "val" not in persisted_projection["score_provenance"]
                np.testing.assert_array_equal(np.asarray(reopened["y_pred"]).ravel(), decisions)
        with patch.object(LinearSVC, "fit", side_effect=AssertionError("export refitted classifier")):
            archive = trained.export(tmp_path / "model.n4a", chain_id=chain_id)
            script = tmp_path / "model.n4a.py"
            with pytest.raises(RtError, match="no replayable native .n4a bundle artifacts") as refused:
                trained.export(script, format="n4a.py")
            assert (refused.value.verb, refused.value.cause) == ("export", "unsupported_capability")
            with pytest.raises(NotImplementedError, match="REFITs export as n4a archives"):
                trained.export(script, format="n4a.py", chain_id=chain_id)
            assert not script.exists()
    data = {"X": x_test, "sample_ids": ids}
    with patch.object(LinearSVC, "fit", side_effect=AssertionError("cold replay refitted classifier")):
        with patch("joblib.load", side_effect=AssertionError("untrusted replay hydrated state")), pytest.raises(ValueError, match="trust_host_state"):
            nirs4all.predict(chain_id=chain_id, workspace_path=project, data=data)
        workspace_replay = nirs4all.predict(chain_id=chain_id, workspace_path=project, data=data, trust_host_state=True)
        archive_replay = nirs4all.predict(archive, data)
    for replay in (workspace_replay, archive_replay):
        assert replay.sample_ids == ids
        np.testing.assert_array_equal(replay.y_pred, expected, strict=True)
