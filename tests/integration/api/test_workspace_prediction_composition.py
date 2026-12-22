"""Public composition of measured prediction views from separate Core projects."""

from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from nirs4all_core import native_workspace
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data import SpectroDataset
from nirs4all.data.predictions import Predictions
from nirs4all.workspace.store import WorkspaceStore


def _snapshot(project):
    return {path.relative_to(project): (sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns) for path in project.rglob("*") if path.is_file()}


def _cohort(x, y, ids, n_train):
    dataset = SpectroDataset("same-spectra")
    dataset.set_task_type("regression", forced=True)
    dataset.add_samples(x[:n_train], {"partition": "train"})
    dataset.add_samples(x[n_train:], {"partition": "test"})
    dataset.add_targets(y)
    dataset.add_metadata(pd.DataFrame({"specimen": ids}))
    dataset.set_identity_columns(sample_id="specimen")
    return dataset


def test_merge_live_workspace_predictions_preserves_variants_and_fold_winners(tmp_path):
    train_count = 12
    x = np.concatenate((np.arange(-6, 6), [-7, 1.5, 6])).astype(np.float32).reshape(-1, 1)
    y_train = np.array([6, -12, -14, -4, -11, -6, 3, 10, 2, 3, 11, 7], dtype=np.float32)
    alphas = (0.2, 2.0, 45.0)
    # The retained test truth favors the heavily regularized full fit.
    test_truth = Ridge(alphas[-1]).fit(x[:train_count], y_train).predict(x[train_count:])
    y = np.concatenate((y_train, test_truth))
    ids = np.array([f"specimen-{31 - 2 * index}" for index in range(len(x))])
    splitter = KFold(3)
    oracle = {}
    for alpha in alphas:
        for fold, (fit, val) in enumerate(splitter.split(x[:train_count])):
            points = Ridge(alpha).fit(x[fit], y[fit]).predict(x[val])
            oracle[alpha, str(fold)] = (val, points, float(np.sqrt(np.mean((y[val] - points) ** 2))))
    expected_winners = {str(fold): min(alphas, key=lambda alpha: oracle[alpha, str(fold)][2]) for fold in range(3)}
    assert expected_winners == {"0": 45.0, "1": 0.2, "2": 0.2}
    held_out_rmse = {}
    for alpha in alphas:
        points = Ridge(alpha).fit(x[:train_count], y_train).predict(x[train_count:])
        held_out_rmse[alpha] = float(np.sqrt(np.mean((test_truth - points) ** 2)))
    assert min(held_out_rmse, key=held_out_rmse.__getitem__) == 45.0

    projects = (tmp_path / "source", tmp_path / "peer")
    expected = {}
    for project, settings in zip(projects, (alphas[:2], alphas[2:]), strict=True):
        native_workspace(project, "create", project_id=project.name)
        for alpha in settings:
            with nirs4all.run(
                [splitter, Ridge(alpha)],
                _cohort(x, y, ids, train_count),
                workspace_path=project,
                engine="dag-ml",
                name="same-display",
                save_artifacts=True,
                save_charts=False,
                verbose=0,
            ) as result:
                fold_rows = result.predictions.filter_predictions(partition="val")
                numbered = [row for row in fold_rows if row["fold_id"] in expected_winners]
                assert len(numbered) == 3
                for row in numbered:
                    assert row["id"] not in expected
                    expected[row["id"]] = (project, alpha, row["fold_id"])

    before = {project: _snapshot(project) for project in projects}
    with patch("joblib.load", side_effect=AssertionError("prediction reads must not hydrate fitted models")):
        merged, peer = [Predictions.from_workspace(project) for project in projects]
        source_ids, peer_ids = ({row["id"] for row in view.to_dicts()} for view in (merged, peer))
        assert source_ids.isdisjoint(peer_ids)
        merged.merge_predictions(peer)
        merged_rows = merged.to_dicts()
        assert len(merged_rows) == len(source_ids) + len(peer_ids)
        assert {row["id"] for row in merged_rows} == source_ids | peer_ids
        assert {row["id"] for row in peer.to_dicts()} == peer_ids
        validation = [row for row in merged.filter_predictions(partition="val") if row["fold_id"] in expected_winners]
        assert len(validation) == len(expected) == 9
        assert {row["id"] for row in validation} == set(expected)
        assert {row["model_name"] for row in validation} == {"Ridge"}
        pipelines, chains = set(), set()
        for row in validation:
            project, alpha, fold = expected[row["id"]]
            indices, points, score = oracle[alpha, fold]
            np.testing.assert_array_equal(row["sample_indices"], indices)
            np.testing.assert_array_equal(row["metadata"]["physical_sample_id"], ids[indices])
            np.testing.assert_array_equal(np.ravel(row["y_true"]), y[indices])
            np.testing.assert_allclose(np.ravel(row["y_pred"]), points, atol=2e-6, rtol=0)
            assert row["val_score"] == pytest.approx(score, abs=2e-6)
            with WorkspaceStore.open_readonly(project) as store:
                record = store.get_prediction(row["id"], load_arrays=True)
                assert record["sample_ids"] == list(ids[indices])
                np.testing.assert_array_equal(record["y_pred"], row["y_pred"])
                chain = store.get_chain(row["chain_id"])
                pipeline = store.get_pipeline(row["pipeline_id"])
                assert chain["pipeline_id"] == pipeline["pipeline_id"] == row["pipeline_id"]
                assert pipeline["dataset_name"] == "same-spectra"
                chains.add(row["chain_id"])
                pipelines.add(row["pipeline_id"])
        assert len(chains) == len(pipelines) == 3

        grouped = merged.top(
            1,
            rank_metric="rmse",
            rank_partition="val",
            score_scope="cv",
            partition="val",
            group_by="dataset_name",
            group_by_fold=True,
            return_grouped=True,
        )
        for fold in expected_winners:
            winners = grouped["same-spectra", fold]
            assert len(winners) == 1
            (winner,) = winners
            assert winner["fold_id"] == fold
            alpha = expected_winners[fold]
            assert expected[winner["id"]][1:] == (alpha, fold)
            assert winner["rank_score"] == pytest.approx(oracle[alpha, fold][2], abs=2e-6)
    assert {project: _snapshot(project) for project in projects} == before
