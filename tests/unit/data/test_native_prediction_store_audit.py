"""Audit typed prediction reads and explicit run retirement on Core workspaces."""

from datetime import datetime
from hashlib import sha256
from shutil import copytree
from unittest.mock import patch

import numpy as np
import pytest
from nirs4all_core import native_workspace
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.data.dataset import SpectroDataset
from nirs4all.data.predictions import Predictions
from nirs4all.workspace.store import WorkspaceStore


def _snapshot(path):
    return {
        item.relative_to(path): (sha256(item.read_bytes()).hexdigest(), item.stat().st_mtime_ns)
        for item in path.rglob("*")
        if item.is_file()
    }


@pytest.fixture(scope="module")
def published(tmp_path_factory):
    path = tmp_path_factory.mktemp("prediction-audit") / "project"
    native_workspace(path, "create", project_id="predictions-audit")
    x = np.random.default_rng(42).normal(size=(30, 5)).astype(np.float32)
    y = (2 * x[:, 0] + x[:, 1] + x[:, 2] * 0.6).astype(np.float32)
    binary = (x[:, 0] > np.median(x[:, 0])).astype(np.int64)
    profiles = {
        "spectra": (
            y, KFold(3, shuffle=True, random_state=42),
            {"standard": [StandardScaler(), Ridge(alpha=0.1)], "minmax": [MinMaxScaler(), Ridge(alpha=40.0)]},
        ),
        "labels": (
            binary, StratifiedKFold(3, shuffle=True, random_state=42),
            {"logistic": [LogisticRegression()], "constant": [DummyClassifier(strategy="most_frequent")]},
        ),
    }
    originals, oracles = {}, {}
    for name, (target, folds, branches) in profiles.items():
        data = SpectroDataset(name)
        data.set_task_type("regression" if name == "spectra" else "classification")
        data.add_samples(x, indexes={"partition": "train"})
        data.add_targets(target)
        with nirs4all.run(
            [folds, {"branch": branches}], data, workspace_path=path, name=name,
            random_state=42, verbose=0, save_artifacts=True, save_charts=False,
        ) as result:
            originals[name] = result.predictions.filter_predictions(partition="val", fold_id="0", load_arrays=False)
        oracles[name] = {}
        for branch, steps in branches.items():
            est = make_pipeline(*(clone(step) for step in steps))
            predicted = np.empty(len(x))
            for fold, (fit, val) in enumerate(folds.split(x, target)):
                predicted[val] = est.fit(x[fit], target[fit]).predict(x[val])
                if fold == 0:
                    zero = (val, target[val], predicted[val])
            if name == "spectra":
                score = np.sqrt(np.mean((target.astype(float) - predicted) ** 2))
            else:
                score = np.mean([np.mean(predicted[target == label] == label) for label in np.unique(target)])
            oracles[name][branch] = (zero, score)
    return path, originals, oracles


def test_native_prediction_filters_page_and_reopen_exact_fold_arrays(published):
    path, originals, oracles = published
    before = _snapshot(path)
    expected_ids = {row["id"] for row in originals["spectra"]}
    assert len(expected_ids) == 2
    filters = {"dataset_name": "spectra", "partition": "val", "fold_id": "0", "task_type": "reg"}
    with patch("joblib.load", side_effect=AssertionError("prediction read hydrated fitted state")):
        detached = Predictions.from_workspace(path, dataset_name="spectra")
        metadata = Predictions.from_workspace(path, dataset_name="spectra", load_arrays=False)
        assert metadata.filter_predictions(dataset_name="labels") == []
        with WorkspaceStore.open_readonly(path) as store:
            rows = store.query_predictions(**filters).to_dicts()
            assert {row["prediction_id"] for row in rows} == expected_ids
            timestamp = [row["created_at"] for row in rows]
            assert all(isinstance(stamp, datetime) for stamp in timestamp)
            # Measured on 1.10.0 with this recipe, this call and both orders of the branches (12 runs):
            # the rows of one run have one time and come in the order of writing, the first branch first.
            assert [row["branch_name"] for row in rows] == ["standard", "minmax"]
            assert timestamp == sorted(timestamp)
            assert [
                store.query_predictions(**filters, limit=1, offset=offset)["prediction_id"].item()
                for offset in range(2)
            ] == [row["prediction_id"] for row in rows]
            assert store.query_predictions(**filters, offset=2).is_empty()
            with pytest.raises(ValueError, match="non-negative"):
                store.query_predictions(**filters, offset=-1)
            assert store.query_predictions(**(filters | {"dataset_name": "labels"})).is_empty()
            assert store.query_predictions(**(filters | {"task_type": "binary"})).is_empty()
            assert store.get_prediction("missing") is None
            for row in rows:
                prediction_id = row["prediction_id"]
                matching = store.query_predictions(
                    **filters, run_id=row["run_id"], branch_id=row["branch_id"],
                    pipeline_id=row["pipeline_id"], model_class=row["model_class"],
                )
                assert matching["prediction_id"].to_list() == [prediction_id]
                for branch_filter in (row["branch_id"], str(row["branch_id"])):
                    (filtered,) = detached.filter_predictions(
                        partition="val", fold_id=0, branch_id=branch_filter, branch_name=row["branch_name"],
                    )
                    assert filtered["id"] == prediction_id
                assert metadata.get_prediction_by_id(prediction_id)["y_pred"].size == 0
                assert "y_pred" not in metadata.get_prediction_by_id(prediction_id, load_arrays=False)
                assert "y_pred" not in store.get_prediction(prediction_id, load_arrays=False)
                record = store.get_prediction(prediction_id, load_arrays=True)
                (indices, truth, values), _ = oracles["spectra"][row["branch_name"]]
                np.testing.assert_array_equal(record["sample_indices"], indices)
                np.testing.assert_allclose(np.ravel(record["y_true"]), truth, rtol=0, atol=1e-6)
                np.testing.assert_allclose(np.ravel(record["y_pred"]), values, rtol=0, atol=2e-6)
                restored = detached.get_prediction_by_id(prediction_id)
                for key in ("sample_indices", "y_true", "y_pred"):
                    np.testing.assert_array_equal(record[key], restored[key])
    assert _snapshot(path) == before


def test_native_ranked_views_do_not_remove_lower_scored_outputs(published):
    path, _, oracles = published
    before = _snapshot(path)
    with WorkspaceStore.open_readonly(path) as store:
        for name, metric, sign in (("spectra", "rmse", 1), ("labels", "balanced_accuracy", -1)):
            scores = {branch: evidence[1] for branch, evidence in oracles[name].items()}
            assert len(set(scores.values())) == 2
            expected_order = sorted(scores, key=lambda branch: sign * scores[branch])
            filters = {"dataset_name": name, "metric": metric}
            assert store.count_chain_summaries(**filters) == 2
            best, = store.query_top_chains(**filters, n=1).to_dicts()
            other, = store.query_top_chains(**filters, n=1, offset=1).to_dicts()
            assert [row["branch_name"] for row in (best, other)] == expected_order
            for row in (best, other):
                assert row["selection_basis"] == "oof"
                assert row["selection_val_score"] == pytest.approx(scores[row["branch_name"]], abs=2e-6)
                assert not store.get_chain_predictions(row["chain_id"], partition="val").is_empty()
            assert store.query_top_chains(**filters, n=1, offset=2).is_empty()
        with pytest.raises(ValueError, match="one metric, found balanced_accuracy, rmse"):
            store.query_top_chains()
    assert _snapshot(path) == before


def test_core_run_retirement_keeps_other_measured_prediction_bytes(tmp_path, published):
    original, originals, _ = published
    path = tmp_path / "clone"
    copytree(original, path)
    (discarded,) = [row for row in originals["labels"] if row["branch_name"] == "constant"]
    with WorkspaceStore.open_readonly(path) as store:
        remove = store.get_chain(discarded["chain_id"])["native_run_id"]
        removed = {row["prediction_id"] for row in store.iter_prediction_records(run_id=remove)}
        survivors = {row["prediction_id"]: row for row in store.iter_prediction_records() if row["native_run_id"] != remove}
        keep_runs = {row["native_run_id"] for row in survivors.values()}
    assert removed and survivors and removed.isdisjoint(survivors)
    current = native_workspace(path, "list", read_only=True)
    before = _snapshot(path)
    request = {"run_id": remove, "workspace_id": current["workspace_id"], "expected_revision": current["revision"]}
    with pytest.raises(RuntimeError, match="read_only"):
        native_workspace(path, "remove_run", **request, read_only=True)
    assert _snapshot(path) == before

    receipt = native_workspace(path, "remove_run", **request)
    assert receipt["result"]["run_id"] == remove
    assert receipt["revision"] == current["revision"] + 1
    updated = native_workspace(path, "list", read_only=True)
    assert receipt["result"] in updated["result"]["removed_runs"]
    assert {row["run_id"] for row in updated["result"]["runs"]} == keep_runs
    with WorkspaceStore.open_readonly(path) as store:
        assert {row["prediction_id"] for row in store.iter_prediction_records()} == set(survivors)
        assert all(store.get_prediction(prediction_id) is None for prediction_id in removed)
        for prediction_id, previous in survivors.items():
            fresh = store.get_prediction(prediction_id, load_arrays=True)
            assert fresh["sample_ids"] == previous["sample_ids"]
            for field in ("y_true", "y_pred", "sample_indices"):
                np.testing.assert_array_equal(fresh[field], previous[field])
    after = _snapshot(path)
    objects = {key: value for key, value in before.items() if key.parts[0] == "objects"}
    assert objects
    assert {key: after[key] for key in objects} == objects
