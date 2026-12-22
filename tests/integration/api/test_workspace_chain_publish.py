"""Publish real retained Python REFIT predictions with native source receipts."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from nirs4all_core import native_workspace
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold

import nirs4all


def _catalog(project: Path) -> dict:
    return native_workspace(project, "list", read_only=True)


@pytest.fixture
def regression():
    x_train = np.tile(np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]], dtype=np.float32), (9, 1))
    y_train = 3.0 + 5.0 * x_train[:, 0] - 2.5 * x_train[:, 1]
    holdout = np.array([[3, -1], [-2, 4], [2, 5]], dtype=np.float32)
    return Ridge(alpha=4.0), KFold(3), x_train, y_train, holdout, np.array([100.0, -100.0, 60.0], dtype=y_train.dtype)


@pytest.fixture
def classification():
    rng = np.random.default_rng(108)
    classes = np.array([2, 7, 42], dtype=np.int64)
    centers = np.array([[-4.0, -2.0], [0.0, 4.0], [4.0, -2.0]], dtype=np.float32)
    class_rows = np.tile(np.arange(len(classes)), 12)
    x_train = centers[class_rows] + rng.normal(0.0, 0.25, size=(len(class_rows), 2)).astype(np.float32)
    holdout = centers[[2, 0, 2]] + np.array([[0.1, 0.0], [0.0, 0.1], [-0.1, 0.1]], dtype=np.float32)
    return LogisticRegression(), StratifiedKFold(3), x_train, classes[class_rows], holdout, [42, 2, 7]


@pytest.mark.parametrize("problem", ["regression", "classification"])
def test_publish_live_and_reopened_chain_predictions(tmp_path: Path, request: pytest.FixtureRequest, problem: str):
    estimator, splitter, x_train, y_train, holdout, held_truth = request.getfixturevalue(problem)
    expected = clone(estimator).fit(x_train, y_train).predict(holdout)
    ids = ["scan.Z", "lot_12-b", "scan.A"]
    data = {"X": holdout, "sample_ids": ids}
    project = tmp_path / "source"
    native_workspace(project, "create", project_id="chain-publish")
    with nirs4all.run(
        [splitter, estimator],
        (np.vstack([x_train, holdout]), np.concatenate([y_train, held_truth]), {"train": len(x_train)}),
        workspace_path=project,
        engine="dag-ml",
        save_artifacts=True,
        save_charts=False,
        verbose=0,
    ) as training:
        selected = training.best
        assert selected["fold_id"] == "final"
        chain_id = selected["chain_id"]
        with pytest.warns(UserWarning, match="keep generated IDs"):
            unnamed = nirs4all.predict(model=selected, data={"X": holdout, "sample_ids": ["scan.Z", "Thé vert n° 12", "scan.A"]},
                                       save_to_workspace=True, workspace_path=project, verbose=0)
        assert len(set(unnamed.sample_ids)) == len(ids)
        np.testing.assert_array_equal(unnamed.y_pred.ravel(), expected)
        with patch.object(type(estimator), "fit", side_effect=AssertionError("live prediction attempted to fit")):
            live = nirs4all.predict(
                model=selected,
                data=data,
                save_to_workspace=True,
                workspace_path=project,
                verbose=0,
                name="live",
                workspace_result_metadata={"operator_note": "Thé vert n° 12"},
            )
        assert live.sample_ids == ids
        np.testing.assert_array_equal(live.y_pred.ravel(), expected)

    (entry,) = [row for row in _catalog(project)["result"]["runs"] if row["run_id"] == chain_id]
    assert entry["model_retained"]
    publications = [(live.metadata["workspace_prediction_id"], "Thé vert n° 12")]
    with patch.object(type(estimator), "fit", side_effect=AssertionError("cold prediction attempted to fit")):
        for route, selection in [("explicit-chain", {"chain_id": chain_id}), ("selected-row", {"model": selected})]:
            prediction = nirs4all.predict(
                data=data,
                save_to_workspace=True,
                workspace_path=project,
                trust_host_state=True,
                verbose=0,
                name=route,
                workspace_result_metadata={"operator_note": route},
                **selection,
            )
            assert prediction.sample_ids == ids
            np.testing.assert_array_equal(prediction.y_pred.ravel(), expected)
            publications.append((prediction.metadata["workspace_prediction_id"], route))

    assert len({prediction_id for prediction_id, _ in publications}) == len(publications)

    backup = tmp_path / "reopened"
    with patch("joblib.load", side_effect=AssertionError("reading evidence attempted to load fitted state")):
        native_workspace(project, "backup", read_only=True, destination=str(backup))
        for prediction_id, note in publications:
            owner = native_workspace(backup, "read_prediction", prediction_id=prediction_id, read_only=True)["result"]
            assert owner["source_run"] == {"run_id": chain_id, "sha256": entry["sha256"]}
            assert owner["prediction"]["sample_labels"] == ids
            assert owner["input_dataset"]["dataset"]["sample_ids"] == ids

            restored = nirs4all.load_workspace_predict_result(backup, prediction_id)
            assert restored.metadata["native_prediction"]["source_run"] == owner["source_run"]
            assert restored.sample_ids == ids
            np.testing.assert_array_equal(restored.y_pred.ravel(), expected)
            np.testing.assert_array_equal(restored.metadata["X"], holdout)
            assert restored.metadata["result_metadata"]["operator_note"] == note


def test_chain_publication_refuses_forgery_and_survives_another_commit(tmp_path: Path, regression, monkeypatch: pytest.MonkeyPatch):
    estimator, splitter, x_train, y_train, holdout, held_truth = regression
    project = tmp_path / "source"
    native_workspace(project, "create", project_id="chain-pin")
    with nirs4all.run(
        [splitter, estimator],
        (np.vstack([x_train, holdout]), np.concatenate([y_train, held_truth]), {"train": len(x_train)}),
        workspace_path=project,
        engine="dag-ml",
        save_artifacts=True,
        save_charts=False,
        verbose=0,
    ) as training:
        chain_id = training.best["chain_id"]
    before = _catalog(project)
    request = {
        "chain_id": chain_id,
        "data": {"X": holdout, "sample_ids": ["new.Z", "new.2", "new.A"]},
        "workspace_path": project,
        "trust_host_state": True,
        "save_to_workspace": True,
        "verbose": 0,
    }
    with pytest.raises(ValueError, match="Publication metadata cannot change the workspace prediction source"):
        nirs4all.predict(**request, workspace_result_metadata={"run_sha256": "0" * 64})
    assert _catalog(project) == before

    original_predict = Ridge.predict
    advanced = []

    def advance_project_during_predict(self, X):
        prediction = original_predict(self, X)
        native_workspace(
            project,
            "append_record",
            profile="example.chain-pin.v1",
            record_id="concurrent",
            fingerprint="concurrent",
            payload_json="{}",
            expected_workspace_id=before["workspace_id"],
            expected_revision=before["revision"],
        )
        advanced.append(_catalog(project))
        return prediction

    monkeypatch.setattr(Ridge, "predict", advance_project_during_predict)
    predicted = nirs4all.predict(**request)
    assert len(advanced) == 1
    assert advanced[0]["revision"] == before["revision"] + 1
    (stored,) = native_workspace(project, "read_predictions", read_only=True)["result"]
    (run,) = before["result"]["runs"]
    assert stored["source_run"] == {"run_id": chain_id, "sha256": run["sha256"]}
    assert stored["prediction"]["sample_labels"] == ["new.Z", "new.2", "new.A"]
    np.testing.assert_array_equal(np.ravel(stored["prediction"]["points"]), np.ravel(predicted.y_pred))
    assert _catalog(project)["revision"] == advanced[0]["revision"] + 1
