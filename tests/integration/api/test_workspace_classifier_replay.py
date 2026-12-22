"""Public archive replay publication keeps the captured prediction task."""

from pathlib import Path

import numpy as np
import pytest
from n4m import roles
from nirs4all_core import native_workspace
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold

import nirs4all
from nirs4all.data.dataset import SpectroDataset


def test_classifier_workspace_replay_keeps_full_nonzero_label_vocabulary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    rng = np.random.default_rng(108)
    classes = np.array([2, 7, 42], dtype=np.int64)
    centers = np.array([[-4.0, -2.0], [0.0, 4.0], [4.0, -2.0]], dtype=np.float32)
    class_rows = np.tile(np.arange(len(classes)), 12)
    x_train = centers[class_rows] + rng.normal(0.0, 0.25, size=(len(class_rows), 2)).astype(np.float32)
    y_train = classes[class_rows]
    x = centers[[2, 0, 2]] + np.array([[0.1, 0.0], [0.0, 0.1], [-0.1, 0.1]], dtype=np.float32)
    reference = LogisticRegression().fit(x_train, y_train)
    expected = reference.predict(x)
    expected_proba = reference.predict_proba(x)
    assert expected.tolist() == [42, 2, 42]
    assert reference.classes_.tolist() == classes.tolist()
    train = {"X": x_train, "y": y_train, "sample_ids": [f"fit.{i}" for i in range(len(x_train))]}
    with nirs4all.run(
        [StratifiedKFold(3, shuffle=True, random_state=8), LogisticRegression()],
        train, workspace_path=tmp_path / "training", engine="dag-ml", save_charts=False, verbose=0,
    ) as result:
        archive = result.export(tmp_path / "classifier.n4a")

    def unexpected_fit(*args, **kwargs):
        pytest.fail("Archive prediction attempted to fit the classifier")

    monkeypatch.setattr(LogisticRegression, "fit", unexpected_fit)
    workspace = tmp_path / "prediction"
    ids = ["hold.10", "hold.Z", "hold.2"]
    replay = nirs4all.predict(
        archive, {"X": x, "sample_ids": ids}, save_to_workspace=True, workspace_path=workspace, name="holdout", verbose=0,
    )
    prediction_id = replay.metadata["workspace_prediction_id"]
    assert replay.sample_ids == ids
    np.testing.assert_array_equal(replay.y_pred, expected)

    (entry,) = native_workspace(workspace, "list", read_only=True)["result"]["predictions"]
    assert entry["profile"] == "dag-ml.standalone-classification-prediction.v1"
    (owner,) = native_workspace(workspace, "read_predictions", prediction_id=prediction_id, read_only=True)["result"]
    assert owner["prediction"]["sample_labels"] == ids
    assert owner["prediction"]["vocabulary"] == {
        "schema_version": 1, "class_labels": [0, 1, 2], "label_names": classes.tolist(),
    }
    assert owner["prediction"]["predicted_class_ids"] == [2, 0, 2]
    probabilities = owner["prediction"]["probabilities"]
    assert set(probabilities) == {"class_ids", "values"}
    # Columns follow the fitted estimator.classes_, named by their vocabulary IDs.
    names = owner["prediction"]["vocabulary"]["label_names"]
    assert [names[class_id] for class_id in probabilities["class_ids"]] == reference.classes_.tolist()
    proba = np.asarray(probabilities["values"], dtype=float)
    assert proba.shape == (len(ids), len(classes))
    # Rows keep the caller's physical order, matching an independent sklearn fit.
    np.testing.assert_allclose(proba, expected_proba, rtol=1e-6, atol=1e-9)
    # Signed column-order check: the real predict() class column strictly dominates.
    for row, class_id in enumerate(owner["prediction"]["predicted_class_ids"]):
        column = probabilities["class_ids"].index(class_id)
        assert np.all(proba[row, column] - np.delete(proba[row], column) > 0.0)
    assert not np.allclose(proba[:, ::-1], expected_proba, rtol=1e-6, atol=1e-9)
    restored = nirs4all.load_workspace_predict_result(workspace, prediction_id)
    np.testing.assert_array_equal(restored.y_pred, expected)
    assert restored.y_pred.dtype == np.int64
    assert restored.sample_ids == ids
    np.testing.assert_array_equal(restored.metadata["X"], x)
    assert restored.conformal_guarantee_status is None
    assert restored.metadata["native_prediction"]["classification"]["probabilities"] == probabilities


def test_integer_valued_ridge_replay_publishes_regression(tmp_path: Path):
    x_train = np.tile(np.array([[-1, 0], [1, 0], [0, -1], [0, 1]], dtype=np.float32), (9, 1))
    y_train = (7 + x_train[:, 0]).astype(np.int64)
    x = np.array([[0, -3], [0, 2], [0, 0.5]], dtype=np.float32)
    expected = Ridge().fit(x_train, y_train).predict(x)
    np.testing.assert_array_equal(expected, [7.0, 7.0, 7.0])
    dataset = SpectroDataset("integer-regression")
    dataset.set_task_type("regression")
    dataset.add_samples(x_train)
    dataset.add_targets(y_train)
    with nirs4all.run(
        [KFold(3), Ridge()], dataset, workspace_path=tmp_path / "training",
        engine="dag-ml", save_charts=False, verbose=0,
    ) as result:
        archive = result.export(tmp_path / "regressor.n4a")

    ids = ["hold.8", "hold.10", "hold.2"]
    workspace = tmp_path / "prediction"
    replay = nirs4all.predict(
        archive, {"X": x, "sample_ids": ids}, save_to_workspace=True, workspace_path=workspace, verbose=0,
    )
    prediction_id = replay.metadata["workspace_prediction_id"]
    (entry,) = native_workspace(workspace, "list", read_only=True)["result"]["predictions"]
    assert entry["profile"] == "dag-ml.standalone-regression-prediction.v1"
    restored = nirs4all.load_workspace_predict_result(workspace, prediction_id)
    assert restored.sample_ids == ids
    assert restored.y_pred.dtype == np.float64
    assert "classification" not in restored.metadata["native_prediction"]
    np.testing.assert_array_equal(restored.y_pred, expected)
    np.testing.assert_array_equal(restored.metadata["X"], x)


def test_binned_classifier_workspace_replay_keeps_full_fitted_domain(tmp_path: Path):
    rng = np.random.default_rng(29)
    x_train = rng.normal(size=(48, 6)).astype(np.float32)
    y_train = 3 * x_train[:, 0] + 0.1 * x_train[:, 1]
    pipeline = [
        {"y_processing": roles.IntegerKBinsDiscretizer(return_centers=True, n_bins=3, strategy="quantile")},
        KFold(3, shuffle=True, random_state=7),
        LogisticRegression(),
    ]
    with nirs4all.run(
        pipeline, (x_train, y_train), engine="dag-ml", save_artifacts=False, save_charts=False, verbose=0,
    ) as result:
        archive = result.export(tmp_path / "binned-classifier.n4a")

    rows = [9, 2, 5]
    ids = ["hold.10", "hold.Z", "hold.2"]
    data = {"X": x_train[rows], "sample_ids": ids}
    workspace = tmp_path / "prediction"
    live = nirs4all.predict(archive, data, verbose=0)
    expected = [0, 0, 1]
    np.testing.assert_array_equal(live.y_pred, expected)
    np.testing.assert_array_equal(live.scoring_targets(y_train[rows])["values"], expected)

    replay = nirs4all.predict(archive, data, save_to_workspace=True, workspace_path=workspace, verbose=0)
    prediction_id = replay.metadata["workspace_prediction_id"]
    (entry,) = native_workspace(workspace, "list", read_only=True)["result"]["predictions"]
    assert entry["profile"] == "dag-ml.standalone-classification-prediction.v1"
    (owner,) = native_workspace(workspace, "read_predictions", prediction_id=prediction_id, read_only=True)["result"]
    assert owner["prediction"]["predicted_class_ids"] == expected
    assert owner["prediction"]["vocabulary"] == {
        "schema_version": 1, "class_labels": [0, 1, 2], "label_names": [0, 1, 2],
    }
    assert owner["prediction"]["probabilities"] is None
    restored = nirs4all.load_workspace_predict_result(workspace, prediction_id)
    np.testing.assert_array_equal(restored.y_pred, expected)
    assert restored.sample_ids == ids
    with pytest.raises(ValueError, match="original captured predictor"):
        restored.scoring_targets(y_train[rows])
