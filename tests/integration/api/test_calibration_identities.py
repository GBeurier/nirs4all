"""Physical row identity through a native export, calibration and workspace."""

import os

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data.dataset import SpectroDataset


@pytest.mark.skipif(os.environ.get("NIRS4ALL_REQUIRE_NATIVE_ARCHIVE_V2") != "1", reason="requires installed native archive support")
def test_frozen_calibration_keeps_unsorted_labels_across_archive_and_workspace(tmp_path):
    rng = np.random.default_rng(128)
    X = rng.normal(size=(30, 4))
    y = X[:, 0] * 2 - X[:, 1] + 0.1 * rng.normal(size=30)
    archive = tmp_path / "model.n4a"
    train = {"X": X, "y": y, "sample_ids": [f"train.{i}" for i in range(30)]}
    with nirs4all.run([KFold(3), {"model": PLSRegression(2)}], train, verbose=0) as fit:
        fit.export(archive)

    labels = ["cal.C", "cal.A", "cal.D", "cal.B"]
    features = rng.normal(size=(4, 4))
    points = nirs4all.predict(model=archive, data={"X": features, "sample_ids": labels}, verbose=0)
    assert points.metadata["sample_ids"] == labels
    observed = points.y_pred.ravel() + [-0.4, 0.1, -0.2, 0.3]
    dataset = SpectroDataset("calibration")
    dataset.set_task_type("regression")
    dataset.add_samples(features, indexes={"partition": "calibration"})
    dataset.add_targets(observed)
    dataset.add_metadata(np.array(labels, dtype=object)[:, None], headers=["specimen"])
    dataset.set_identity_columns(sample_id="specimen")
    calibration = nirs4all.calibrate(archive, dataset, selector={"partition": "calibration"}, coverages=0.8)
    assert calibration["sample_ids"] == sorted(labels)
    calibrated = nirs4all.predict_calibrated(calibration, [10.0, 20.0], ["new.B", "new.A"])
    np.testing.assert_allclose(calibrated.interval(0.8).upper, [10.4, 20.4], rtol=0, atol=1e-6)
    with pytest.raises(ValueError, match="sample_ids must match"):
        nirs4all.conformal_metrics(calibrated, [20.0, 10.1], sample_ids=["new.A", "new.B"])

    workspace = tmp_path / "workspace"
    key = nirs4all.save_workspace_predict_result(workspace, points)
    restored = nirs4all.load_workspace_predict_result(workspace, key)
    assert restored.sample_ids == labels
    again = nirs4all.calibrate_predictions(observed, restored.y_pred.ravel(), restored.sample_ids, coverages=0.8, training_ids=())
    np.testing.assert_allclose(sorted(again["calibrators"][0]["[]"]["scores"]), [0.1, 0.2, 0.3, 0.4], atol=1e-6)
    with pytest.raises(RuntimeError, match="cal.B"):
        nirs4all.predict_calibrated(again, [10.0], ["cal.B"])
