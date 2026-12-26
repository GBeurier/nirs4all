"""Typed class labels of a stored run."""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data import SpectroDataset
from nirs4all.data.predictions import Predictions
from nirs4all.workspace.store import WorkspaceStore


@pytest.mark.parametrize("labels", [np.array(["blue", "astral 🚀"]), np.array([(1 << 53) + 1, -7], dtype=np.int64)])
def test_native_classification_measurement_reload_preserves_labels(tmp_path, labels):
    # The task grain is binary even for labels outside binary64's exact integers.
    x = np.array([[-3, 0], [1, 0.5], [-2, 1], [2, -1], [-1, -2], [3, 1.5], [2.5, 0.3], [-2.5, -0.5]])
    classes = np.unique(labels)
    indices = np.array([0, 1, 0, 1, 0, 1, 1, 0])
    y = classes[indices]
    cohort = SpectroDataset("cohort")
    cohort.set_task_type("binary_classification")
    cohort.add_samples(x[:6], {"partition": "train"})
    cohort.add_samples(x[6:], {"partition": "test"})
    cohort.add_targets(y)
    params = {"random_state": 3}
    direct = LogisticRegression(**params).fit(x[:6], indices[:6])
    predicted = direct.predict(x[6:])
    proba = direct.predict_proba(x[6:])
    project = tmp_path / "workspace"
    with nirs4all.run(
        [KFold(3), LogisticRegression(**params)], cohort, workspace_path=project,
        save_artifacts=False, save_charts=False, verbose=0,
    ) as result:
        (measured,) = result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)
    with WorkspaceStore.open_readonly(project) as workspace:
        (native,) = [row for row in workspace.iter_prediction_records() if row["prediction_id"] == measured["id"]]
    (loaded,) = Predictions.from_workspace(project).filter_predictions(partition="test", fold_id="final", load_arrays=True)
    assert loaded["id"] == measured["id"]
    assert loaded["metadata"]["physical_sample_id"] == native["sample_ids"] == measured["metadata"]["physical_sample_id"]
    np.testing.assert_array_equal(loaded["sample_indices"], [6, 7])
    axis = loaded["result_metadata"]["dagml_projection"]["classification_axis"]
    assert axis["label_type"] == ("str" if labels.dtype.kind == "U" else "int64")
    assert axis["label_names"] == [str(label) for label in classes]
    assert axis["class_labels"] == [0, 1]
    vocabulary = np.asarray(axis["label_names"], dtype=classes.dtype)
    for field, expected in (("y_true", indices[6:]), ("y_pred", predicted)):
        coded = np.asarray(loaded[field]).ravel()
        np.testing.assert_array_equal(coded, expected)
        np.testing.assert_array_equal(vocabulary[coded.astype(int)], classes[expected], strict=True)
    np.testing.assert_allclose(loaded["y_proba"], proba, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(loaded["y_proba"], measured["y_proba"])
    assert axis == measured["result_metadata"]["dagml_projection"]["classification_axis"]
