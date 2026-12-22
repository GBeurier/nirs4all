"""Runtime classification hints must not become sklearn constructor arguments."""

from types import SimpleNamespace

import numpy as np
from nirs4all_core import native_workspace
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression

import nirs4all
from nirs4all.controllers.models.factory import ModelFactory
from nirs4all.workspace.store import WorkspaceStore


def _classifier():
    return StackingClassifier(
        estimators=[("linear", LogisticRegression()), ("tree", RandomForestClassifier(n_estimators=3, max_depth=2, random_state=6))],
        final_estimator=LogisticRegression(), cv=2,
    )


def test_meta_estimator_filters_runtime_hints_and_preserves_nested_parameters():
    model = _classifier()
    rebuilt = ModelFactory.build_single_model(
        {"model_instance": model}, SimpleNamespace(is_classification=True, num_classes=2),
        force_params={"final_estimator__C": .25},
    )
    assert isinstance(rebuilt, StackingClassifier)
    assert rebuilt.get_params()["final_estimator__C"] == .25
    assert [name for name, _ in rebuilt.estimators] == ["linear", "tree"]
    assert "num_classes" not in rebuilt.get_params()


def test_real_stacking_classifier_pipeline(tmp_path):
    X = np.random.default_rng(54).normal(size=(48, 4))
    y = (X[:, 0] > 0).astype(int)
    # The public tuple route uses float32 SpectroDataset features.
    reference = _classifier().fit(X[:40].astype(np.float32), y[:40])
    expected = reference.predict(X[40:].astype(np.float32))
    probabilities = reference.predict_proba(X[40:].astype(np.float32))

    project = tmp_path / "workspace"
    native_workspace(project, "create", project_id="stacking-classifier")
    with nirs4all.run([_classifier()], (X, y, {"train": 40}), engine="dag-ml", workspace_path=project,
                      verbose=0, save_charts=False, refit=False) as result:
        row, = result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)
        assert len(row["y_pred"]) == 8
        assert set(np.asarray(row["y_pred"]).ravel()) <= {0, 1}
        np.testing.assert_array_equal(np.asarray(row["y_pred"]).ravel(), expected)
        sample_ids = row["metadata"]["physical_sample_id"]

    with WorkspaceStore.open_readonly(project) as workspace:
        restored = workspace.get_prediction(row["id"], load_arrays=True)
    np.testing.assert_array_equal(restored["sample_indices"], np.arange(40, 48))
    np.testing.assert_array_equal(restored["y_true"].ravel(), y[40:])
    np.testing.assert_array_equal(restored["y_pred"].ravel(), expected)
    np.testing.assert_allclose(restored["y_proba"], probabilities, rtol=0, atol=1e-12)
    axis = restored["result_metadata"]["dagml_projection"]["classification_axis"]
    assert axis["class_labels"] == [0, 1]
    assert restored["sample_ids"] == sample_ids
