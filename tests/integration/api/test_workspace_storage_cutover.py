"""Preserve scientific prediction evidence across native project snapshots."""

import base64
import io

import numpy as np
import polars as pl
import pytest
from nirs4all_core import import_workspace, native_workspace, open_workspace
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data import SpectroDataset
from nirs4all.pipeline.storage.prediction_export import export_prediction_arrays


def _backup_and_restore(project, tmp_path):
    with open_workspace(project) as workspace:
        archive = workspace.export(tmp_path / "backup.n4w")
    restored = tmp_path / "restored"
    with import_workspace(archive, restored):
        pass
    return restored


@pytest.mark.parametrize(
    "labels",
    [["Acide", "Doux", "Équilibré"], [-(2**63), 2**53 + 1, 2**63 - 1]],
    ids=["unicode", "wide-int64"],
)
def test_standalone_backup_preserves_typed_labels_and_aligned_arrays(tmp_path, labels):
    project = tmp_path / "source"
    native_workspace(project, "create", project_id="typed-evidence")
    ids = ["lot.Z", "Thé vert n° 12"]
    predicted = np.asarray([[labels[1]], [labels[0]]])
    x = np.asarray([[10.0, 20.0], [30.0, 40.0]])
    spectra = np.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    result = nirs4all.PredictResult(y_pred=predicted, sample_ids=ids)
    vocabulary = {"schema_version": 1, "class_labels": [0, 1, 2], "label_names": labels}
    probabilities = {"class_ids": [2, 0, 1], "values": [[0.6, 0.1, 0.3], [0.0, 0.9, 0.1]]}
    prediction_id = nirs4all.save_workspace_predict_result(
        project,
        result,
        X=x,
        spectra=spectra,
        metadata={"instrument": "spectrometer-2"},
        task_type="multiclass_classification",
        class_vocabulary=vocabulary,
        observed_class_ids=[2, 0],
        probabilities=probabilities,
    )

    restored = nirs4all.load_workspace_predict_result(_backup_and_restore(project, tmp_path), prediction_id)
    assert restored.sample_ids == ids
    assert restored.shape == (2, 1)
    assert restored.y_pred.dtype == predicted.dtype
    np.testing.assert_array_equal(restored.y_pred, predicted)
    np.testing.assert_array_equal(restored.metadata["X"], x)
    np.testing.assert_array_equal(restored.metadata["spectra"], spectra)
    assert restored.metadata["instrument"] == "spectrometer-2"
    evidence = restored.metadata["native_prediction"]["classification"]
    assert evidence["vocabulary"] == vocabulary
    assert evidence["observed_class_ids"] == [2, 0]
    assert evidence["probabilities"] == probabilities


def test_backup_keeps_linked_and_standalone_multioutput_predictions_distinct(tmp_path):
    project = tmp_path / "source"
    native_workspace(project, "create", project_id="multioutput-evidence")
    rng = np.random.default_rng(42)
    x = rng.normal(size=(24, 4)).astype(np.float32)
    y = np.column_stack((x[:, 0] + x[:, 1] ** 2, 2 * x[:, 2] - x[:, 3]))
    dataset = SpectroDataset("two-targets")
    dataset.set_task_type("regression")
    dataset.add_samples(x[:-2], {"partition": "train"})
    dataset.add_samples(x[-2:], {"partition": "test"})
    dataset.add_targets(y)
    with nirs4all.run(
        [KFold(2), Ridge()], dataset, workspace_path=project, engine="dag-ml",
        save_artifacts=False, save_charts=False, verbose=0,
    ) as result:
        (evaluation,) = [
            row for row in result.predictions.to_dicts()
            if row["partition"] == "test" and row["fold_id"] == "final"
        ]
    evaluated = evaluation["y_pred"]
    assert evaluated.shape == (2, 2)
    assert not np.array_equal(evaluated, evaluated.T)
    expected = Ridge().fit(x[:-2], y[:-2]).predict(x[-2:])
    np.testing.assert_allclose(evaluated, expected, rtol=1e-5, atol=1e-6)

    ids = ["hold.2", "hold.1"]
    standalone = nirs4all.PredictResult(y_pred=evaluated[::-1], sample_ids=ids)
    standalone_id = nirs4all.save_workspace_predict_result(project, standalone)
    restored = _backup_and_restore(project, tmp_path)
    linked_result = nirs4all.load_workspace_predict_result(restored, evaluation["id"])
    standalone_result = nirs4all.load_workspace_predict_result(restored, standalone_id)

    assert linked_result.shape == standalone_result.shape == (2, 2)
    assert linked_result.metadata["native_prediction"]["partition"] == "test"
    (standalone_record,) = native_workspace(restored, "list", read_only=True)["result"]["predictions"]
    assert standalone_record["profile"] == "dag-ml.standalone-regression-prediction.v1"
    assert linked_result.metadata["native_prediction"]["target_names"] == evaluation["result_metadata"]["dagml_projection"]["target_names"]
    np.testing.assert_array_equal(linked_result.sample_indices, evaluation["sample_indices"])
    np.testing.assert_array_equal(linked_result.y_pred, evaluated)
    np.testing.assert_array_equal(linked_result.metadata["y_true"], y[-2:])
    assert standalone_result.sample_ids == ids
    np.testing.assert_array_equal(standalone_result.y_pred, evaluated[::-1])

    export = export_prediction_arrays(str(restored), {"format": "parquet", "partition": "test"})
    table = pl.read_parquet(io.BytesIO(base64.b64decode(export["content_base64"])))
    assert evaluation["id"] in table["prediction_id"]
    assert standalone_id not in table["prediction_id"]
