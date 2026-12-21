"""Public SDK publication and loading of standalone Core workspace predictions."""

import os
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
from nirs4all_core import native_workspace

import nirs4all

pytestmark = pytest.mark.skipif(not os.environ.get("NIRS4ALL_CORE_CLI"), reason="requires the native Core workspace CLI")


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    project = tmp_path / "predictions"
    native_workspace(project, "create", project_id="standalone-predictions")
    return project


@pytest.fixture
def calibrated() -> nirs4all.PredictResult:
    return nirs4all.calibrate(
        y_true=[0.1, 0.2, 0.4],
        y_pred_calibration=[0.0, 0.0, 0.0],
        calibration_sample_ids=["cal.C", "cal.A", "cal.B"],
        y_pred=[0.1, -0.0],
        prediction_sample_ids=["new.Z", "new.A"],
        coverage=[0.5, 0.875],
        target_name="zinc",
        result_metadata={"campaign": "harvest"},
    ).to_predict_result()


def test_native_workspace_reopens_public_provided_arrays_prediction(workspace, tmp_path):
    ids = ["Thé vert n° 12", "new.A"]
    calibrated = nirs4all.calibrate(
        y_true=[0.1, 0.2, 0.4],
        y_pred_calibration=[0.0, 0.0, 0.0],
        calibration_sample_ids=["cal.C", "cal.A", "cal.B"],
        y_pred=[0.1, -0.0],
        prediction_sample_ids=ids,
        coverage=[0.5, 0.875],
        target_name="zinc",
    ).to_predict_result()
    calibration_id = nirs4all.save_workspace_predict_result(workspace, calibrated, dataset_name="calibrated")

    backup = tmp_path / "backup"
    native_workspace(workspace, "backup", read_only=True, destination=str(backup))
    workspace.rename(tmp_path / "offline")

    restored = nirs4all.load_workspace_predict_result(backup, calibration_id)
    (filtered,) = nirs4all.load_workspace_predict_results(backup, dataset_name="calibrated")
    for result in (restored, filtered):
        assert result.sample_ids == ids
        assert result.shape == (2,)
        assert result.y_pred[0] == 0.1
        assert result.y_pred[1] == 0.0 and np.signbit(result.y_pred[1])
        assert result.interval_coverages == (0.5, 0.875)
        for coverage in result.interval_coverages:
            original, loaded = calibrated.interval(coverage), result.interval(coverage)
            np.testing.assert_array_equal(loaded.lower, original.lower)
            np.testing.assert_array_equal(loaded.upper, original.upper)
            assert loaded.qhat == original.qhat
        assert result.interval(0.5).upper[0] == 0.30000000000000004
        assert np.isposinf(result.interval(0.875).upper).all()
        assert result.conformal_guarantee_status == calibrated.conformal_guarantee_status
        assert result.calibration_replay_source == calibrated.calibration_replay_source
        assert result.calibration_replay_source["route"] == "provided_arrays"

    truth = [0.2, 0.4]
    expected = nirs4all.conformal_metrics(calibrated, y_true=truth, sample_ids=ids)
    observed = nirs4all.conformal_metrics(restored, y_true=truth, sample_ids=ids)
    assert {coverage: asdict(value) for coverage, value in observed.items()} == {coverage: asdict(value) for coverage, value in expected.items()}
    with pytest.raises(ValueError, match="sample_ids must match prediction identities in row order"):
        nirs4all.conformal_metrics(restored, y_true=truth[::-1], sample_ids=ids[::-1])


def test_calibration_evidence_survives_a_second_native_workspace(workspace, calibrated, tmp_path):
    first_id = nirs4all.save_workspace_predict_result(workspace, calibrated, dataset_name="first", metadata={"operator": "lab.A"})
    first = nirs4all.load_workspace_predict_result(workspace, first_id)

    other = tmp_path / "other"
    native_workspace(other, "create", project_id="second-project")
    second_id = nirs4all.save_workspace_predict_result(other, first, dataset_name="second", metadata={"batch": 7})
    workspace.rename(tmp_path / "offline")
    second = nirs4all.load_workspace_predict_result(other, second_id)

    assert second.metadata["operator"] == "lab.A"
    assert second.metadata["batch"] == 7
    for result in (first, second):
        assert result.metadata["result_metadata"] == calibrated.metadata
        assert result.conformal_guarantee_status == calibrated.conformal_guarantee_status
        assert result.sample_ids == ["new.Z", "new.A"]
        assert result.model_name == "zinc"
        np.testing.assert_array_equal(result.y_pred, calibrated.y_pred)
        np.testing.assert_array_equal(np.signbit(result.y_pred), np.signbit(calibrated.y_pred))
        for coverage in calibrated.interval_coverages:
            np.testing.assert_array_equal(result.interval(coverage).lower, calibrated.interval(coverage).lower)
            np.testing.assert_array_equal(result.interval(coverage).upper, calibrated.interval(coverage).upper)
            assert result.interval(coverage).qhat == calibrated.interval(coverage).qhat


def test_altered_calibrated_result_cannot_be_saved(workspace, calibrated):
    prediction_id = nirs4all.save_workspace_predict_result(workspace, calibrated, dataset_name="calibrated")
    catalog = native_workspace(workspace, "list", read_only=True)

    reordered = nirs4all.load_workspace_predict_result(workspace, prediction_id)
    reordered.sample_ids.reverse()
    with pytest.raises(ValueError, match="calibrated_result_fingerprint"):
        nirs4all.save_workspace_predict_result(workspace, reordered)

    relabelled = nirs4all.load_workspace_predict_result(workspace, prediction_id)
    relabelled.metadata["conformal_guarantee_status"]["scope"] = "conditional"
    with pytest.raises(ValueError, match="conflicts with its calibration evidence"):
        nirs4all.save_workspace_predict_result(workspace, relabelled)

    stripped = nirs4all.load_workspace_predict_result(workspace, prediction_id)
    stripped.intervals = {}
    with pytest.raises(ValueError, match="requires its materialized intervals"):
        nirs4all.save_workspace_predict_result(workspace, stripped)

    for source in (calibrated, nirs4all.load_workspace_predict_result(workspace, prediction_id)):
        with pytest.raises(ValueError, match="cannot change a calibrated result"):
            nirs4all.save_workspace_predict_result(workspace, source, result_metadata={"campaign": "other"})
        with pytest.raises(ValueError, match="cannot change a calibrated result"):
            nirs4all.save_workspace_predict_result(workspace, source, metadata={"conformal_guarantee_status": {"status": "active"}})

    assert native_workspace(workspace, "list", read_only=True) == catalog


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("no-calibration", "no stored calibration"),
        ("no-artifact", "require the original evidence"),
        ("artifact-scores", "retained conformal scores"),
        ("sample-order", "calibrated_result_fingerprint"),
        ("shadowed-guarantee", "conflicts with its calibration evidence"),
        ("owner-source", "does not match its conformal artifact"),
        ("owner-target", "does not match its conformal artifact"),
    ],
)
def test_incompatible_sdk_calibration_evidence_is_refused_on_load(workspace, calibrated, change, message):
    prediction_id = nirs4all.save_workspace_predict_result(workspace, calibrated, dataset_name="calibrated")
    record = native_workspace(workspace, "read_prediction", read_only=True, prediction_id=prediction_id)["result"]
    prediction, annotation = deepcopy(record["prediction"]), deepcopy(record["annotation"])
    payload = annotation["payload"]
    if change == "no-calibration":
        prediction["calibration"] = None
    elif change == "no-artifact":
        del payload["result_metadata"]["conformal_artifact"]
    elif change == "artifact-scores":
        payload["result_metadata"]["conformal_artifact"]["scores"] = [0.1, 0.3, 0.4]
    elif change == "sample-order":
        prediction["sample_labels"].reverse()
    elif change == "shadowed-guarantee":
        payload["metadata"]["conformal_guarantee_status"] = {"status": "active"}
    elif change == "owner-source":
        prediction["calibration"]["source"]["fingerprint"] = "0" * 64
    else:
        prediction["target_names"] = ["iron"]
    native_workspace(workspace, "append_prediction", prediction_id="altered", prediction=prediction, annotation=annotation)

    with pytest.raises(ValueError, match=message):
        nirs4all.load_workspace_predict_result(workspace, "altered")
    assert nirs4all.load_workspace_predict_result(workspace, prediction_id).conformal_guarantee_status == calibrated.conformal_guarantee_status


@pytest.mark.parametrize("annotation", [None, {"profile": "other.host.v1", "payload": {"note": "kept"}}], ids=["unannotated", "other-host"])
def test_generic_owner_calibration_loads_without_an_sdk_guarantee(workspace, calibrated, annotation):
    prediction_id = nirs4all.save_workspace_predict_result(workspace, calibrated, dataset_name="calibrated")
    prediction = native_workspace(workspace, "read_prediction", read_only=True, prediction_id=prediction_id)["result"]["prediction"]
    native_workspace(workspace, "append_prediction", prediction_id="generic", prediction=prediction, annotation=annotation)

    generic = nirs4all.load_workspace_predict_result(workspace, "generic")

    assert generic.shape == (2, 1)
    assert generic.interval_coverages == (0.5, 0.875)
    np.testing.assert_array_equal(generic.interval(0.5).upper[:, 0], calibrated.interval(0.5).upper)
    assert generic.conformal_guarantee_status is None
    assert generic.sample_ids is None
    assert generic.metadata["native_prediction"]["calibration"] == prediction["calibration"]
    assert generic.metadata["native_prediction"]["annotation"] == annotation


@pytest.mark.parametrize(
    ("fields", "metadata", "message"),
    [
        ({"y_pred": np.array([2**53 + 1, 1])}, None, "binary64 represents exactly"),
        ({"y_pred": np.array([np.iinfo(np.int64).max, 1])}, None, "binary64 represents exactly"),
        ({"y_pred": np.array([np.iinfo(np.uint64).max, 1], dtype=np.uint64)}, None, "binary64 represents exactly"),
        pytest.param(
            {"y_pred": np.array([1, 2], dtype=np.longdouble) + np.finfo(np.longdouble).eps},
            None,
            "binary64 represents exactly",
            marks=pytest.mark.skipif(np.finfo(np.longdouble).eps == np.finfo(np.float64).eps, reason="longdouble is binary64 on this platform"),
        ),
        ({"y_pred": np.ma.masked_array([0.1, 0.2], mask=[False, True])}, None, "masked"),
        ({"y_pred": np.array([0.1, 0.2]), "sample_indices": np.ma.masked_array([3, 4], mask=[False, True])}, None, "unmasked"),
        ({"y_pred": np.array([0.1, 0.2]), "sample_indices": np.array([2**63, 1], dtype=np.uint64)}, None, "int64"),
        ({"y_pred": np.array([0.1, 0.2])}, {"lot": 2**64}, "integer is outside"),
    ],
    ids=["int64", "int64-max", "uint64-max", "longdouble", "masked-points", "masked-indices", "uint64-index", "metadata-integer"],
)
def test_values_that_native_storage_would_change_are_refused(workspace, fields, metadata, message):
    catalog = native_workspace(workspace, "list", read_only=True)

    with pytest.raises(ValueError, match=message):
        nirs4all.save_workspace_predict_result(workspace, nirs4all.PredictResult(**fields), metadata=metadata)

    assert native_workspace(workspace, "list", read_only=True) == catalog


@pytest.mark.parametrize(
    "y_pred",
    [
        np.array([2**53, -3]),
        np.array([0.1, -2.5], dtype=np.float32),
        np.array([0.5, -2.5], dtype=np.longdouble),
        np.ma.masked_array([0.1, 0.2], mask=[False, False]),
    ],
    ids=["int64", "float32", "longdouble", "nothing-masked"],
)
def test_exactly_representable_values_are_preserved(workspace, y_pred):
    lots = [2**64 - 1, -(2**63)]
    prediction_id = nirs4all.save_workspace_predict_result(workspace, nirs4all.PredictResult(y_pred=y_pred), metadata={"lots": lots})

    restored = nirs4all.load_workspace_predict_result(workspace, prediction_id)

    assert restored.y_pred.dtype == np.float64
    assert restored.y_pred.tolist() == y_pred.tolist()
    assert restored.metadata["lots"] == lots


def test_native_workspace_loads_plain_predictions_by_id_and_dataset(workspace):
    plain = nirs4all.PredictResult(y_pred=np.array([9.0, 4.0]), sample_ids=["plain.Z", "plain.A"])
    plain_id = nirs4all.save_workspace_predict_result(workspace, plain, dataset_name="points")
    positional = nirs4all.PredictResult(y_pred=np.array([2.0, 1.0]), sample_indices=np.array([19, 4]))
    positional_id = nirs4all.save_workspace_predict_result(workspace, positional, dataset_name="positions")

    plain_restored = nirs4all.load_workspace_predict_result(workspace, plain_id)
    (plain_filtered,) = nirs4all.load_workspace_predict_results(workspace, dataset_name="points")
    for result in (plain_restored, plain_filtered):
        assert result.sample_ids == ["plain.Z", "plain.A"]
        np.testing.assert_array_equal(result.y_pred, [9.0, 4.0])
        assert result.interval_coverages == ()
        assert result.conformal_guarantee_status is None
    positional_restored = nirs4all.load_workspace_predict_result(workspace, positional_id)
    np.testing.assert_array_equal(positional_restored.y_pred, positional.y_pred)
    np.testing.assert_array_equal(positional_restored.sample_indices, [19, 4])
    assert positional_restored.sample_ids is None
    assert len(nirs4all.load_workspace_predict_results(workspace)) == 2
    assert nirs4all.load_workspace_predict_results(workspace, dataset_name="unrelated") == []
    with pytest.raises(KeyError):
        nirs4all.load_workspace_predict_result(workspace, "unknown.prediction")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"X": [[1.0]]}, r"row|sample_ids"),
        ({"result_metadata": {"sample_ids": ["new.A", "new.Z"]}}, "sample_ids|identit"),
        ({"partition": "validation"}, "partition"),
    ],
    ids=["misaligned-replay-matrix", "conflicting-sample-order", "unsupported-partition"],
)
def test_ineligible_native_prediction_leaves_catalog_unchanged(workspace, kwargs, message):
    result = nirs4all.PredictResult(y_pred=np.array([0.1, 0.2]), sample_ids=["new.Z", "new.A"])
    original_catalog = native_workspace(workspace, "list", read_only=True)
    original_files = sorted(path.relative_to(workspace) for path in workspace.rglob("*") if path.is_file())

    with pytest.raises(ValueError, match=message):
        nirs4all.save_workspace_predict_result(workspace, result, dataset_name="refused", **kwargs)

    assert native_workspace(workspace, "list", read_only=True) == original_catalog
    assert sorted(path.relative_to(workspace) for path in workspace.rglob("*") if path.is_file()) == original_files


def test_grouped_calibration_cannot_publish_as_ungrouped_native_result(workspace):
    grouped = nirs4all.calibrate(
        y_true=[1.0, 2.0, 3.0, 4.0],
        y_pred_calibration=[0.9, 1.8, 2.5, 3.4],
        calibration_sample_ids=["cal.A", "cal.B", "cal.C", "cal.D"],
        y_pred=[10.0, 20.0],
        prediction_sample_ids=["new.B", "new.A"],
        group_by="group",
        calibration_groups=["a", "a", "b", "b"],
        prediction_groups=["a", "b"],
        coverage=0.5,
    ).to_predict_result()
    original_catalog = native_workspace(workspace, "list", read_only=True)
    original_files = sorted(path.relative_to(workspace) for path in workspace.rglob("*") if path.is_file())

    with pytest.raises(ValueError, match="group|marginal"):
        nirs4all.save_workspace_predict_result(workspace, grouped, dataset_name="grouped")

    assert native_workspace(workspace, "list", read_only=True) == original_catalog
    assert sorted(path.relative_to(workspace) for path in workspace.rglob("*") if path.is_file()) == original_files


def test_native_workspace_reopens_owner_multitarget_prediction(workspace):
    # Essential inputs of the Core standalone_prediction.json parity fixture.
    points = [[0.1, -1.25], [-0.5, 0.5], [-0.0, 0.0]]
    labels = ["Thé vert n° 12", "new.A", "new.C"]
    targets = ["zinc", "acidity"]
    calibration = {
        "authority": "host_declared",
        "source": {
            "profile": "fixture.absolute-residual-table.v1",
            "fingerprint": "72d67f47219f780c0ad72d8468a732fbbe993c82a4a66cf89f98f81aac565353",
        },
        "method": "split_absolute_residual",
        "unit": "physical_sample",
        "interval_arithmetic": "binary64_point_minus_plus_radius",
        "calibration_sample_count": 3,
        "multi_target_policy": "marginal",
        "small_sample_policy": "unbounded",
        "quantiles": [{"coverage": 0.5, "radii": [0.2, 0.5]}, {"coverage": 0.875, "radii": None}],
    }
    finite_bounds = {
        "lower": [[-0.1, -1.75], [-0.7, 0.0], [-0.2, -0.5]],
        "upper": [[0.30000000000000004, -0.75], [-0.3, 1.0], [0.2, 0.5]],
    }
    annotation = {"profile": "fixture.v1", "payload": {"dataset": "tea", "provenance": ["provided_arrays"]}}
    native_workspace(
        workspace, "append_prediction", prediction_id="batch.1",
        prediction={"schema_version": 1, "target_names": targets, "sample_labels": labels, "points": points, "calibration": calibration},
        annotation=annotation,
        bounds=[{"coverage": 0.5, "bounds": finite_bounds}, {"coverage": 0.875, "bounds": None}],
    )

    loaded = nirs4all.load_workspace_predict_result(workspace, "batch.1")
    (listed,) = nirs4all.load_workspace_predict_results(workspace)
    for result in (loaded, listed):
        assert result.shape == (3, 2)
        np.testing.assert_array_equal(result.y_pred.view(np.uint64), np.asarray(points, dtype=np.float64).view(np.uint64))
        assert result.interval_coverages == (0.5, 0.875)
        finite = result.interval(0.5)
        np.testing.assert_array_equal(finite.qhat, [[0.2, 0.5]])
        np.testing.assert_array_equal(finite.lower, finite_bounds["lower"])
        np.testing.assert_array_equal(finite.upper, finite_bounds["upper"])
        unbounded = result.interval(0.875)
        assert np.isscalar(unbounded.qhat) and np.isposinf(unbounded.qhat)
        np.testing.assert_array_equal(unbounded.lower, np.full((3, 2), -np.inf))
        np.testing.assert_array_equal(unbounded.upper, np.full((3, 2), np.inf))
        assert result.conformal_guarantee_status is None
        assert result.sample_ids is None
        evidence = result.metadata["native_prediction"]
        assert evidence["sample_labels"] == labels
        assert evidence["target_names"] == targets
        assert evidence["annotation"] == annotation
        assert evidence["calibration"] == calibration


def test_loaded_publication_preserves_native_provenance_in_another_workspace(workspace, tmp_path):
    provenance = {
        "dataset_name": "harvest",
        "model_classname": "sklearn.linear_model.Ridge",
        "metric": "rmse",
        "n_features": 7,
    }
    original = nirs4all.PredictResult(y_pred=np.array([9.0, 4.0]), model_name="Ridge", sample_ids=["lot.Z", "lot.A"])
    first_id = nirs4all.save_workspace_predict_result(workspace, original, **provenance)
    first = nirs4all.load_workspace_predict_result(workspace, first_id)

    other = tmp_path / "other-project"
    native_workspace(other, "create", project_id="second-provenance-project")
    second_id = nirs4all.save_workspace_predict_result(other, first)
    second = nirs4all.load_workspace_predict_result(other, second_id)
    (second_filtered,) = nirs4all.load_workspace_predict_results(other, dataset_name=provenance["dataset_name"])

    for result in (first, second, second_filtered):
        assert {field: result.metadata["native_prediction"][field] for field in provenance} == provenance
        assert result.sample_ids == original.sample_ids
        np.testing.assert_array_equal(result.y_pred, original.y_pred)


def test_native_workspace_preserves_random_binary64_prediction_bits(workspace):
    points = np.random.default_rng(0).normal(size=10_000)
    prediction_id = nirs4all.save_workspace_predict_result(workspace, nirs4all.PredictResult(y_pred=points))
    restored = nirs4all.load_workspace_predict_result(workspace, prediction_id)

    assert restored.y_pred.dtype == np.float64 and restored.shape == (10_000,)
    np.testing.assert_array_equal(restored.y_pred.view(np.uint64), points.view(np.uint64))


def test_standalone_prediction_initializes_native_project_after_validation(tmp_path, calibrated):
    destination = tmp_path / "fresh"
    with pytest.raises(ValueError, match="partition"):
        nirs4all.save_workspace_predict_result(destination, calibrated, partition="validation")
    assert not destination.exists()

    prediction_id = nirs4all.save_workspace_predict_result(destination, calibrated)
    assert (destination / "catalog.sqlite").is_file()
    assert not (destination / "store.sqlite").exists()
    receipt = native_workspace(destination, "read_predictions", prediction_id=prediction_id, read_only=True)
    (native,) = receipt["result"]
    assert native["prediction"]["sample_labels"] == calibrated.sample_ids
    restored = nirs4all.load_workspace_predict_result(destination, prediction_id)
    np.testing.assert_array_equal(restored.y_pred, calibrated.y_pred)
    assert restored.conformal_guarantee_status == calibrated.conformal_guarantee_status
    for coverage in calibrated.interval_coverages:
        np.testing.assert_array_equal(restored.interval(coverage).lower, calibrated.interval(coverage).lower)
        np.testing.assert_array_equal(restored.interval(coverage).upper, calibrated.interval(coverage).upper)


def test_standalone_io_attachment_keeps_matrix_roles_axes_and_bits(workspace, tmp_path):
    from nirs4all_io import Dataset

    ids = ["lot.Z", "Thé vert n° 12", "lot.A"]
    points = nirs4all.PredictResult(y_pred=np.array([0.1, -0.0, 0.3]), sample_ids=ids)
    features = np.array([[-0.0, 0.1], [1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    spectra = np.array([[-0.0, 0.1, 0.2], [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64)
    dataset = Dataset.from_sources(
        {"X": features, "spectra": spectra}, sample_ids=ids,
        feature_names={"X": ["adjusted-a", "adjusted-b"]},
        axis_units={"spectra": {"wavelength": "nm"}},
        axis_coordinates={"spectra": {"wavelength": [725, 750, 775]}},
    )
    prediction_id = nirs4all.save_workspace_predict_result(workspace, points, input_dataset=dataset)
    backup = tmp_path / "input-backup"
    native_workspace(workspace, "backup", read_only=True, destination=str(backup))
    restored = nirs4all.load_workspace_predict_result(backup, prediction_id)
    assert restored.sample_ids == ids
    for name, expected, bits in (("X", features, np.uint32), ("spectra", spectra, np.uint64)):
        actual = restored.metadata[name]
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual.view(bits), expected.view(bits))
    assert restored.metadata["native_prediction"]["n_features"] == features.shape[1]
    (owner,) = native_workspace(backup, "read_predictions", prediction_id=prediction_id, read_only=True)["result"]
    restored_io = Dataset.from_dict(owner["input_dataset"])
    assert restored_io.multimodal.sources["spectra"].axis_coordinates["wavelength"] == (725, 750, 775)
    assert restored_io.multimodal.sources["spectra"].axis_units["wavelength"] == "nm"
    assert restored_io.multimodal.sources["X"].feature_names == ("adjusted-a", "adjusted-b")

    before = native_workspace(workspace, "list", read_only=True)
    with pytest.raises(ValueError, match="exact order"):
        nirs4all.save_workspace_predict_result(workspace, points, input_dataset=dataset.take(ids[::-1]))
    assert native_workspace(workspace, "list", read_only=True) == before


def test_standalone_anonymous_matrix_keeps_only_local_attachment_ids(workspace):
    result = nirs4all.PredictResult(y_pred=np.array([0.1, 0.2]), sample_indices=np.array([9, 2]))
    values = np.array([[1.0, 2.0], [3.0, 4.0]])
    prediction_id = nirs4all.save_workspace_predict_result(workspace, result, X=values)
    (native,) = native_workspace(workspace, "read_predictions", prediction_id=prediction_id, read_only=True)["result"]
    assert native["prediction"]["sample_labels"] is None
    local_labels = native["input_dataset"]["dataset"]["sample_ids"]
    assert len(set(local_labels)) == len(result)
    restored = nirs4all.load_workspace_predict_result(workspace, prediction_id)
    assert restored.sample_ids is None
    np.testing.assert_array_equal(restored.sample_indices, [9, 2])
    np.testing.assert_array_equal(restored.metadata["X"], values)


@pytest.mark.parametrize("names", [["Acide", "Doux", "Équilibré"], [-(2**63), 2**53 + 1, 2**63 - 1]])
def test_standalone_classification_preserves_actual_labels_and_probability_order(workspace, names):
    ids = ["lot.Z", "Thé vert n° 12"]
    result = nirs4all.PredictResult(y_pred=np.array([[names[1]], [names[0]]]), sample_ids=ids)
    vocabulary = {"schema_version": 1, "class_labels": [0, 1, 2], "label_names": names}
    probabilities = {"class_ids": [2, 0, 1], "values": [[0.6, 0.1, 0.3], [0.0, 0.9, 0.1]]}
    publish = {"task_type": "multiclass_classification", "class_vocabulary": vocabulary, "observed_class_ids": [2, 0], "probabilities": probabilities}
    before = native_workspace(workspace, "list", read_only=True)
    unknown = nirs4all.PredictResult(y_pred=np.array([None, names[0]], dtype=object), sample_ids=ids)
    with pytest.raises(ValueError, match="class label"):
        nirs4all.save_workspace_predict_result(workspace, unknown, **publish)
    assert native_workspace(workspace, "list", read_only=True) == before
    prediction_id = nirs4all.save_workspace_predict_result(workspace, result, **publish)
    (native,) = native_workspace(workspace, "read_predictions", prediction_id=prediction_id, read_only=True)["result"]
    assert native["intervals"] is None
    assert native["prediction"]["predicted_class_ids"] == [1, 0]
    restored = nirs4all.load_workspace_predict_result(workspace, prediction_id)
    assert restored.sample_ids == ids
    assert restored.shape == (2, 1)
    np.testing.assert_array_equal(restored.y_pred, result.y_pred)
    evidence = restored.metadata["native_prediction"]["classification"]
    assert evidence["vocabulary"] == vocabulary
    assert evidence["observed_class_ids"] == [2, 0]
    assert evidence["probabilities"] == probabilities
    assert restored.metadata["result_metadata"]["task_type"] == "multiclass_classification"
    assert restored.intervals == {}
    assert restored.conformal_guarantee_status is None
