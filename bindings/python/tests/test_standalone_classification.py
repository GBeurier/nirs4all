"""Public native workspace receipts for standalone class and dataset-bound results."""

import os

import pytest
from nirs4all_core._native_workspace import native_workspace

pytestmark = pytest.mark.skipif(
    not os.environ.get("NIRS4ALL_CORE_CLI"), reason="native CLI required"
)

CLASSIFICATION = "dag-ml.standalone-classification-prediction.v1"
REGRESSION = "dag-ml.standalone-regression-prediction.v1"
SAMPLE_IDS = ["lot.Z", "lot.A", "lot.é"]


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    for name in ("N4M_LIBRARY_PATH", "N4M_LIB_PATH", "DAGML_NATIVE_LIBRARY"):
        monkeypatch.delenv(name, raising=False)
    root = tmp_path / "workspace"
    native_workspace(root, "create", project_id="standalone-inputs")
    return root


def class_block(names):
    return {
        "schema_version": 1,
        "target_name": "species",
        "sample_labels": SAMPLE_IDS.copy(),
        "vocabulary": {
            "schema_version": 1,
            "class_labels": [0, 1, 2],
            "label_names": names,
        },
        "predicted_class_ids": [0, 1, 2],
        "observed_class_ids": [1, 1, 0],
        "probabilities": {
            # Physical columns are in a different order than the signed vocabulary.
            "class_ids": [2, 0, 1],
            "values": [
                [0.125, 0.75, 0.125],
                [0.0625, 0.125, 0.8125],
                [0.875, 0.0625, 0.0625],
            ],
        },
    }


def test_untagged_regression_keeps_original_object_and_summary(workspace):
    """Pin the bytes and summary measured before classification support."""
    receipt = native_workspace(
        workspace,
        "append_prediction",
        prediction_id="legacy.point",
        prediction={
            "schema_version": 1,
            "target_names": ["mass"],
            "sample_labels": ["lot.B", "lot.A"],
            "points": [[1.5], [-0.0]],
        },
    )
    assert receipt["result"] == {
        "prediction_id": "legacy.point",
        "profile": REGRESSION,
        "coverages": [],
        "sample_count": 2,
        "target_count": 1,
        "validation_level": "host_declared",
        "result_fingerprint": "d470e6af5f5a57c8e165324c8995615aa522b09b08058e2d9562c1d021978d65",
        "sha256": "8c03a1134a5169906df50635317626286762fd8e18e9673efbeebe435c2d55c5",
    }


@pytest.mark.parametrize(
    "names",
    [["blé", "orge", "épeautre"], [-(2**63), 17, 2**63 - 1]],
    ids=["utf8", "int64"],
)
def test_classification_receipt_keeps_vocabulary_columns_and_revision(
    workspace, names, tmp_path
):
    block = class_block(names)
    request = {
        "profile": CLASSIFICATION,
        "prediction_id": "crop.1",
        "prediction": block,
    }
    first = native_workspace(
        workspace, "append_prediction", expected_revision=0, **request
    )
    assert first["revision"] == 1
    (summary,) = native_workspace(workspace, "list", read_only=True)["result"][
        "predictions"
    ]
    assert summary["profile"] == CLASSIFICATION
    assert summary["prediction_id"] == request["prediction_id"]
    assert summary["sample_count"] == 3
    batch = native_workspace(
        workspace, "read_predictions", expected_revision=1, read_only=True
    )
    (stored,) = batch["result"]
    assert stored["prediction_id"] == request["prediction_id"]
    assert stored["result_fingerprint"] == summary["result_fingerprint"]
    assert stored["prediction"] == block
    assert (
        native_workspace(
            workspace, "read_predictions", prediction_id="missing", read_only=True
        )["result"]
        == []
    )

    retry = native_workspace(
        workspace, "append_prediction", expected_revision=1, **request
    )
    assert retry["revision"] == first["revision"]
    with pytest.raises(RuntimeError, match="identity_conflict"):
        native_workspace(
            workspace,
            "append_prediction",
            **(request | {"prediction": block | {"observed_class_ids": [1, 1, 2]}}),
        )
    with pytest.raises(RuntimeError, match="revision_conflict"):
        native_workspace(workspace, "append_prediction", expected_revision=0, **request)
    with pytest.raises(RuntimeError, match="revision_conflict"):
        native_workspace(
            workspace, "read_predictions", expected_revision=0, read_only=True
        )

    archive = tmp_path / "classification.n4w"
    fresh = tmp_path / "restored"
    native_workspace(
        workspace, "pack", destination=str(archive), expected_revision=1, read_only=True
    )
    workspace.rename(tmp_path / "offline")
    native_workspace(fresh, "unpack", archive=str(archive))
    assert native_workspace(fresh, "read_predictions", read_only=True) == batch
    assert (
        native_workspace(fresh, "verify_objects", read_only=True)["result"][
            "object_count"
        ]
        == 1
    )


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("vocabulary", "label_names", ["orge", "blé", "épeautre"]),
        ("vocabulary", "label_names", ["blé", 17, "épeautre"]),
        ("vocabulary", "class_labels", [0, 2, 1]),
        (None, "predicted_class_ids", [0, 1, 3]),
        (None, "observed_class_ids", [0, 1]),
        ("probabilities", "class_ids", [2, 0, 0]),
        ("probabilities", "class_ids", [2, 0]),
        (
            "probabilities",
            "values",
            [[0.125, 0.75], [0.0625, 0.125, 0.8125], [0.875, 0.0625, 0.0625]],
        ),
        (
            "probabilities",
            "values",
            [[-0.125, 1.0, 0.125], [0.0625, 0.125, 0.8125], [0.875, 0.0625, 0.0625]],
        ),
    ],
)
def test_classification_refuses_malformed_vocabulary_labels_and_probabilities(
    workspace, section, field, value
):
    block = class_block(["blé", "orge", "épeautre"])
    (block if section is None else block[section])[field] = value
    with pytest.raises(RuntimeError, match="class|vocabulary|probabilit"):
        native_workspace(
            workspace,
            "append_prediction",
            prediction_id="invalid",
            profile=CLASSIFICATION,
            prediction=block,
        )
    batch = native_workspace(workspace, "read_predictions", read_only=True)
    assert batch["revision"] == 0
    assert batch["result"] == []


@pytest.fixture
def input_dataset():
    io = pytest.importorskip("nirs4all_io")

    def dataset(sample_ids):
        return io.Dataset.from_sources(
            {"spectra": [[0.125, 0.75], [0.5, 0.25], [0.875, 0.375]]},
            sample_ids=sample_ids,
            representations={"spectra": "signal_1d"},
            axis_units={"spectra": {"wavelength": "nm"}},
            axis_coordinates={"spectra": {"wavelength": [1100.0, 1200.0]}},
            feature_names={"spectra": ["band-short", "band-long"]},
        ).to_dict()

    return dataset


@pytest.mark.parametrize(
    "classification", [True, False], ids=["classification", "untagged-regression"]
)
def test_io_dataset_attachment_binds_exact_sample_order(
    workspace, input_dataset, classification, tmp_path
):
    if classification:
        block = class_block(["blé", "orge", "épeautre"])
        request = {"profile": CLASSIFICATION}
    else:
        block = {
            "schema_version": 1,
            "sample_labels": SAMPLE_IDS.copy(),
            "target_names": ["zinc"],
            "points": [[0.125], [-0.5], [0.875]],
            "calibration": None,
        }
        request = {}
    request.update(prediction_id="attached", prediction=block)
    payload = input_dataset(SAMPLE_IDS)
    receipt = native_workspace(
        workspace, "append_prediction", input_dataset=payload, **request
    )
    assert receipt["result"]["profile"] == (
        CLASSIFICATION if classification else REGRESSION
    )
    batch = native_workspace(workspace, "read_predictions", read_only=True)
    (stored,) = batch["result"]
    assert stored["prediction"] == block
    assert stored["input_dataset"] == payload
    assert stored["input_dataset"]["dataset"]["sample_ids"] == SAMPLE_IDS
    changed_values = input_dataset(SAMPLE_IDS)
    changed_values["dataset"]["sources"][0]["array"]["values"][0][0] = 0.25
    with pytest.raises(RuntimeError, match="identity_conflict"):
        native_workspace(
            workspace, "append_prediction", input_dataset=changed_values, **request
        )
    for changed_ids in (
        [SAMPLE_IDS[1], SAMPLE_IDS[0], SAMPLE_IDS[2]],
        [SAMPLE_IDS[0], SAMPLE_IDS[1], "lot.other"],
    ):
        with pytest.raises(RuntimeError, match="sample|order|identit"):
            native_workspace(
                workspace,
                "append_prediction",
                input_dataset=input_dataset(changed_ids),
                **(request | {"prediction_id": "wrong-sample-ids"}),
            )

    duplicated = input_dataset(SAMPLE_IDS)
    duplicates = [SAMPLE_IDS[0], SAMPLE_IDS[0], SAMPLE_IDS[2]]
    duplicated["dataset"]["sample_ids"] = duplicates
    duplicated["dataset"]["sources"][0]["sample_ids"] = duplicates
    with pytest.raises(RuntimeError, match="Duplicate identities"):
        native_workspace(
            workspace,
            "append_prediction",
            input_dataset=duplicated,
            **(request | {"prediction_id": "duplicate-sample-ids"}),
        )

    invalid_axis = input_dataset(SAMPLE_IDS)
    invalid_axis["dataset"]["sources"][0]["axis_coordinates"]["wavelength"] = [1100.0]
    with pytest.raises(RuntimeError, match="Coordinate values/length mismatch"):
        native_workspace(
            workspace,
            "append_prediction",
            input_dataset=invalid_axis,
            **(request | {"prediction_id": "invalid-axis"}),
        )
    assert native_workspace(workspace, "read_predictions", read_only=True) == batch
    archive = tmp_path / "attached.n4w"
    restored = tmp_path / "restored"
    native_workspace(workspace, "pack", destination=str(archive), read_only=True)
    native_workspace(restored, "unpack", archive=str(archive))
    assert native_workspace(restored, "read_predictions", read_only=True) == batch
