"""Conformance for SDK-independent prediction rows in a native workspace."""

import hashlib
import json
import math
import os
from copy import deepcopy
from pathlib import Path

import pytest
from nirs4all_core import native_workspace

pytestmark = pytest.mark.skipif(
    not os.environ.get("NIRS4ALL_CORE_CLI"), reason="native CLI required"
)


@pytest.fixture
def prediction_case():
    fixture = (
        Path(__file__).resolve().parents[3]
        / "tests/parity/fixtures/standalone_prediction.json"
    )
    return json.loads(fixture.read_bytes())


@pytest.fixture
def project(tmp_path, monkeypatch):
    for name in ("N4M_LIBRARY_PATH", "N4M_LIB_PATH", "DAGML_NATIVE_LIBRARY"):
        monkeypatch.delenv(name, raising=False)
    root = tmp_path / "workspace"
    native_workspace(root, "create", project_id="conformal")
    return root


def request_from(case):
    return {
        key: case[key]
        for key in ("prediction_id", "prediction", "bounds", "annotation")
    }


def test_read_verified_prediction_after_backup(project, prediction_case, tmp_path):
    request = request_from(prediction_case)
    receipt = native_workspace(project, "append_prediction", **request)
    assert receipt["revision"] == 1

    view = native_workspace(project, "list", read_only=True)
    (summary,) = view["result"]["predictions"]
    assert summary["prediction_id"] == request["prediction_id"]
    assert summary["profile"] == prediction_case["profile"]
    assert summary["sample_count"] == 3 and summary["target_count"] == 2
    assert summary["coverages"] == [0.5, 0.875]
    assert summary["validation_level"] == "host_declared"
    for field in ("result_fingerprint", "sha256"):
        assert len(summary[field]) == 64
        assert all(char in "0123456789abcdef" for char in summary[field])

    contents = (project / "objects" / summary["sha256"]).read_bytes()
    assert hashlib.sha256(contents).hexdigest() == summary["sha256"]
    object_document = json.loads(contents)
    assert "bounds" not in object_document and "intervals" not in object_document
    checked = native_workspace(project, "verify_objects", read_only=True)
    assert checked["revision"] == 1
    assert checked["result"] == {"object_count": 1, "total_bytes": len(contents)}

    backup = tmp_path / "backup"
    assert (
        native_workspace(project, "backup", destination=str(backup), read_only=True)[
            "revision"
        ]
        == 1
    )
    project.rename(tmp_path / "offline")
    assert native_workspace(backup, "list", read_only=True) == view
    assert native_workspace(backup, "verify_objects", read_only=True) == checked

    loaded = native_workspace(
        backup,
        "read_prediction",
        prediction_id=request["prediction_id"],
        read_only=True,
    )
    assert loaded["revision"] == 1
    assert loaded["result"] == {
        "prediction_id": request["prediction_id"],
        "prediction": request["prediction"],
        "result_fingerprint": summary["result_fingerprint"],
        "intervals": request["bounds"],
        "annotation": request["annotation"],
    }
    assert loaded["result"]["prediction"]["sample_labels"][0] == "Thé vert n° 12"
    assert loaded["result"]["intervals"][1]["bounds"] is None
    assert math.copysign(1, loaded["result"]["prediction"]["points"][2][0]) == -1
    assert (
        math.copysign(1, loaded["result"]["intervals"][0]["bounds"]["lower"][1][1]) == 1
    )

    (backup / "objects" / summary["sha256"]).write_bytes(b"damaged")
    with pytest.raises(RuntimeError, match="object_integrity"):
        native_workspace(
            backup,
            "read_prediction",
            prediction_id=request["prediction_id"],
            read_only=True,
        )
    with pytest.raises(RuntimeError, match="object_integrity"):
        native_workspace(backup, "verify_objects", read_only=True)
    refused_backup = tmp_path / "refused-backup"
    with pytest.raises(RuntimeError, match="object_integrity"):
        native_workspace(
            backup, "backup", destination=str(refused_backup), read_only=True
        )
    assert not refused_backup.exists()


def test_append_retry_preserves_revision_and_refuses_conflicts(
    project, prediction_case
):
    request = request_from(prediction_case)
    first = native_workspace(
        project, "append_prediction", expected_revision=0, **request
    )
    view = native_workspace(project, "list", read_only=True)
    revision = first["revision"]
    assert revision == 1
    assert (
        native_workspace(
            project, "append_prediction", expected_revision=revision, **request
        )["revision"]
        == revision
    )

    # Materialized bounds are evidence supplied on admission, not part of identity.
    points_and_calibration = {
        key: value for key, value in request.items() if key != "bounds"
    }
    assert (
        native_workspace(project, "append_prediction", **points_and_calibration)[
            "revision"
        ]
        == revision
    )

    with pytest.raises(RuntimeError, match="revision_conflict"):
        native_workspace(project, "append_prediction", expected_revision=0, **request)
    with pytest.raises(RuntimeError, match="identity_conflict"):
        native_workspace(
            project,
            "append_prediction",
            **(
                request
                | {
                    "annotation": {
                        "profile": "fixture.v1",
                        "payload": {"dataset": "other"},
                    }
                }
            ),
        )
    with pytest.raises(RuntimeError, match="read_only"):
        native_workspace(
            project,
            "append_prediction",
            read_only=True,
            **(request | {"prediction_id": "batch.2"}),
        )
    assert native_workspace(project, "list", read_only=True) == view


def test_point_only_row_has_no_intervals(project):
    points = {
        "schema_version": 1,
        "target_names": None,
        "sample_labels": None,
        "points": [[-2.0], [1.25]],
        "calibration": None,
    }
    native_workspace(
        project, "append_prediction", prediction_id="points", prediction=points
    )
    receipt = native_workspace(
        project, "read_prediction", prediction_id="points", read_only=True
    )
    assert receipt["result"]["prediction"] == points
    assert receipt["result"]["intervals"] == []
    assert receipt["result"].get("annotation") is None


def test_invalid_predictions_refuse_without_publishing(project, prediction_case):
    for case, reason in (
        ("rank", "unknown field.*rank"),
        ("small_sample", "calibration sample|rank"),
        ("missing_radii", "missing field.*radii"),
        ("missing_bounds", "missing field.*bounds"),
        ("wrong_bound", "materialized bound"),
        ("signed_zero", "materialized bound"),
        ("ragged", "columns|rectangular|shape"),
        ("unknown_block_field", "unknown field|unsupported members"),
        ("unknown_bounds_field", "unknown field|unsupported members"),
        ("unknown_operation_field", "unknown field"),
        ("nan", "Out of range float"),
    ):
        # Build a fresh request so each refusal has exactly one defect.
        request = request_from(deepcopy(prediction_case))
        prediction, bounds = request["prediction"], request["bounds"]
        if case == "rank":
            prediction["calibration"]["quantiles"][1]["rank"] = 3
        elif case == "small_sample":
            prediction["calibration"]["small_sample_policy"] = "error"
        elif case == "missing_radii":
            del prediction["calibration"]["quantiles"][1]["radii"]
        elif case == "missing_bounds":
            del bounds[1]["bounds"]
        elif case == "wrong_bound":
            bounds[0]["bounds"]["upper"][0][0] = 0.3
        elif case == "signed_zero":
            bounds[0]["bounds"]["lower"][1][1] = -0.0
        elif case == "ragged":
            prediction["points"][1].pop()
        elif case == "unknown_block_field":
            prediction["extra"] = True
        elif case == "unknown_bounds_field":
            bounds[0]["bounds"]["extra"] = True
        elif case == "unknown_operation_field":
            request["extra"] = True
        else:
            prediction["points"][0][0] = float("nan")
        with pytest.raises(ValueError if case == "nan" else RuntimeError, match=reason):
            native_workspace(project, "append_prediction", **request)
    view = native_workspace(project, "list", read_only=True)
    assert view["revision"] == 0
    assert not view["result"].get("predictions")
    assert (
        native_workspace(project, "verify_objects", read_only=True)["result"][
            "object_count"
        ]
        == 0
    )


def test_binary64_accepts_nonzero_radius_absorbed_by_point(project, prediction_case):
    prediction = deepcopy(prediction_case["prediction"])
    prediction.update(
        target_names=["zinc"], sample_labels=["Thé vert n° 12"], points=[[1000.0]]
    )
    calibration = prediction["calibration"]
    calibration["source"]["fingerprint"] = hashlib.sha256(
        b"[[0],[5e-14],[6e-14]]"
    ).hexdigest()
    calibration["quantiles"] = [{"coverage": 0.5, "radii": [5e-14]}]
    bounds = [{"coverage": 0.5, "bounds": {"lower": [[1000.0]], "upper": [[1000.0]]}}]

    native_workspace(
        project,
        "append_prediction",
        prediction_id="tiny-radius",
        prediction=prediction,
        bounds=bounds,
    )
    result = native_workspace(
        project, "read_prediction", prediction_id="tiny-radius", read_only=True
    )
    assert result["result"]["prediction"] == prediction
    assert result["result"]["intervals"] == bounds


def test_bulk_read_pins_publication_order_and_verifies_each_selected_object(
    project, prediction_case
):
    def read(**fields):
        return native_workspace(project, "read_predictions", read_only=True, **fields)

    assert read()["result"] == []
    request = request_from(prediction_case)
    for name in ("z", "a"):
        request["prediction_id"] = name
        receipt = native_workspace(project, "append_prediction", **request)
    batch = read(expected_revision=2)
    assert batch["revision"] == 2
    assert [row["prediction_id"] for row in batch["result"]] == ["z", "a"]
    assert read(prediction_id="missing")["result"] == []
    for row in batch["result"]:
        assert read(prediction_id=row["prediction_id"])["result"] == [row]
    with pytest.raises(RuntimeError, match="revision_conflict"):
        read(expected_revision=1)
    (project / "objects" / receipt["result"]["sha256"]).write_bytes(b"damaged")
    assert read(prediction_id="z")["result"] == batch["result"][:1]
    with pytest.raises(RuntimeError, match="object_integrity"):
        read()
