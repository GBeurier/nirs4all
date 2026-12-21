"""Check split conformal intervals and Winkler scores against known residuals."""

import json
import math
import os
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path
from unittest import TestCase

import nirs4all
import nirs4all_core as core
import numpy as np
import workspace

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "bindings/matlab/tests/fixtures/workflow_dense.json"
)
COVERAGES = (0.6, 0.8)
SMALL_SAMPLE_COVERAGES = (0.8, 0.999)
# Twelve calibration scores 1/8 through 12/8, in nonmonotone order.
CAL_ERRORS = np.array([4, -1, 11, -9, 8, 3, 5, -12, -6, 10, 7, -2]) / 8
# Miss on both sides at both levels, away from floating-point boundaries.
TEST_ERRORS = np.array([1, 29, -7, -23, 3, -13, 19, -31, -17, 5, 15, -9]) / 16


def cohort(prefix, offset):
    record = json.loads(FIXTURE.read_bytes())
    data = record["dataset"]
    source = data["sources"][0]
    ids = [prefix + value for value in data["sample_ids"]]
    record["origin_ids"] = data["sample_ids"] = source["sample_ids"] = ids
    # Change spectral shape as well as identities, including after SNV.
    x = np.asarray(source["array"]["values"])
    x[:, 2] += offset * np.arange(1, len(ids) + 1)
    source["array"]["values"] = x.tolist()
    return record


def replay(model, record):
    data = record["dataset"]
    ids = data["sample_ids"]
    out = core.predict(model, data["sources"][0]["array"]["values"], sample_ids=ids)
    (block,) = out["outputs"][0]["predictions"]
    assert block["sample_ids"] == ids
    return np.asarray(block["values"])[:, 0]


def check_metrics(level, metrics):
    # Finite-sample correction selects order statistics 8 and 11 of 12.
    q = sorted(abs(CAL_ERRORS))[math.ceil((len(CAL_ERRORS) + 1) * level) - 1]
    observed = np.mean(abs(TEST_ERRORS) <= q)
    penalty = np.maximum(abs(TEST_ERRORS) - q, 0)
    score = 2 * q + 2 * np.mean(penalty) / (1 - level)
    np.testing.assert_allclose(
        metrics,
        [observed, observed - level, 2 * q, 2 * q, score],
        rtol=1e-10,
        atol=1e-11,
    )
    return q


def verify_native(result, ids, points):
    assert result["refused"] == "identities"
    prediction = result["prediction"]
    metrics = result["metrics"]
    assert metrics["sample_ids"] == prediction["sample_ids"] == ids
    np.testing.assert_allclose(
        np.asarray(prediction["point_prediction"]["values"]).reshape(-1),
        points,
        rtol=1e-10,
        atol=1e-11,
    )
    scores = []
    for level, block, measured in zip(
        COVERAGES,
        prediction["interval_block"]["intervals"],
        metrics["coverages"],
        strict=True,
    ):
        assert block["coverage"] == measured["coverage"] == level
        # Octave drops singleton target dimensions when re-encoding JSON.
        (row,) = np.asarray(measured["metrics"]).reshape(-1)
        assert row["target_index"] == 0 and row["measurement_status"] == "finite"
        q = check_metrics(
            level,
            [
                row["empirical_coverage"],
                row["coverage_gap"],
                row["mean_width"],
                row["median_width"],
                row["interval_score"],
            ],
        )
        scores.append(row["interval_score"])
        for point, cell in zip(
            points, np.asarray(block["cells"]).reshape(-1), strict=True
        ):
            assert cell["status"] == "finite"
            np.testing.assert_allclose(
                [cell["lower"], cell["upper"]],
                [point - q, point + q],
                rtol=1e-10,
                atol=1e-11,
            )
    return scores


def check_sdk(calibration, ids, points, truth):
    result = nirs4all.calibrate(
        calibration_data=calibration,
        y_pred=points,
        prediction_sample_ids=ids,
        coverage=COVERAGES,
    )
    assert list(result.sample_ids) == ids
    positional = nirs4all.conformal_metrics(result, y_true=truth)
    measured = nirs4all.conformal_metrics(result, y_true=truth, sample_ids=ids)
    with TestCase().assertRaisesRegex(ValueError, "sample_ids must match"):
        nirs4all.conformal_metrics(result, y_true=truth, sample_ids=ids[::-1])
    for level in COVERAGES:
        row = measured[level]
        assert row.to_dict() == positional[level].to_dict()
        q = check_metrics(
            level,
            [
                row.observed_coverage,
                row.coverage_gap,
                row.mean_width,
                row.median_width,
                row.mean_interval_score,
            ],
        )
        bounds = result.prediction.interval(level)
        np.testing.assert_allclose(
            [bounds.lower, bounds.upper],
            [points - q, points + q],
            rtol=1e-10,
            atol=1e-11,
        )
    return [float(measured[level].mean_interval_score) for level in COVERAGES]


def small_sample(root, archive, sdk_data, features, ids, points, rows):
    """Check finite-sample rank exhaustion in the same prediction as a finite band."""
    root.mkdir()
    moved = root / "calibrated.n4a"
    moved.write_bytes(archive.read_bytes())
    request = root / "input.json"
    request.write_text(json.dumps({"x": rows, "sample_ids": ids}, allow_nan=False))
    (root / "predict.json").write_text(json.dumps(features, allow_nan=False))

    ranks = [
        math.ceil((len(CAL_ERRORS) + 1) * Fraction(str(coverage)))
        for coverage in SMALL_SAMPLE_COVERAGES
    ]
    assert ranks == [11, 13] and ranks[0] <= len(CAL_ERRORS) < ranks[1]
    radius = np.sort(np.abs(CAL_ERRORS))[ranks[0] - 1]
    expected = np.column_stack((points - radius, points + radius))

    sdk = nirs4all.calibrate(
        calibration_data=sdk_data,
        y_pred=points,
        prediction_sample_ids=ids,
        coverage=SMALL_SAMPLE_COVERAGES,
    )
    assert list(sdk.sample_ids) == ids
    assert sdk.prediction.coverages == SMALL_SAMPLE_COVERAGES
    np.testing.assert_array_equal(sdk.prediction.y_pred, points)
    band = sdk.prediction.interval(SMALL_SAMPLE_COVERAGES[0])
    np.testing.assert_allclose(
        np.column_stack((band.lower, band.upper)), expected, rtol=1e-10, atol=1e-11
    )
    unbounded = sdk.prediction.interval(SMALL_SAMPLE_COVERAGES[1])
    assert unbounded.lower.shape == unbounded.upper.shape == points.shape
    assert np.isneginf(unbounded.lower).all() and np.isposinf(unbounded.upper).all()

    model = core.load_calibrated(moved)
    cli_output = root / "cli.json"
    subprocess.run(
        [
            os.environ["NIRS4ALL_CORE_CLI"],
            "conformal-predict",
            "--input",
            request,
            "--archive",
            moved,
            "--methods-library",
            os.environ["N4M_LIBRARY_PATH"],
            "--run-id",
            "conformal:small-sample",
            "--output",
            cli_output,
        ],
        check=True,
    )
    clients = [
        ("cli", {"prediction": json.loads(cli_output.read_bytes())}),
        ("python", {"prediction": model.predict(rows, sample_ids=ids)}),
        *workspace.portable_clients(root, "conformal"),
    ]
    for host, result in clients:
        prediction = result["prediction"]
        block = prediction["interval_block"]
        point_prediction = prediction["point_prediction"]
        assert prediction["sample_ids"] == block["sample_ids"] == ids, host
        assert (
            np.atleast_1d(point_prediction["target_names"]).tolist()
            == model.calibration["target_names"]
        ), host
        assert (
            block["calibration_fingerprint"]
            == model.calibration["calibration_fingerprint"]
        ), host
        np.testing.assert_allclose(
            np.asarray(point_prediction["values"]).reshape(-1),
            points,
            rtol=1e-10,
            atol=1e-11,
            err_msg=host,
        )
        finite, unbounded = block["intervals"]
        assert (finite["coverage"], unbounded["coverage"]) == SMALL_SAMPLE_COVERAGES
        cells = np.asarray(finite["cells"], dtype=object).reshape(-1)
        assert len(cells) == len(ids) and all(
            cell["status"] == "finite" for cell in cells
        ), host
        np.testing.assert_allclose(
            [[cell["lower"], cell["upper"]] for cell in cells],
            expected,
            rtol=1e-10,
            atol=1e-11,
            err_msg=host,
        )
        assert np.asarray(unbounded["cells"], dtype=object).reshape(-1).tolist() == [
            {"status": "unbounded"}
        ] * len(ids), host
    return [
        {
            "host": host,
            "operation": "predict",
            "case": "small-sample-mixed",
            "outcome": "passed",
        }
        for host in ("sdk", *(name for name, _ in clients))
    ]


def run():
    observations = []
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        train = core.run(json.loads(FIXTURE.read_bytes()), archive=base / "model.n4a")
        calibration = cohort("cal.", 0.13)
        cal = calibration["dataset"]
        fitted = replay(train, calibration)
        cal["y"]["values"] = (fitted + CAL_ERRORS).tolist()
        sdk_data = {
            "sample_ids": cal["sample_ids"],
            "y_true": cal["y"]["values"],
            "y_pred": fitted,
        }
        archive = base / "calibrated.n4a"
        core.calibrate(train, calibration, coverages=COVERAGES, archive=archive)
        small_sample_archive = base / "small-sample.n4a"
        core.calibrate(
            train,
            calibration,
            coverages=SMALL_SAMPLE_COVERAGES,
            small_sample_policy="unbounded",
            archive=small_sample_archive,
        )
        features = cohort("test.", -0.07)
        test = features["dataset"]
        original_ids = test["sample_ids"]
        original = replay(train, features)
        x = np.asarray(test["sources"][0]["array"]["values"])
        test["y"] = None
        test["partitions"] = {
            "dtype": "<U7",
            "shape": [len(x)],
            "values": ["predict"] * len(x),
        }
        (base / "model.n4a").unlink()
        for case, order in (
            ("ordered", np.arange(len(x))),
            ("permuted", np.roll(np.arange(len(x)), 5)),
        ):
            root = base / case
            root.mkdir()
            moved = root / archive.name
            moved.write_bytes(archive.read_bytes())
            ids = [original_ids[i] for i in order]
            points = original[order]
            truth = (original + TEST_ERRORS)[order].tolist()
            rows = x[order].tolist()
            base_record = {"host": "sdk", "operation": "metrics", "case": case}
            observations.append(
                {
                    **base_record,
                    "outcome": "passed",
                    "interval_scores": check_sdk(sdk_data, ids, points, truth),
                }
            )
            observations.append({**base_record, "outcome": "invalid_truth_ids"})
            features["origin_ids"] = test["sample_ids"] = ids
            test["sources"][0]["sample_ids"] = ids
            test["sources"][0]["array"]["values"] = rows
            (root / "predict.json").write_text(json.dumps(features, allow_nan=False))
            (root / "input.json").write_text(
                json.dumps({"x": rows, "sample_ids": ids, "y": truth}, allow_nan=False)
            )
            model = core.load_calibrated(moved)
            prediction = model.predict(rows, sample_ids=ids)
            metrics = core.conformal_metrics(model, prediction, truth, sample_ids=ids)
            with TestCase().assertRaisesRegex(RuntimeError, "identities"):
                core.conformal_metrics(model, prediction, truth, sample_ids=ids[::-1])
            local = {
                "prediction": prediction,
                "metrics": metrics,
                "refused": "identities",
            }
            for host, result in [
                ("python", local),
                *workspace.portable_clients(root, "conformal"),
            ]:
                base_record = {"host": host, "operation": "metrics", "case": case}
                observations.append(
                    {
                        **base_record,
                        "outcome": "passed",
                        "interval_scores": verify_native(result, ids, points),
                    }
                )
                observations.append({**base_record, "outcome": "invalid_truth_ids"})
            if case == "permuted":
                observations.extend(
                    small_sample(
                        base / "small-sample",
                        small_sample_archive,
                        sdk_data,
                        features,
                        ids,
                        points,
                        rows,
                    )
                )
    return observations
