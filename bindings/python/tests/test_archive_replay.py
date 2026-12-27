"""Replay the model of a workflow from its archive, with signed requests or with a matrix."""

import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

from nirs4all_core import (
    calibrate,
    predict_methods_archive_v2_matrix,
    read_archive_v2_payloads,
    read_portable_predictor_package_v2,
    replay_methods_archive_v2,
    replay_methods_archive_v2_conformal_presentation_v1,
)
from nirs4all_core._workflow import run
from test_conformal_native import cohort
from test_workflow_native import fixture

ROWS = ["predict.0", "predict.1"]
X = [[1.5, 0.5, 2.0, 1.0], [3.5, 1.5, -1.0, 0.0]]


def four_columns(data):
    source = data["dataset"]["sources"][0]
    source["array"]["values"] = [row[:4] for row in source["array"]["values"]]
    source["array"]["shape"][1] = 4
    return data


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def contracts(package):
    """Sign a request for two new rows without targets."""
    import dag_ml

    records = [
        {"observation_id": row, "sample_id": row, "target_id": None, "group_id": None, "origin_sample_id": None,
         "source_id": None, "is_augmented": False, "metadata": {}}
        for row in ROWS
    ]
    relations = {"records": records}
    values = [value for row in X for value in row]
    content = b"n4a-matrix-f64-le.v1\0" + struct.pack(f"<QQ{len(values)}d", len(X), len(X[0]), *values)
    [requirement] = package["execution_bundle"]["data_requirements"]
    [binding] = package["output_bindings"]
    key = f"{requirement['node_id']}.{requirement['input_name']}"
    envelope = {
        "schema_version": 1,
        "schema_fingerprint": requirement["schema_fingerprint"],
        "plan_fingerprint": requirement["plan_fingerprint"],
        "relation_fingerprint": dag_ml.sample_relation_set_fingerprint_json(canonical(relations)),
        "data_content_fingerprint": hashlib.sha256(content).hexdigest(),
        "target_content_fingerprint": None,
        "coordinator_relations": relations,
    }
    request = dag_ml.sign_training_replay_request({
        "schema_version": 1,
        "request_id": "replay:test",
        "source_outcome_fingerprint": package["training_outcome"]["outcome_fingerprint"],
        "phase": "PREDICT",
        "data_envelope_keys": [key],
        "output_binding_ids": [binding["binding_id"]],
        "request_fingerprint": "0" * 64,
    })
    request = request.to_dict() if hasattr(request, "to_dict") else request
    return request, {key: envelope}, {key: {"sample_ids": ROWS, "x": X, "target_names": binding["target_names"]}}


def tampered(source, destination):
    """Copy an archive with one changed byte in the state of its model. Return the name of the member."""
    inventory = read_archive_v2_payloads(source)
    [refit] = json.loads(inventory["package"])["execution_bundle"]["refit_artifacts"]
    digest = refit["artifact"]["content_fingerprint"]
    [name] = [name for name, data in inventory["members"].items() if hashlib.sha256(data).hexdigest() == digest]
    with zipfile.ZipFile(source) as archive, zipfile.ZipFile(destination, "x") as altered:
        for info in archive.infolist():
            payload = archive.read(info.filename)
            if info.filename == name:
                payload = payload[:-1] + bytes([payload[-1] ^ 1])
            altered.writestr(info, payload)
    return name


@unittest.skipUnless(os.environ.get("N4M_LIBRARY_PATH"), "requires the Methods runtime")
class ArchiveReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.root = Path(folder.name)
        cls.library = Path(os.environ["N4M_LIBRARY_PATH"])
        cls.sha256 = hashlib.sha256(cls.library.read_bytes()).hexdigest()
        model = run(four_columns(fixture()), preprocessing="raw", archive=cls.root / "model.n4a")
        cls.archive = model.archive
        cls.expected = model.predict(X, sample_ids=ROWS)["outputs"][0]["predictions"][0]
        cls.calibrated = cls.root / "calibrated.n4a"
        calibrate(cls.archive, four_columns(cohort("calibration.")), coverages=[0.5, 0.8], archive=cls.calibrated)

    def matrix(self, **changes):
        call = {
            "sample_ids": ROWS, "x": X, "expected_target_names": self.expected["target_names"],
            "methods_library_path": self.library, "methods_library_sha256": self.sha256,
            "request_id": "request:matrix", "outcome_id": "outcome:matrix", "run_id": "run:matrix",
        }
        return predict_methods_archive_v2_matrix(self.archive, **{**call, **changes})

    def assert_prediction(self, outcome):
        self.assertEqual((outcome["phase"], outcome["controller_count"], outcome["prediction_block_count"]), ("PREDICT", 1, 1))
        [block] = outcome["outputs"][0]["predictions"]
        self.assertEqual(block["sample_ids"], ROWS)
        self.assertEqual(block["target_names"], self.expected["target_names"])
        self.assertEqual(block["values"], self.expected["values"])

    def test_a_signed_request_gives_the_values_of_the_model(self):
        package = json.loads(read_portable_predictor_package_v2(self.archive))
        self.assert_prediction(replay_methods_archive_v2(
            self.archive, *contracts(package), methods_library_path=self.library,
            outcome_id="outcome:replay", run_id="run:replay",
        ))

    def test_a_changed_model_is_refused(self):
        altered = self.root / "altered.n4a"
        member = tampered(self.archive, altered)
        package = json.loads(read_portable_predictor_package_v2(self.archive))
        with self.assertRaisesRegex(ValueError, "mismatch|integrity") as refusal:
            replay_methods_archive_v2(
                altered, *contracts(package), methods_library_path=self.library,
                outcome_id="outcome:altered", run_id="run:altered",
            )
        self.assertIn(member, str(refusal.exception))

    def test_a_matrix_gives_the_values_of_the_model(self):
        self.assert_prediction(self.matrix())

    def test_a_wrong_matrix_or_library_is_refused(self):
        for change, reason in (
            ({"expected_target_names": ["other"]}, "target order mismatch"),
            ({"sample_ids": [ROWS[0], ROWS[0]]}, "sample ids must be unique"),
            ({"x": [X[0], X[1][:3]]}, "non-empty rectangular matrix"),
            ({"methods_library_sha256": "0" * 64}, "libn4m SHA-256 identity mismatch"),
        ):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                self.matrix(**change)

    def test_another_process_presents_the_intervals(self):
        package = json.loads(read_portable_predictor_package_v2(self.calibrated))
        request = self.root / "request.json"
        request.write_text(canonical(contracts(package)))
        script = (
            "import json, sys\n"
            "from nirs4all_core import replay_methods_archive_v2_conformal_presentation_v1 as replay\n"
            "answer = replay(sys.argv[1], *json.load(open(sys.argv[3])), methods_library_path=sys.argv[2],\n"
            "                outcome_id='outcome:child', run_id='run:child')\n"
            "print(json.dumps(answer))"
        )
        command = [sys.executable, "-c", script, str(self.calibrated), str(self.library), str(request)]
        child = subprocess.run(command, check=False, capture_output=True, text=True)
        self.assertEqual(child.returncode, 0, child.stderr)
        shown = json.loads(child.stdout)
        calibration = package["conformal_calibration"]
        self.assertEqual(shown["package_fingerprint"], package["package_fingerprint"])
        self.assertEqual(shown["calibration_fingerprint"], calibration["calibration_fingerprint"])
        self.assertEqual(shown["sample_ids"], ROWS)
        self.assertEqual([[value] for value in shown["point_predictions"]], self.expected["values"])
        self.assertEqual([interval["coverage"] for interval in shown["intervals"]], [0.5, 0.8])
        for interval in shown["intervals"]:
            for point, lower, upper in zip(shown["point_predictions"], interval["lower"], interval["upper"], strict=True):
                self.assertAlmostEqual(point - lower, interval["qhat"])
                self.assertAlmostEqual(upper - point, interval["qhat"])

    def test_a_changed_calibrated_model_is_refused_before_the_library_is_opened(self):
        altered = self.root / "altered-calibrated.n4a"
        member = tampered(self.calibrated, altered)
        package = json.loads(read_portable_predictor_package_v2(self.calibrated))
        with self.assertRaisesRegex(ValueError, "mismatch|integrity") as refusal:
            replay_methods_archive_v2_conformal_presentation_v1(
                altered, *contracts(package), methods_library_path="/no/such/library",
                outcome_id="outcome:altered", run_id="run:altered",
            )
        self.assertIn(member, str(refusal.exception))


if __name__ == "__main__":
    unittest.main()
