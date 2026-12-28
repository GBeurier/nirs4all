import json
import os
import unittest
from pathlib import Path

from nirs4all_core._native_pipeline import command

ROOT = Path(__file__).resolve().parents[3] / "bindings/rust/nirs4all"
FIXTURE_DIR = ROOT / "tests" / "parity" / "fixtures"
ORACLE_PATH = ROOT / "tests" / "parity" / "expected" / "portable_python_oracle.json"


def _max_abs_diff(actual, expected):
    if len(actual) != len(expected):
        raise AssertionError(f"length mismatch: {len(actual)} != {len(expected)}")
    return max((abs(float(a) - float(e)) for a, e in zip(actual, expected)), default=0.0)


class ExecutionParityTests(unittest.TestCase):
    def test_python_binding_execution_matches_full_nirs4all_oracle(self) -> None:
        oracle = json.loads(ORACLE_PATH.read_text(encoding="utf-8"))
        dataset = {
            "X": oracle["dataset"]["X"],
            "y": oracle["dataset"]["y"],
            "rows": oracle["dataset"]["rows"],
            "cols": oracle["dataset"]["cols"],
        }
        tolerances = oracle["metadata"]["tolerances"]

        self.assertGreaterEqual(len({case["name"] for case in oracle["cases"]}), 4)
        orders = json.loads(ORACLE_PATH.with_name("portable_split_order.json").read_bytes())
        self.assertEqual(len(orders), 3)
        for expected in oracle["cases"] + orders:
            position = expected.get("prefix_length", 0)
            with self.subTest(case=expected["name"], split_position=position):
                fixture = FIXTURE_DIR / f"{expected['name']}.json"

                def run(path):
                    options = {"methods_library": os.environ["N4M_LIBRARY_PATH"]}
                    request = {"schema_version": 1, "dataset": dataset}
                    if position:
                        import yaml

                        request["definition"] = yaml.safe_load(path.read_text(encoding="utf-8"))
                        steps = request["definition"]["pipeline"]
                        steps.insert(position, steps.pop(0))
                    else:
                        options["definition_yaml"] = path
                    return command("portable-pipeline-run", options, request)

                actual = run(fixture)
                self.assertEqual(run(fixture.with_suffix(".yaml")), actual)
                self.assertEqual(actual["name"], expected["name"])
                self.assertEqual(actual["evaluation"], {
                    "scope": "training" if actual["split"]["kind"] == "all" else "selection_validation",
                    "independent_test": False,
                })

                self.assertEqual(actual["split"], expected["split"])
                identities = actual["identities"]
                self.assertEqual(identities["kind"], "positional")
                ids = [f"position_{i}" for i in range(dataset["rows"])]
                self.assertEqual(identities["sample_ids"], ids)
                self.assertEqual(identities["training_sample_ids"], [ids[i] for i in actual["split"]["trainIndices"]])
                self.assertEqual(identities["evaluation_sample_ids"], [ids[i] for i in actual["split"]["testIndices"]])
                self.assertEqual(actual["profile"], "portable_linear_regression.v1")
                self.assertEqual(actual["owner_profile"], "pipeline_steps.v1")
                self.assertEqual(actual["mode"], "training" if actual["split"]["kind"] == "all" else "single_holdout")
                self.assertEqual(
                    actual["owner"]["profile"],
                    "training_bank.v1" if actual["split"]["kind"] == "all" else "single_resampled_holdout_bank.v1",
                )
                decision = actual["owner"]["decision"]
                self.assertEqual(decision["selected_candidate_id"], actual["selected"]["ordinal"])
                self.assertEqual(decision["selected_score"], actual["selected"]["rmse"])
                self.assertIn(actual["selected"], actual["variants"])
                self.assertLessEqual(
                    _max_abs_diff(actual["targets"], expected["targets"]),
                    tolerances["targets_abs"],
                )
                self.assertEqual(len(actual["variants"]), len(expected["variants"]))
                for actual_variant, expected_variant in zip(actual["variants"], expected["variants"]):
                    self.assertEqual(actual_variant["n_components"], expected_variant["n_components"])
                    self.assertLessEqual(
                        abs(actual_variant["rmse"] - expected_variant["rmse"]),
                        tolerances["rmse_abs"],
                        msg=(
                            f"{expected['name']} n_components="
                            f"{expected_variant['n_components']} RMSE diff"
                        ),
                    )
                    self.assertLessEqual(
                        _max_abs_diff(actual_variant["predictions"], expected_variant["predictions"]),
                        tolerances["predictions_abs"],
                        msg=(
                            f"{expected['name']} n_components="
                            f"{expected_variant['n_components']} prediction diff"
                        ),
                    )
                self.assertEqual(
                    actual["selected"]["n_components"],
                    expected["selected"]["n_components"],
                )


if __name__ == "__main__":
    unittest.main()
