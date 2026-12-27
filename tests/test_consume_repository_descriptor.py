import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.e2e import consume_repository_descriptor as consumer


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "parity" / "fixtures" / "portable_methods_pipeline.json"


def _resolution() -> dict[str, object]:
    dataset = {
        "kind": "provider_materialized_csv_nirs_matrix",
        "X": [[1.0, 2.0], [3.0, 4.0]],
        "y": [1.0, 2.0],
        "rows": 2,
        "cols": 2,
    }
    return {
        "repository": {"pipeline_id": "portable-methods", "catalog_count": 1},
        "dataset": {
            "execution_dataset": dataset,
            "execution_dataset_sha256": consumer._stable_hash(dataset),
            "execution_dataset_csv_sha256": "a" * 64,
            "io_package_summary_sha256": "b" * 64,
        },
    }


def _runtime(surface: str, predictions: list[float]) -> dict[str, object]:
    return {
        "surface": surface,
        "status": "passed",
        "name": "portable_methods_pipeline",
        "rows": 2,
        "cols": 2,
        "split": {
            "kind": "all",
            "train_count": 2,
            "test_count": 2,
            "trainIndices": [0, 1],
            "testIndices": [0, 1],
        },
        "preprocessing": [],
        "variants": [
            {
                "n_components": 1,
                "rmse": 0.25,
                "prediction_count": len(predictions),
                "predictions": predictions,
            }
        ],
        "selected": {
            "n_components": 1,
            "rmse": 0.25,
            "prediction_count": len(predictions),
            "predictions": predictions,
        },
        "target_count": len(predictions),
        "targets": [1.0, 2.0],
    }


class RepositoryDescriptorConsumerTests(unittest.TestCase):
    def test_stateless_preprocessing_host_encodings_preserve_raw_evidence(self) -> None:
        python = _runtime("bindings/python", [1.25, 2.25])
        python["preprocessing"] = [
            {"type": "StandardNormalVariate", "params": []},
            {"type": "SavitzkyGolay", "params": [11, 3, 0, 4, 0]},
        ]
        r = copy.deepcopy(python)
        r["surface"] = "nirs4all-r"
        r["preprocessing"][0]["params"] = {"ddof": 0, "with_mean": True, "with_std": True}
        wasm = copy.deepcopy(python)
        wasm["surface"] = "bindings/wasm"
        for step in wasm["preprocessing"]:
            step["state"] = []
        before = copy.deepcopy([python, r, wasm])
        for left, right in ((python, r), (python, wasm), (r, wasm)):
            with self.subTest(surfaces=[left["surface"], right["surface"]]):
                self.assertEqual(consumer._strict_prediction_comparison(left, right)["status"], "passed")
        self.assertEqual([python, r, wasm], before)

    def test_stateless_projection_rejects_changed_effective_preprocessing(self) -> None:
        baseline = _runtime("bindings/python", [1.25, 2.25])
        baseline["preprocessing"] = [
            {"type": "StandardNormalVariate", "params": []},
            {"type": "SavitzkyGolay", "params": [11, 3, 0, 4, 0]},
        ]
        for key, value in (("ddof", 1), ("with_mean", False), ("with_std", False)):
            changed = copy.deepcopy(baseline)
            params = {"ddof": 0, "with_mean": True, "with_std": True, key: value}
            changed["preprocessing"][0]["params"] = params
            with self.subTest(parameter=key):
                self.assertEqual(consumer._strict_prediction_comparison(baseline, changed)["status"], "failed")
        for index, value in enumerate((9, 2, 1, 0, 1)):
            changed = copy.deepcopy(baseline)
            changed["preprocessing"][1]["params"][index] = value
            with self.subTest(savgol_parameter=index):
                self.assertEqual(consumer._strict_prediction_comparison(baseline, changed)["status"], "failed")
        changed = copy.deepcopy(baseline)
        changed["preprocessing"].reverse()
        self.assertEqual(consumer._strict_prediction_comparison(baseline, changed)["status"], "failed")

    def test_stateless_projection_refuses_unknown_metadata_and_fitted_state(self) -> None:
        for kind, params in (("StandardNormalVariate", []), ("SavitzkyGolay", [11, 3, 0, 4, 0])):
            for extra in ({"state": [1]}, {"state": None}, {"foreign": []}):
                with self.subTest(kind=kind, extra=extra):
                    with self.assertRaises(AssertionError):
                        consumer._preprocessing_contract([{"type": kind, "params": params, **extra}])
        for params in ({}, {"ddof": 0, "with_mean": True},
                       {"ddof": False, "with_mean": True, "with_std": True},
                       {"ddof": 0, "with_mean": 1, "with_std": True},
                       {"ddof": -1, "with_mean": True, "with_std": True}):
            with self.subTest(params=params):
                with self.assertRaises(AssertionError):
                    consumer._preprocessing_contract([{"type": "StandardNormalVariate", "params": params}])

    def test_other_preprocessing_retains_full_state_comparison(self) -> None:
        left = _runtime("bindings/python", [1.25, 2.25])
        left["preprocessing"] = [{"type": "MSC", "params": [], "state": [1, 2]}]
        right = copy.deepcopy(left)
        right["preprocessing"][0]["state"][0] = 2
        self.assertEqual(consumer._strict_prediction_comparison(left, right)["status"], "failed")

    def test_consume_records_passed_runtime_execution_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            artifacts_dir = Path(tmp)
            shutil.copyfile(FIXTURE, artifacts_dir / consumer.PIPELINE_ARTIFACT)
            (artifacts_dir / consumer.RESOLUTION_ARTIFACT).write_text(
                json.dumps(_resolution()),
                encoding="utf-8",
            )

            with (
                mock.patch.object(
                    consumer,
                    "_load_javascript_wasm",
                    return_value={
                        "surface": "bindings/wasm",
                        "status": "passed",
                        "name": "portable_methods_pipeline",
                        "random_state": 42,
                        "classes": [
                            "nirs4all.operators.splitters.KennardStoneSplitter",
                            "nirs4all.operators.transforms.StandardNormalVariate",
                            "nirs4all.operators.transforms.SavitzkyGolay",
                            "sklearn.cross_decomposition.PLSRegression",
                        ],
                        "pipeline": json.loads(FIXTURE.read_text(encoding="utf-8")),
                    },
                ),
                mock.patch.object(
                    consumer,
                    "_run_python_execution",
                    return_value=_runtime("bindings/python", [1.25, 2.25]),
                ),
                mock.patch.object(
                    consumer,
                    "_run_javascript_wasm_execution",
                    return_value=_runtime("bindings/wasm", [1.25, 2.25]),
                ),
            ):
                result = consumer.consume(artifacts_dir)

        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["execution"]["status"], "passed")
        self.assertEqual(result["execution"]["dataset"]["kind"], "provider_materialized_csv_nirs_matrix")
        self.assertEqual(result["execution"]["dataset"]["source_csv_sha256"], "a" * 64)
        self.assertEqual(result["execution"]["comparison"]["status"], "passed")
        self.assertEqual(
            sorted(result["execution"]["comparisons"]),
            ["python_vs_wasm"],
        )
        self.assertEqual(
            [item["status"] for item in result["execution"]["runtime_results"]],
            ["passed", "passed"],
        )
        self.assertEqual(
            [item["surface"] for item in result["execution"]["runtime_results"]],
            ["bindings/python", "bindings/wasm"],
        )
        self.assertNotIn("known_followups", result)

    def test_strict_prediction_comparison_fails_on_prediction_drift(self) -> None:
        comparison = consumer._strict_prediction_comparison(
            _runtime("bindings/python", [1.0, 2.0]),
            _runtime("bindings/wasm", [1.0, 2.0 + consumer.EXECUTION_TOLERANCE * 20]),
        )

        self.assertEqual(comparison["status"], "failed")
        self.assertGreater(comparison["prediction_abs_max"], consumer.EXECUTION_TOLERANCE)

    def test_runtime_execution_requires_python_and_wasm_evidence(self) -> None:
        with (
            mock.patch.object(
                consumer,
                "_run_python_execution",
                return_value=_runtime("bindings/python", [1.25, 2.25]),
            ),
            mock.patch.object(
                consumer,
                "_run_javascript_wasm_execution",
                side_effect=RuntimeError("missing methods wasm build"),
            ),
        ):
            with self.assertRaisesRegex(AssertionError, "required runtime surface"):
                consumer._runtime_execution(FIXTURE, _resolution())

    def test_runtime_execution_requires_provider_execution_dataset(self) -> None:
        with self.assertRaisesRegex(AssertionError, "provider execution dataset"):
            consumer._runtime_execution(FIXTURE, {"repository": {"pipeline_id": "portable-methods"}})


if __name__ == "__main__":
    unittest.main()
