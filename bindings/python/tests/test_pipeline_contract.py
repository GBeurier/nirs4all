import json
import unittest
import warnings
from pathlib import Path

import nirs4all_core as n4core


ROOT = Path(__file__).resolve().parents[3]
FIXTURE_DIR = ROOT / "tests" / "parity" / "fixtures"


class PipelineContractTests(unittest.TestCase):
    def test_shared_execution_contract_cases(self) -> None:
        corpus_path = FIXTURE_DIR / "execution_contract_cases.json"
        cases = json.loads(corpus_path.read_text(encoding="utf-8"))
        for case in cases["invalid"]:
            with self.subTest(case=case["name"]):
                with self.assertRaises((ValueError, TypeError)):
                    n4core.parse_execution_plan(case)
                with self.assertRaises((ValueError, TypeError)):
                    n4core.run_portable_pipeline(case, {})
        for case in cases["valid"]:
            with self.subTest(case=case["name"]):
                recipe = {key: value for key, value in case.items() if key != "components"}
                self.assertEqual(n4core.parse_execution_plan(recipe)["nComponents"], case["components"])
        for copy in (
            ROOT / "bindings/rust/nirs4all/tests/parity/fixtures/execution_contract_cases.json",
        ):
            self.assertEqual(copy.read_bytes(), corpus_path.read_bytes())

    def test_all_shared_json_and_yaml_fixtures_normalize_to_same_pipeline(self) -> None:
        fixture_names = sorted(path.stem for path in FIXTURE_DIR.glob("portable_*.json"))

        self.assertGreaterEqual(len(fixture_names), 4)
        for name in fixture_names:
            with self.subTest(name=name):
                json_pipeline = n4core.load_pipeline_definition(FIXTURE_DIR / f"{name}.json")
                yaml_pipeline = n4core.load_pipeline_definition(FIXTURE_DIR / f"{name}.yaml")

                self.assertEqual(json_pipeline.as_dict(), yaml_pipeline.as_dict())
                self.assertGreater(len(n4core.portable_class_names(json_pipeline)), 0)

    def test_json_and_yaml_fixtures_normalize_to_same_pipeline(self) -> None:
        json_pipeline = n4core.load_pipeline_definition(FIXTURE_DIR / "portable_methods_pipeline.json")
        yaml_pipeline = n4core.load_pipeline_definition(FIXTURE_DIR / "portable_methods_pipeline.yaml")

        self.assertEqual(json_pipeline.as_dict(), yaml_pipeline.as_dict())
        self.assertEqual(json_pipeline.random_state, 42)
        self.assertEqual(
            n4core.portable_class_names(json_pipeline),
            [
                "nirs4all.operators.splitters.KennardStoneSplitter",
                "nirs4all.operators.transforms.StandardNormalVariate",
                "nirs4all.operators.transforms.SavitzkyGolay",
                "sklearn.cross_decomposition.PLSRegression",
            ],
        )

    def test_pls_sweep_uses_nirs4all_range_syntax(self) -> None:
        definition = n4core.load_pipeline_definition(FIXTURE_DIR / "portable_methods_pipeline.json")
        sweep = definition.pipeline[-1]

        self.assertEqual(sweep["param"], "n_components")
        self.assertEqual(sweep["_range_"], [2, 11, 2])
        self.assertEqual(sweep["model"]["class"], "sklearn.cross_decomposition.PLSRegression")

    def test_savgol_default_polyorder_matches_full_python_nirs4all(self) -> None:
        plan = n4core.parse_execution_plan(
            {
                "pipeline": [
                    {
                        "class": "nirs4all.operators.transforms.SavitzkyGolay",
                        "params": {"window_length": 11},
                    },
                    {
                        "model": {
                            "class": "sklearn.cross_decomposition.PLSRegression",
                            "params": {"n_components": 2},
                        }
                    },
                ]
            }
        )

        params = plan["preprocessing"][0]["params"]
        self.assertEqual(params["window_length"], 11)
        self.assertEqual(params["polyorder"], 3)
        self.assertEqual(params["deriv"], 0)
        self.assertEqual(params["mode"], "interp")
        self.assertEqual(params["cval"], 0.0)

    def test_savgol_mode_and_cval_are_preserved(self) -> None:
        plan = n4core.parse_execution_plan(
            {
                "pipeline": [
                    {
                        "class": "nirs4all.operators.transforms.SavitzkyGolay",
                        "params": {"window_length": 11, "mode": "constant", "cval": 7.25},
                    },
                    {
                        "model": {
                            "class": "sklearn.cross_decomposition.PLSRegression",
                            "params": {"n_components": 2},
                        }
                    },
                ]
            }
        )

        params = plan["preprocessing"][0]["params"]
        self.assertEqual(params["window_length"], 11)
        self.assertEqual(params["polyorder"], 3)
        self.assertEqual(params["deriv"], 0)
        self.assertEqual(params["mode"], "constant")
        self.assertEqual(params["cval"], 7.25)

    def test_steps_alias_and_direct_list_match_nirs4all_loader_surface(self) -> None:
        definition = n4core.load_pipeline_definition(FIXTURE_DIR / "portable_methods_pipeline.json")

        from_steps = n4core.load_pipeline_definition({"steps": definition.pipeline})
        from_list = n4core.load_pipeline_definition(definition.pipeline)

        self.assertEqual(from_steps.pipeline, definition.pipeline)
        self.assertEqual(from_list.pipeline, definition.pipeline)
        self.assertEqual(from_steps.name, "pipeline")
        self.assertEqual(from_list.name, "pipeline")

    def test_an_edit_of_the_display_is_reported_and_the_document_runs(self) -> None:
        steps = [{"_comment": "note"}, {"class": "n4m.SNV"}, {"model": {"class": "n4m.PLS", "params": {"n_components": 2}}}]
        for source in ({"pipeline": steps}, {"steps": steps}, steps, json.dumps({"pipeline": steps})):
            with self.subTest(source=source):
                definition = n4core.load_pipeline_definition(source)
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    original = n4core.parse_execution_plan(definition)
                definition.pipeline[1]["model"]["params"]["n_components"] = 4
                with self.assertWarnsRegex(UserWarning, "original document runs") as caught:
                    self.assertEqual(n4core.parse_execution_plan(definition), original)
                self.assertEqual(Path(caught.filename).name, Path(__file__).name)
                edited = n4core.parse_execution_plan({"pipeline": definition.pipeline})
                self.assertNotEqual(edited["nComponents"], original["nComponents"])

    def test_unsupported_operator_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "sklearn.ensemble.RandomForestRegressor"):
            n4core.parse_execution_plan(
                {
                    "pipeline": [
                        {"class": "sklearn.ensemble.RandomForestRegressor"},
                    ]
                }
            )


if __name__ == "__main__":
    unittest.main()
