"""Python role objects, NumPy layouts, DataFrames and file round trips."""

import copy
import hashlib
import json
import os
import re
import tempfile
import unittest
from pathlib import Path

import nirs4all_core as n4core

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = ROOT / "tests/parity/fixtures"
PYTHON_TRAINED = json.loads((FIXTURES / "n4m_roles_v8_python_trained.json").read_text(encoding="utf-8"))
PYTHON_NAMED = json.loads((FIXTURES / "n4m_roles_v8_python_named.json").read_text(encoding="utf-8"))
NAMED_REFIT = json.loads((ROOT / "tests/parity/expected/n4m_roles_v8_named_refit_methods139.json").read_text(encoding="utf-8"))
METHODS = json.loads((FIXTURES / "n4m_role_pipeline_methods.json").read_text(encoding="utf-8"))
METHODS110 = json.loads((ROOT / "tests/parity/expected/n4m_roles_methods110.json").read_text(encoding="utf-8"))
METHODS_CASES = {case["name"]: case for case in METHODS["cases"]}


def _max_abs_diff(actual, expected) -> float:
    if len(actual) != len(expected):
        raise AssertionError(f"length mismatch: {len(actual)} != {len(expected)}")
    return max(abs(float(a) - float(e)) for a, e in zip(actual, expected))


def _without_bytes(document: dict) -> dict:
    """The envelope without its N4ME bytes (they record the writing ABI)."""

    document = copy.deepcopy(document)
    for state in document["states"]:
        del state["n4me_base64"], state["sha256"]
    return document


class N4mRoleRecipeTests(unittest.TestCase):
    def setUp(self) -> None:
        try:
            import numpy  # noqa: F401
            import pandas  # noqa: F401
            from n4m.roles import RolePipeline  # noqa: F401
        except ImportError as exc:
            if os.environ.get("NIRS4ALL_CORE_REQUIRE_METHODS_PARITY") == "1":
                raise
            raise unittest.SkipTest("nirs4all-methods Python role pipelines (ABI 2.14) are not available") from exc

    def frame(self, rows, names=None):
        import pandas as pd

        return pd.DataFrame(rows, columns=names or METHODS["feature_names"])

    def test_tokens_resolve_through_the_methods_manifest(self) -> None:
        recipe = PYTHON_TRAINED["regression"]["envelope"]["recipe"]

        self.assertEqual(
            n4core.portable_class_names(recipe),
            ["n4m:filters.y_outlier", "n4m:preprocessing.scatter.snv", "n4m:filters.variance", "n4m:models.pls.cppls"],
        )
        self.assertEqual(n4core.load_pipeline_definition(recipe).pipeline, recipe["pipeline"])
        # The portable plan is the native owner's admission; it refuses role tokens
        # (fitted with N4mRolePipeline.fit_recipe) at the first non-object step.
        with self.assertRaisesRegex(ValueError, r"\$\.pipeline\[1\]: object required"):
            n4core.parse_execution_plan(recipe)

        capabilities = {item["token"]: item for item in n4core.n4m_role_capabilities()}
        self.assertEqual(capabilities["n4m:models.pls.cppls"]["roles"], ("regressor",))
        self.assertIn("n_components", capabilities["n4m:models.pls.cppls"]["parameters"])
        self.assertNotIn("n4m:splitters.kennard_stone", capabilities)

    @unittest.skipUnless(os.environ.get("N4M_LIBRARY_PATH"), "needs the Methods library")
    def test_reading_the_python_catalog_leaves_core_free_to_load_its_runtime(self) -> None:
        n4core.n4m_role_capabilities()
        self.assertEqual(n4core.regression_diagnostics([1, 2], [2, 3], metric="rmse"), {"rmse": 1.0})

    def test_identified_draws_round_trip_as_numpy_arrays(self) -> None:
        import numpy as np

        rng = np.random.default_rng(42)
        x = rng.normal(size=(30, 6))
        ids = [str(i) for i in range(len(x))]
        draws = [rng.random(x.shape).ravel(order="F"), *(rng.permutation(len(x)) for _ in range(5))]
        selector = {"class": "n4m:selection.uve", "params": {"n_components": 2, "resampling": "monte_carlo", "n_runs": 5}}
        recipe = {"pipeline": [selector, "n4m:models.regularized.ridge"]}
        fitted = n4core.N4mRolePipeline.fit_recipe(recipe, x, x[:, 0] + x[:, 1], sample_ids=ids, draws={"sample_ids": ids, "values": draws})
        replay = n4core.N4mRolePipeline.from_json(fitted.to_json())
        np.testing.assert_array_equal(replay.predict(x), fitted.predict(x))

    def test_fitted_envelopes_round_trip(self) -> None:
        x_train, x_test = PYTHON_TRAINED["x_train"], PYTHON_TRAINED["x_test"]
        for name, tolerance in (("regression", 1e-9), ("classification", 0)):
            with self.subTest(name), tempfile.TemporaryDirectory() as directory:
                case = PYTHON_TRAINED[name]
                fitted = n4core.N4mRolePipeline.fit_recipe(case["envelope"]["recipe"], x_train, case["y_train"])
                path = Path(directory) / "trained.json"
                fitted.to_json(path)
                document = json.loads(path.read_text(encoding="utf-8"))
                for state in document["states"]:
                    self.assertIs(state["contains_training_rows"], False)
                self.assertEqual(_without_bytes(document), _without_bytes(case["envelope"]))
                live = fitted.predict(x_test).tolist()
                if tolerance:
                    self.assertLessEqual(_max_abs_diff(live, case["predict"]), tolerance)
                else:
                    self.assertEqual(live, case["predict"])
                replayed = n4core.N4mRolePipeline.from_json(path)
                self.assertEqual(replayed.predict(x_test).tolist(), live)
                self.assertEqual(fitted.retrain(x_train, case["y_train"]).predict(x_test).tolist(), live)

    def test_named_envelope_keeps_column_identity_and_training_rows(self) -> None:
        names = PYTHON_NAMED["feature_names"]
        replayed = n4core.N4mRolePipeline.from_json(json.dumps(PYTHON_NAMED["envelope"]))
        self.assertEqual(replayed.feature_names, names)
        predicted = replayed.predict(self.frame(PYTHON_NAMED["x_test"], names))
        self.assertLessEqual(_max_abs_diff(predicted, PYTHON_NAMED["predict"]), 1e-12)
        with self.assertRaisesRegex(Exception, "retains training rows"):
            replayed.to_json()
        rewritten = json.loads(replayed.to_json(allow_training_rows=True))
        self.assertEqual(rewritten["feature_names"], names)
        self.assertEqual(_without_bytes(rewritten), _without_bytes(PYTHON_NAMED["envelope"]))

        refit = n4core.N4mRolePipeline.fit_recipe(
            PYTHON_NAMED["envelope"]["recipe"], self.frame(PYTHON_NAMED["x_train"], names), PYTHON_NAMED["y_train"])
        self.assertEqual(refit.feature_names, names)
        self.assertEqual(hashlib.sha256((FIXTURES / "n4m_roles_v8_python_named.json").read_bytes()).hexdigest(), NAMED_REFIT["input_sha256"])
        self.assertLessEqual(_max_abs_diff(refit.predict(self.frame(PYTHON_NAMED["x_test"], names)), NAMED_REFIT["predict"]), 1e-9)

    def test_memory_order_does_not_change_the_result(self) -> None:
        import numpy as np

        x, y = np.array(METHODS["x_train"]), np.array(METHODS["y2_train"])
        x_test = np.array(METHODS["x_test"])
        recipe = {"pipeline": METHODS_CASES["multi_target_supervised_transformer"]["steps"]}
        expected = [v for row in METHODS110["multi_target"]["predict"] for v in row]

        def strided(values):
            wide = np.full((2 * values.shape[0], 3 * values.shape[1]), 9.0)
            wide[::2, 1::3] = values
            return wide[::2, 1::3]

        def reversed_rows(values):
            return values[::-1].copy()[::-1]

        for layout in (np.asfortranarray, strided, reversed_rows):
            with self.subTest(layout.__name__):
                self.assertFalse(layout(x).flags["C_CONTIGUOUS"])
                fitted = n4core.N4mRolePipeline.fit_recipe(recipe, layout(x), layout(y))
                self.assertLessEqual(_max_abs_diff(fitted.predict(layout(x_test)).ravel(), expected), 1e-9)

    def test_transform_only_pipeline_requires_a_model_for_prediction(self) -> None:
        steps = METHODS_CASES["missing_terminal"]["steps"]
        fitted = n4core.N4mRolePipeline.fit_recipe({"pipeline": steps}, METHODS["x_train"], METHODS["y_train"])
        x = METHODS["x_test"]
        self.assertEqual(fitted.transform(x).shape, (len(x), len(x[0])))
        with self.assertRaisesRegex(Exception, "prediction requires a terminal"):
            fitted.predict(x)

    def test_refuses_missing_or_non_finite_labels_at_fit(self) -> None:
        recipe = PYTHON_TRAINED["classification"]["envelope"]["recipe"]
        x_train = PYTHON_TRAINED["x_train"]
        labels = [0.5 if label == "high" else 1.5 for label in PYTHON_TRAINED["classification"]["y_train"]]
        fitted = n4core.N4mRolePipeline.fit_recipe(recipe, x_train, labels)
        self.assertEqual(json.loads(fitted.to_json())["states"][-1]["class_names"], [0.5, 1.5])
        for bad, shown in ((float("nan"), "nan"), (float("inf"), "inf")):
            with self.subTest(shown), self.assertRaisesRegex(ValueError, re.escape("class labels must be finite (no NaN or infinity)")):
                n4core.N4mRolePipeline.fit_recipe(recipe, x_train, [bad, *labels[1:]])
        with self.assertRaisesRegex(ValueError, "no booleans"):
            n4core.N4mRolePipeline.fit_recipe(recipe, x_train, [label == 0.5 for label in labels])

    def test_refuses_ragged_or_contradictory_targets(self) -> None:
        recipe = {"pipeline": [{"class": "n4m:models.regularized.ridge", "params": {"alpha": 1}}]}
        x_train, y = METHODS["x_train"], METHODS["y2_train"]
        n4core.N4mRolePipeline.fit_recipe(recipe, x_train, y)
        ragged = copy.deepcopy(y)
        ragged[1], ragged[2] = [10], [20, 21, 22]
        for name, target in (("ragged", ragged), ("short", y[1:]), ("long", [*y, y[0]]), ("no column", [[] for _ in y])):
            with self.subTest(name), self.assertRaises(ValueError):
                n4core.N4mRolePipeline.fit_recipe(recipe, x_train, target)
        with self.assertRaises(ValueError):
            n4core.N4mRolePipeline.fit_recipe(recipe, [[*row, 123] if i == 0 else row for i, row in enumerate(x_train)], y)

    def test_exports_the_recipe_the_states_attest(self) -> None:
        recipe = copy.deepcopy(PYTHON_TRAINED["regression"]["envelope"]["recipe"])
        x_train, x_test, y_train = PYTHON_TRAINED["x_train"], PYTHON_TRAINED["x_test"], PYTHON_TRAINED["regression"]["y_train"]
        fitted = n4core.N4mRolePipeline.fit_recipe(recipe, x_train, y_train)
        recipe["pipeline"][-1]["params"]["n_components"] = 1
        fitted.recipe["pipeline"][-1]["params"]["n_components"] = 1
        text = fitted.to_json()
        self.assertEqual(json.loads(text)["recipe"], PYTHON_TRAINED["regression"]["envelope"]["recipe"])
        replayed = n4core.N4mRolePipeline.from_json(text)
        self.assertEqual(replayed.predict(x_test).tolist(), fitted.predict(x_test).tolist())
        self.assertEqual(fitted.retrain(x_train, y_train).predict(x_test).tolist(), fitted.predict(x_test).tolist())


if __name__ == "__main__":
    unittest.main()
