"""Real native CV and cold replay, compared with independent sklearn models."""

import copy
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from nirs4all_core._models import load_model
from nirs4all_core._native_pipeline import run_pipeline
from nirs4all_core._sdk import Sdk
from reads import folds, numbers
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def fixture(prefix=""):
    x = [[math.sin((r + 1) * (c + 1) * 0.13) + r * 0.11 + c * 0.2 for c in range(7)] for r in range(12)]
    ids = [f"{prefix}s{i}" for i in range(12)]
    return {"schema": "nirs4all.dataset.v1", "schema_version": 1, "origin_ids": ids, "fold_ids": [None] * 12,
            "dataset": {"schema": "nirs4all.multimodal-dataset", "schema_version": 1, "name": "workflow-fixture", "sample_ids": ids,
                        "sources": [{"name": "spectra", "sample_ids": ids, "representation_id": "signal_1d", "axes": ["sample", "wavelength"],
                                     "feature_names": None, "axis_units": {}, "axis_coordinates": {}, "array": {"dtype": "float64", "shape": [12, 7], "values": x}}],
                        "y": {"dtype": "float64", "shape": [12], "values": [2 * row[0] - row[2] + i * 0.13 for i, row in enumerate(x)]},
                        "groups": None, "partitions": {"dtype": "<U5", "shape": [12], "values": ["train"] * 12}}}


def recipe():
    return [
        {"class": "n4m:preprocessing.scaling.standard_scale"},
        {"model": {"class": "n4m:models.regularized.ridge", "params": {"scale_x": False, "alpha": {"_or_": [0.1, 1.0]}}}},
    ]


def pls_recipe():
    return {"schema": "dag-ml.pipeline-dsl.v1", "dsl": [
        {"model": {"class": "n4m:models.pls.pls_regression",
                   "params": {"solver": "nipals", "scale_x": True, "scale_y": True, "n_components": {"_or_": [1, 2]}}}},
    ]}


def saved_run(path, run_id, data=None):
    """The folder of results and the model file of a run."""
    path.mkdir(parents=True, exist_ok=True)
    results = run_pipeline(data or fixture(), pls_recipe(), run_id=run_id)
    return results.save(path / "results"), results.export(path / "model.n4a")


class MethodsLookupTest(unittest.TestCase):
    def test_installed_library_and_explicit_overrides(self):
        from unittest.mock import patch

        from nirs4all_core._native_pipeline import _library

        with patch.dict(os.environ, {}):
            os.environ.pop("N4M_LIBRARY_PATH", None)
            os.environ.pop("N4M_LIB_PATH", None)
            with patch("nirs4all_core._native_pipeline.find_spec", return_value=None):
                with self.assertRaisesRegex(ValueError, "methods_library_path"):
                    _library(None)
            import n4m

            self.assertEqual(_library(None), str(Path(n4m.library_path()).resolve()))
            os.environ["N4M_LIB_PATH"] = "secondary"
            self.assertEqual(_library(None), str(Path("secondary").resolve()))
            os.environ["N4M_LIB_PATH"] = str(Path(n4m.library_path()).parent)
            self.assertEqual(_library(None), str(Path(n4m.library_path()).resolve()))
            os.environ["N4M_LIBRARY_PATH"] = "primary"
            self.assertEqual(_library(None), str(Path("primary").resolve()))
            self.assertEqual(_library("explicit"), str(Path("explicit").resolve()))


@unittest.skipUnless(
    os.environ.get("NIRS4ALL_CORE_CLI") and os.environ.get("N4M_LIBRARY_PATH"),
    "real native runtime required",
)
class NativePipelineTest(unittest.TestCase):
    def test_a_branch_by_metadata_predicts_from_the_columns_of_the_new_rows(self):
        case = json.loads(
            (Path(__file__).resolve().parents[3] / "tests/parity/fixtures/native_stack.json").read_bytes()
        )
        data = copy.deepcopy(case["dataset"])
        count = len(data["dataset"]["sample_ids"])
        data["dataset"]["metadata"] = {"site": [["north", "south"][i % 2] for i in range(count)]}
        model = run_pipeline(data, {"schema": "dag-ml.pipeline-dsl.v1", "dsl": [
            {"branch": {"by_metadata": "site", "steps": [{"class": "n4m:preprocessing.scaling.standard_scale"}]}},
            {"merge": "features"},
            {"model": {"class": "n4m:models.regularized.ridge", "params": {"alpha": 1.0}}},
        ]})

        def predict(metadata):
            rows = copy.deepcopy(data)
            rows["dataset"]["metadata"] = metadata
            return model.predict(rows).predicted.tolist()

        north = ["north"] * count
        self.assertEqual(predict({"site": north, "plot": north}), predict({"site": north}))
        self.assertNotEqual(predict({"site": ["south", *north[1:]]}), predict({"site": north}))
        for metadata, text in ((None, "`site`"), ({"site": ["east", *north[1:]]}, "`east`")):
            with self.assertRaisesRegex(ValueError, text):
                predict(metadata)

    def test_oof_selection_refit_fresh_replay_and_metadata_refusals(self):
        data = fixture()
        model = run_pipeline(data, recipe())
        # IO keeps the declared float64 record values (f64-backed matrices since
        # IO 0.3.0), so the independent scikit-learn oracle fits those exact values.
        x = np.asarray(
            data["dataset"]["sources"][0]["array"]["values"], dtype=np.float64
        )
        y = np.asarray(data["dataset"]["y"]["values"], dtype=np.float64)
        positions = {sample: i for i, sample in enumerate(data["origin_ids"])}
        errors = []
        for alpha in [0.1, 1.0]:
            predicted = np.empty(len(y))
            for learned, held in folds(model):
                train, val = [positions[s] for s in learned], [positions[s] for s in held]
                oracle = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(
                    x[train], y[train]
                )
                predicted[val] = oracle.predict(x[val])
            errors.append(np.mean((predicted - y) ** 2))
        alpha = [0.1, 1.0][int(errors[1] < errors[0])]
        expected = (
            make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(x, y).predict(x)
        )
        values = model.predict(x, sample_ids=data["origin_ids"]).predicted
        np.testing.assert_allclose(values, expected, rtol=2e-9, atol=2e-9)
        self.assertEqual(model.best.params["alpha"], alpha)
        self.assertEqual([step["operator"] for step in model.best.steps], ["n4m:preprocessing.scaling.standard_scale"])
        with tempfile.TemporaryDirectory() as directory:
            saved = model.export(Path(directory) / "model.n4a")
            loaded = load_model(saved, Sdk())
            np.testing.assert_equal(loaded.predict(x, sample_ids=data["origin_ids"]).predicted, values)
            code = (
                "import json, sys; import numpy as np; from nirs4all_core._models import load_model; from nirs4all_core._sdk import Sdk; "
                "print(json.dumps(load_model(sys.argv[1], Sdk()).predict(np.array(json.loads(sys.argv[2])), json.loads(sys.argv[3])).predicted.tolist()))"
            )
            cold = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    code,
                    str(saved),
                    json.dumps(x.tolist()),
                    json.dumps(data["origin_ids"]),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(cold.returncode, 0, cold.stderr)
            np.testing.assert_equal(json.loads(cold.stdout), values)

    def test_declared_group_folds_and_multitarget(self):
        data = fixture()
        ids = data["origin_ids"]
        data["dataset"]["groups"] = {
            "dtype": "<U3",
            "shape": [12],
            "values": [f"g{i // 2}" for i in range(12)],
        }
        # Without a splitter, two folds alternate over the groups.
        held = [{ids.index(sample) for sample in names} for _, names in folds(run_pipeline(data, recipe()))]
        self.assertEqual(sorted(map(sorted, held)), [[0, 1, 4, 5, 8, 9], [2, 3, 6, 7, 10, 11]])
        data["fold_ids"] = [f"f{(i // 2) % 3}" for i in range(12)]
        original = data["dataset"]["y"]["values"]
        data["dataset"]["y"] = {
            "dtype": "float64",
            "shape": [12, 2],
            "values": [[v, 2 * v + 1] for v in original],
        }
        data["dataset"]["target_names"] = ["protein", "moisture"]
        model = run_pipeline(data, recipe())
        self.assertEqual(len(folds(model)), 3)
        group = dict(zip(ids, data["dataset"]["groups"]["values"], strict=True))
        for learned, held in folds(model):
            self.assertFalse({group[name] for name in learned} & {group[name] for name in held})
        x = np.array(data["dataset"]["sources"][0]["array"]["values"][:2])
        new = model.predict(x, sample_ids=["fresh1", "fresh2"])
        self.assertEqual([target["name"] for target in new.targets], ["protein", "moisture"])
        self.assertEqual(new.predicted.shape, (2, 2))
        np.testing.assert_allclose(new.predicted[:, 1], 2 * new.predicted[:, 0] + 1, rtol=2e-7, atol=2e-7)
        full_x = np.asarray(
            data["dataset"]["sources"][0]["array"]["values"], dtype=np.float64
        )
        full_y = np.asarray(data["dataset"]["y"]["values"], dtype=np.float64)
        positions = {sample: i for i, sample in enumerate(ids)}
        losses = []
        for alpha in [0.1, 1.0]:
            oof = np.zeros_like(full_y)
            for learned, held in folds(model):
                train, val = [positions[s] for s in learned], [positions[s] for s in held]
                oof[val] = (
                    make_pipeline(StandardScaler(), Ridge(alpha=alpha))
                    .fit(full_x[train], full_y[train])
                    .predict(full_x[val])
                )
            losses.append(np.mean((oof - full_y) ** 2))
        chosen = [0.1, 1.0][int(losses[1] < losses[0])]
        for target in range(2):
            oracle = make_pipeline(StandardScaler(), Ridge(alpha=chosen)).fit(
                full_x, full_y[:, target]
            )
            np.testing.assert_allclose(new.predicted[:, target], oracle.predict(x), atol=2e-7, rtol=2e-7)
        bad = copy.deepcopy(data)
        bad["fold_ids"][1] = "other"
        with self.assertRaisesRegex((ValueError, RuntimeError), "group.*cross"):
            run_pipeline(bad, recipe())

    def test_binary_pls_lda_matches_independent_sklearn_latent_oracle(self):
        from sklearn.cross_decomposition import PLSRegression
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

        data = fixture()
        labels = np.asarray([(i // 2) % 2 for i in range(12)])
        data["dataset"]["task_type"] = "classification"
        data["dataset"]["y"] = {
            "dtype": "int64",
            "shape": [12],
            "values": labels.tolist(),
        }
        pipeline = [{"model": {"class": "n4m:models.classification.pls_lda", "params": {"n_components": 1}}}]
        model = run_pipeline(data, pipeline)
        x = np.asarray(
            data["dataset"]["sources"][0]["array"]["values"], dtype=np.float64
        )
        dummy = np.eye(2)[labels]
        latent = PLSRegression(n_components=1, scale=False).fit(x, dummy)
        lda = LinearDiscriminantAnalysis().fit(latent.x_scores_, labels)
        expected = lda.predict(latent.transform(x))
        new = model.predict(x, sample_ids=data["origin_ids"])
        np.testing.assert_array_equal(numbers(new.predicted), expected)
        self.assertEqual(new.classes, ["0", "1"])
        # Labels travel as exact int64: 2**24 + 1 has no float32 representation
        # and must come back unchanged, on the same fitted decisions.
        wide = copy.deepcopy(data)
        wide["dataset"]["y"]["values"] = np.where(labels == 1, 2**24 + 1, 0).tolist()
        new = run_pipeline(wide, pipeline).predict(x, sample_ids=data["origin_ids"])
        self.assertEqual(new.predicted.tolist(), np.where(expected == 1, str(2**24 + 1), "0").tolist())
        # The precision guard remains at the exact bound: 2**53 - 1 is the last
        # portable integer label, and anything beyond it is refused.
        largest = copy.deepcopy(data)
        largest["dataset"]["y"]["values"] = np.where(labels == 1, 2**53 - 1, 0).tolist()
        new = run_pipeline(largest, pipeline).predict(x, sample_ids=data["origin_ids"])
        self.assertEqual({int(name) for name in new.predicted}, {0, 2**53 - 1})
        bad = copy.deepcopy(data)
        bad["dataset"]["y"]["values"][0] = 2**53
        with self.assertRaisesRegex(ValueError, "class label 9007199254740992 is not exact"):
            run_pipeline(bad, pipeline)

    def test_splitters_get_the_dataset_row_order(self):
        """Every splitter returns the folds of a direct Methods call.

        Sample IDs sort differently from the rows, so any reordering shows.
        """
        from n4m import roles

        rng = np.random.default_rng(3)
        rows = 24
        x, y = rng.normal(size=(rows, 5)), rng.normal(size=rows)
        ids = [f"s{i}" for i in rng.permutation(rows)]
        groups = rng.permutation(np.repeat(np.arange(8), 3))
        position = {name: i for i, name in enumerate(ids)}
        splitters = [m for m in roles.manifest()["methods"] if "splitter" in m["roles"]]
        self.assertGreaterEqual(len(splitters), 9)
        for method in splitters:
            names = {parameter["name"] for parameter in method["params"]}
            wanted = {"n_splits": 3, "seed": 5, "n_bins": 3, "test_size": 0.25}
            if "n_splits" in names:
                del wanted["test_size"]
            params = {name: value for name, value in wanted.items() if name in names}
            grouped = method["inputs"]["groups"] == "required"
            step = {"class": f"n4m:{method['method_id']}", "params": params}
            data = fixture()
            data["origin_ids"], data["fold_ids"] = ids, [None] * rows
            data["dataset"].update(
                sample_ids=ids,
                y={"dtype": "float64", "shape": [rows], "values": y.tolist()},
                partitions={"dtype": "<U5", "shape": [rows], "values": ["train"] * rows},
            )
            data["dataset"]["sources"][0].update(
                sample_ids=ids, array={"dtype": "float64", "shape": [rows, 5], "values": x.tolist()}
            )
            if grouped:
                step["params"] = {**params, "fit_inputs": {"groups": {"relations": True}}}
                data["dataset"]["groups"] = {
                    "dtype": "<U2", "shape": [rows], "values": [f"g{group}" for group in groups]
                }
            with self.subTest(method["method_id"]):
                fitted = run_pipeline(data, [{"split": step}, *recipe()])
                direct = roles.method_class(method["method_id"])(**params)
                target = y if method["inputs"]["y"] != "none" else None
                expected = [
                    (set(train.tolist()), set(test.tolist()))
                    for train, test in direct.split(x, target, groups if grouped else None)
                ]
                actual = [tuple({position[name] for name in side} for side in sides) for sides in folds(fitted)]
                self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
