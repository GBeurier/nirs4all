"""Real native CV and cold replay, compared with independent sklearn models."""

import copy
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from base64 import b64decode, b64encode
from pathlib import Path

import numpy as np
from nirs4all_core import NativePipeline, run_pipeline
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
    return {
        "steps": [
            {
                "method_id": "preprocessing.scaling.standard_scale",
                "role": "transformer",
                "params": {},
            },
            {
                "method_id": "models.regularized.ridge",
                "role": "regressor",
                "params": {"scale_x": False},
            },
        ],
        "candidates": [{"alpha": 0.1}, {"alpha": 1.0}],
    }


def pls_recipe():
    return {"schema": "dag-ml.pipeline-dsl.v1", "dsl": [
        {"model": {"class": "n4m:models.pls.pls_regression",
                   "params": {"solver": "nipals", "scale_x": True, "scale_y": True, "n_components": {"_or_": [1, 2]}}}},
    ]}


def saved_run(path, run_id, data=None):
    """The signed training rows of a recipe, for the native results reader."""
    import hashlib

    import dag_ml
    from nirs4all_core import _native

    model = run_pipeline(data or fixture(), pls_recipe(), run_id=run_id)
    archive = model.export(path / "model.n4a")
    record = model.to_dict()
    outcome = record["training_outcome"]
    bundle = outcome["execution_bundle"]
    bundle["raw_artifact_payloads"] = {
        item["artifact"]["id"]: record["states"][item["artifact"]["content_fingerprint"]]
        for item in bundle["refit_artifacts"]
    }
    rows = json.loads(_native.project_training_predictions_json(json.dumps(outcome), "fixture", "regression"))
    manifest = record["results"]["manifest"]
    del manifest["run"], manifest["score_links"]
    scores = outcome["score_set"]
    manifest["score_set_hash"] = hashlib.sha256(json.dumps(scores, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    directory = path / "results"
    directory.mkdir()
    dag_ml.write_native_results_v2(directory, manifest, scores, rows)
    return directory, archive


@unittest.skipUnless(
    os.environ.get("NIRS4ALL_CORE_CLI") and os.environ.get("N4M_LIBRARY_PATH"),
    "real native runtime required",
)
class NativePipelineTest(unittest.TestCase):
    def test_stack_fit_roundtrip_and_retrain(self):
        case = json.loads(
            (Path(__file__).resolve().parents[3] / "tests/parity/fixtures/native_stack.json").read_bytes()
        )
        data, stack = case["dataset"], case["stack"]
        with self.assertRaisesRegex(ValueError, "exactly one"):
            run_pipeline(data, recipe(), stack=stack)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            run_pipeline(data)
        with self.assertRaisesRegex(RuntimeError, "two or more bases"):
            run_pipeline(data, stack={**stack, "bases": stack["bases"][:1]})

        model = run_pipeline(data, stack=stack, operands={})
        self.assertEqual(model.config["stack"], stack)
        self.assertEqual(len(model.outcome["execution_bundle"]["refit_artifacts"]), 3)
        with tempfile.TemporaryDirectory() as directory:
            loaded = NativePipeline.load(model.export(Path(directory) / "stack.json"))
            retrained = loaded.retrain(data, operands={})
            for candidate in (loaded, retrained):
                query = case["query"]
                replay = candidate.predict(query["x"], sample_ids=query["sample_ids"])
                block, = replay["outputs"][0]["predictions"]
                self.assertEqual(block["sample_ids"], query["sample_ids"])
                np.testing.assert_allclose(
                    np.ravel(block["values"]), case["cold_predictions"], atol=1e-10, rtol=0
                )

    def test_a_branch_by_metadata_predicts_from_the_columns_of_the_new_rows(self):
        case = json.loads(
            (Path(__file__).resolve().parents[3] / "tests/parity/fixtures/native_stack.json").read_bytes()
        )
        data, query = copy.deepcopy(case["dataset"]), case["query"]
        count = len(data["dataset"]["sample_ids"])
        data["dataset"]["metadata"] = {"site": [["north", "south"][i % 2] for i in range(count)]}
        model = run_pipeline(data, {"schema": "dag-ml.pipeline-dsl.v1", "dsl": [
            {"branch": {"by_metadata": "site", "steps": [{"class": "n4m:preprocessing.scaling.standard_scale"}]}},
            {"merge": "features"},
            {"model": {"class": "n4m:models.regularized.ridge", "params": {"alpha": 1.0}}},
        ]})

        def predict(metadata):
            replay = model.predict(query["x"], sample_ids=query["sample_ids"], metadata=metadata)
            return replay["outputs"][0]["predictions"][0]["values"]

        north = ["north"] * len(query["x"])
        self.assertEqual(predict({"site": np.array(north), "plot": north}), predict({"site": north}))
        self.assertNotEqual(predict({"site": ["south", *north[1:]]}), predict({"site": north}))
        for metadata, text in ((None, "`site`"), ({"site": ["east", *north[1:]]}, "`east`")):
            with self.assertRaisesRegex(RuntimeError, text):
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
            for fold in model.outcome["effective_plan"]["fold_set"]["folds"]:
                train = [positions[s] for s in fold["train_sample_ids"]]
                val = [positions[s] for s in fold["validation_sample_ids"]]
                oracle = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(
                    x[train], y[train]
                )
                predicted[val] = oracle.predict(x[val])
            errors.append(np.mean((predicted - y) ** 2))
        alpha = [0.1, 1.0][int(errors[1] < errors[0])]
        expected = (
            make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(x, y).predict(x)
        )
        replay = model.predict(x, sample_ids=data["origin_ids"])
        values = replay["outputs"][0]["predictions"][0]["values"]
        np.testing.assert_allclose(
            np.asarray(values).reshape(-1), expected, rtol=2e-9, atol=2e-9
        )
        self.assertEqual({item["phase"] for item in replay["lineage"]}, {"PREDICT"})
        self.assertEqual(len(model.outcome["execution_bundle"]["refit_artifacts"]), 2)
        with tempfile.TemporaryDirectory() as directory:
            saved = model.export(Path(directory) / "model.json")
            loaded = NativePipeline.load(saved)
            np.testing.assert_equal(
                loaded.predict(x, sample_ids=data["origin_ids"])["outputs"],
                replay["outputs"],
            )
            code = "import json,sys; from nirs4all_core import NativePipeline; m=NativePipeline.load(sys.argv[1]); print(json.dumps(m.predict(json.loads(sys.argv[2]),sample_ids=json.loads(sys.argv[3]))['outputs'][0]['predictions'][0]['values']))"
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
        bad = model.to_dict()
        bad["config"]["pipeline"]["candidates"][0]["alpha"] = 100
        with self.assertRaisesRegex(RuntimeError, "signed training recipe"):
            NativePipeline.load(bad)
        bad = model.to_dict()
        name, state = next(iter(bad["states"].items()))
        bad["states"][name] = b64encode(b"?" + b64decode(state)[1:]).decode("ascii")
        with self.assertRaises(RuntimeError):
            NativePipeline.load(bad)

    def test_declared_group_folds_and_multitarget(self):
        data = fixture()
        ids = data["origin_ids"]
        data["dataset"]["groups"] = {
            "dtype": "<U3",
            "shape": [12],
            "values": [f"g{i // 2}" for i in range(12)],
        }
        # Without a splitter, two folds alternate over the groups.
        folds = run_pipeline(data, recipe()).outcome["effective_plan"]["fold_set"]["folds"]
        held = [{ids.index(sample) for sample in fold["validation_sample_ids"]} for fold in folds]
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
        self.assertEqual(len(model.outcome["effective_plan"]["fold_set"]["folds"]), 3)
        for fold in model.outcome["effective_plan"]["fold_set"]["folds"]:
            train = {
                data["dataset"]["groups"]["values"][ids.index(s)]
                for s in fold["train_sample_ids"]
            }
            val = {
                data["dataset"]["groups"]["values"][ids.index(s)]
                for s in fold["validation_sample_ids"]
            }
            self.assertFalse(train & val)
        x = data["dataset"]["sources"][0]["array"]["values"][:2]
        replay = model.predict(x, sample_ids=["fresh1", "fresh2"])
        block = replay["outputs"][0]["predictions"][0]
        self.assertEqual(block["target_names"], ["protein", "moisture"])
        self.assertEqual(np.asarray(block["values"]).shape, (2, 2))
        np.testing.assert_allclose(
            np.asarray(block["values"])[:, 1],
            2 * np.asarray(block["values"])[:, 0] + 1,
            rtol=2e-7,
            atol=2e-7,
        )
        full_x = np.asarray(
            data["dataset"]["sources"][0]["array"]["values"], dtype=np.float64
        )
        full_y = np.asarray(data["dataset"]["y"]["values"], dtype=np.float64)
        positions = {sample: i for i, sample in enumerate(ids)}
        losses = []
        for alpha in [0.1, 1.0]:
            oof = np.zeros_like(full_y)
            for fold in model.outcome["effective_plan"]["fold_set"]["folds"]:
                train = [positions[s] for s in fold["train_sample_ids"]]
                val = [positions[s] for s in fold["validation_sample_ids"]]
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
            np.testing.assert_allclose(
                np.asarray(block["values"])[:, target],
                oracle.predict(np.asarray(x)),
                atol=2e-7,
                rtol=2e-7,
            )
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
        pipeline = {
            "steps": [
                {
                    "method_id": "models.classification.pls_lda",
                    "role": "classifier",
                    "params": {"n_components": 1},
                }
            ],
            "candidates": [{"n_components": 1}],
        }
        model = run_pipeline(data, pipeline)
        x = np.asarray(
            data["dataset"]["sources"][0]["array"]["values"], dtype=np.float64
        )
        dummy = np.eye(2)[labels]
        latent = PLSRegression(n_components=1, scale=False).fit(x, dummy)
        lda = LinearDiscriminantAnalysis().fit(latent.x_scores_, labels)
        expected = lda.predict(latent.transform(x))
        replay = model.predict(x, sample_ids=data["origin_ids"])
        block = replay["outputs"][0]["predictions"][0]
        np.testing.assert_array_equal(np.asarray(block["values"]).ravel(), expected)
        self.assertEqual(
            replay["outputs"][0]["binding"]["prediction_kind"], "class_label"
        )
        self.assertEqual({item["phase"] for item in replay["lineage"]}, {"PREDICT"})
        # Labels travel as exact int64: 2**24 + 1 has no float32 representation
        # and must come back unchanged, on the same fitted decisions.
        wide = copy.deepcopy(data)
        wide["dataset"]["y"]["values"] = np.where(labels == 1, 2**24 + 1, 0).tolist()
        wide_block = run_pipeline(wide, pipeline).predict(
            x, sample_ids=data["origin_ids"]
        )["outputs"][0]["predictions"][0]
        np.testing.assert_array_equal(
            np.asarray(wide_block["values"]).ravel(),
            np.where(expected == 1, 2**24 + 1, 0),
        )
        # The precision guard remains at the exact bound: 2**53 - 1 is the last
        # portable integer label, and anything beyond it is refused.
        largest = copy.deepcopy(data)
        largest["dataset"]["y"]["values"] = np.where(labels == 1, 2**53 - 1, 0).tolist()
        largest_block = run_pipeline(largest, pipeline).predict(
            x, sample_ids=data["origin_ids"]
        )["outputs"][0]["predictions"][0]
        self.assertEqual(
            {int(value) for value in np.asarray(largest_block["values"]).ravel()},
            {0, 2**53 - 1},
        )
        bad = copy.deepcopy(data)
        bad["dataset"]["y"]["values"][0] = 2**53
        with self.assertRaisesRegex(RuntimeError, "class label 9007199254740992 is not exact"):
            run_pipeline(bad, pipeline)

    def test_partial_targets_fit_observed_rows_preserve_oof_and_cold_replay(self):
        data = fixture()
        data["schema"] = "nirs4all.dataset.v2"
        data["schema_version"] = 2
        # IO materializes the record in float64, so the oracle reads it there.
        x = np.asarray(
            data["dataset"]["sources"][0]["array"]["values"], dtype=np.float64
        )
        y = np.asarray(data["dataset"]["y"]["values"], dtype=np.float64)
        observed = np.ones((12, 2), dtype=bool)
        observed[[2, 5, 8], 0] = False
        observed[[1, 6, 9], 1] = False
        truth = np.column_stack([y, 2 * y + 1])
        data["dataset"]["y"] = {
            "dtype": "float64",
            "shape": [12, 2],
            "values": [
                [float(truth[i, t]) if observed[i, t] else None for t in range(2)]
                for i in range(12)
            ],
        }
        data["dataset"]["target_names"] = ["protein", "moisture"]
        data["dataset"]["target_mask"] = {
            "dtype": "bool",
            "shape": [12, 2],
            "values": observed.tolist(),
        }
        positions = {sample: i for i, sample in enumerate(data["origin_ids"])}
        for target in range(2):
            selected = recipe()
            selected["steps"][-1]["params"]["native_target_index"] = target
            model = run_pipeline(data, selected)
            errors = []
            for alpha in [0.1, 1.0]:
                predicted = np.zeros(12)
                for fold in model.outcome["effective_plan"]["fold_set"]["folds"]:
                    train = np.array([positions[s] for s in fold["train_sample_ids"]])
                    val = np.array(
                        [positions[s] for s in fold["validation_sample_ids"]]
                    )
                    scaler = StandardScaler().fit(x[train])
                    rows = train[observed[train, target]]
                    oracle = Ridge(alpha=alpha).fit(
                        scaler.transform(x[rows]), truth[rows, target]
                    )
                    predicted[val] = oracle.predict(scaler.transform(x[val]))
                errors.append(
                    np.mean(
                        (
                            predicted[observed[:, target]]
                            - truth[observed[:, target], target]
                        )
                        ** 2
                    )
                )
            alpha = [0.1, 1.0][int(errors[1] < errors[0])]
            scaler = StandardScaler().fit(x)
            oracle = Ridge(alpha=alpha).fit(
                scaler.transform(x[observed[:, target]]),
                truth[observed[:, target], target],
            )
            replay = model.predict(x, sample_ids=data["origin_ids"])
            block = replay["outputs"][0]["predictions"][0]
            self.assertEqual(
                block["target_names"], [data["dataset"]["target_names"][target]]
            )
            np.testing.assert_allclose(
                np.asarray(block["values"]).ravel(),
                oracle.predict(scaler.transform(x)),
                atol=2e-8,
                rtol=2e-8,
            )
            self.assertEqual({item["phase"] for item in replay["lineage"]}, {"PREDICT"})
        bad = copy.deepcopy(data)
        bad["dataset"]["target_mask"]["values"] = [
            [False, row[1]] for row in data["dataset"]["target_mask"]["values"]
        ]
        selected = recipe()
        selected["steps"][-1]["params"]["native_target_index"] = 0
        with self.assertRaisesRegex(RuntimeError, "no observed training target"):
            run_pipeline(bad, selected)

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
            step = {"method_id": method["method_id"], "role": "splitter", "params": params}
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
                step["fit_inputs"] = {"groups": {"relations": True}}
                data["dataset"]["groups"] = {
                    "dtype": "<U2", "shape": [rows], "values": [f"g{group}" for group in groups]
                }
            with self.subTest(method["method_id"]):
                fitted = run_pipeline(data, {"steps": [step, *recipe()["steps"]], "candidates": [{}]})
                direct = roles.method_class(method["method_id"])(**params)
                target = y if method["inputs"]["y"] != "none" else None
                expected = [
                    (set(train.tolist()), set(test.tolist()))
                    for train, test in direct.split(x, target, groups if grouped else None)
                ]
                actual = [
                    tuple({position[name] for name in fold[key]} for key in ("train_sample_ids", "validation_sample_ids"))
                    for fold in fitted.outcome["effective_plan"]["fold_set"]["folds"]
                ]
                self.assertEqual(actual, expected)
                self.assertEqual(
                    fitted.outcome["effective_plan"]["campaign"]["metadata"]["input_sample_ids"], ids
                )

    def test_rows_outside_the_train_partition_are_reported_and_never_used(self):
        """Values and labels of the other rows do not change the training."""
        data = fixture()
        data["dataset"]["partitions"]["dtype"] = "<U7"
        others = {1: "test", 7: "test", 4: "predict"}
        for row, partition in others.items():
            data["dataset"]["partitions"]["values"][row] = partition
        changed = copy.deepcopy(data)
        changed["dataset"]["target_mask"] = {
            "dtype": "bool", "shape": [12], "values": [row != 7 for row in range(12)]
        }
        changed["dataset"]["y"]["values"][1] = 4096.0
        for row in others:
            changed["dataset"]["sources"][0]["array"]["values"][row][0] = -512.0
        base = recipe()["steps"][-1]
        stack = {
            "method_id": "aom_pop.linear_ridge_stack",
            "bases": [
                {**base, "params": {"alpha": alpha, "center_x": True, "center_y": True, "scale_x": False}}
                for alpha in (0.1, 10.0)
            ],
            "inner_folds": 2,
            "ridge_lambda": 0.25,
        }
        for name, options in (("pipeline", {"pipeline": recipe()}), ("stack", {"stack": stack})):
            with self.subTest(name):
                first, second = (run_pipeline(record, **options).outcome for record in (data, changed))
                for outcome in (first, second):
                    self.assertEqual(
                        outcome["warnings"],
                        [
                            "not predicted during training: 1 rows of the `predict` partition",
                            "not predicted during training: 2 rows of the `test` partition",
                        ],
                    )
                    self.assertNotIn("test", {row["partition"] for row in outcome["score_set"]["reports"]})
                self.assertEqual(first["oof_averages"], second["oof_averages"])
                self.assertEqual(first["selected_variant_id"], second["selected_variant_id"])
        # The larger count comes first here; DAG-ML accepts only sorted warnings.
        data["dataset"]["partitions"]["values"] = ["train"] * 9 + ["predict"] * 2 + ["test"]
        self.assertEqual(
            run_pipeline(data, pipeline=recipe()).outcome["warnings"],
            [
                "not predicted during training: 1 rows of the `test` partition",
                "not predicted during training: 2 rows of the `predict` partition",
            ],
        )

    def test_an_operand_that_no_step_reads_is_reported(self):
        data = fixture()
        weights = {name: 1.0 + i for i, name in enumerate(data["dataset"]["sample_ids"])}
        plain = run_pipeline(data, recipe()).outcome
        outcome = run_pipeline(data, recipe(), operands={"metadata": {"reliability": weights}}).outcome
        self.assertEqual(
            outcome["warnings"], ["not used by any pipeline step: operands metadata.reliability"]
        )
        self.assertEqual(outcome["oof_averages"], plain["oof_averages"])


if __name__ == "__main__":
    unittest.main()
