"""Callback-free CV/REFIT through the native Methods estimator controllers.

``run_cv_refit_methods_in_process`` runs the compat-DSL campaign of
``run_cv_refit_in_process`` with every node served by a native n4m role
controller. The tests need an explicit libn4m (``N4M_LIBRARY_PATH``); numeric
equality with direct n4m estimators is asserted by the dag-ml-core tests.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import unittest

import dag_ml
import nirs4all_core._native as native

LIBRARY = os.environ.get("N4M_LIBRARY_PATH")
FINGERPRINT = "a" * 64
N_SAMPLES = 12
N_FEATURES = 6


def _sample(index: int) -> str:
    return f"sample:{index:02d}"


def _envelope(*, content: bool = True, excluded: frozenset[int] = frozenset()) -> dict:
    relations = {
        "records": [
            {"observation_id": f"observation:{index:02d}", "sample_id": _sample(index)}
            | ({"excluded": True} if index in excluded else {})
            for index in range(N_SAMPLES)
        ]
    }
    envelope = {
        "schema_version": 1,
        "schema_fingerprint": FINGERPRINT,
        "plan_fingerprint": "b" * 64,
        "relation_fingerprint": dag_ml.sample_relation_set_fingerprint_json(json.dumps(relations)),
        "coordinator_relations": relations,
    }
    if content:
        envelope["data_content_fingerprint"] = "c" * 64
        envelope["target_content_fingerprint"] = "d" * 64
    return envelope


def _dsl(envelope: dict, steps: list[dict]) -> dict:
    ids = [_sample(index) for index in range(N_SAMPLES)]
    folds = []
    for fold in range(3):
        validation = ids[fold * 4:(fold + 1) * 4]
        folds.append({
            "fold_id": f"fold:{fold}",
            "train_sample_ids": [sample for sample in ids if sample not in validation],
            "validation_sample_ids": validation,
            "metadata": {},
        })
    return {
        "id": "methods-lane",
        "pipeline": steps,
        "split_invocation": {
            "id": "split:outer",
            "controller_id": None,
            "params": {"kind": "kfold", "n_splits": 3, "shuffle": False},
            "fold_set": {"id": "folds.outer", "sample_ids": ids, "folds": folds, "sample_groups": {}},
        },
        "data_bindings": [{
            "node_id": "transform:compat.0",
            "input_name": "x",
            "request_id": "nir-to-tabular",
            "schema_fingerprint": envelope["schema_fingerprint"],
            "plan_fingerprint": envelope["plan_fingerprint"],
            "relation_fingerprint": envelope["relation_fingerprint"],
            "output_representation": "tabular_numeric",
            "feature_set_id": "x",
            "source_ids": ["nir"],
            "require_relations": True,
        }],
    }


def _steps(model: str, **params: object) -> list[dict]:
    return [
        {"ref": "n4m:preprocessing.scatter.snv", "params": {"method_id": "preprocessing.scatter.snv"}},
        {"model": f"n4m:{model}", "params": {"method_id": model, **params}},
    ]


def _inputs(labels: bool = False) -> dict:
    x = [[math.sin(0.7 * row + 0.3 * col) + 0.1 * col for col in range(N_FEATURES)] for row in range(N_SAMPLES)]
    y = [[float(row % 3)] if labels else [0.5 * row + math.cos(row)] for row in range(N_SAMPLES)]
    return {"transform:compat.0.x": {
        "sample_ids": [_sample(index) for index in range(N_SAMPLES)],
        "x": x,
        "y": y,
        "target_names": ["y"],
    }}


def _run(dsl: dict, envelope: dict, inputs: dict, metric: str = "rmse", **options: object) -> tuple[dict, dict]:
    payload_json, payloads = native.run_cv_refit_methods_in_process(
        json.dumps(dsl), json.dumps(envelope), json.dumps(inputs), LIBRARY, metric, **options,
    )
    return json.loads(payload_json), payloads


@unittest.skipUnless(LIBRARY, "native Methods lane tests require N4M_LIBRARY_PATH")
class MethodsCvRefitInProcessTests(unittest.TestCase):
    def test_role_chain_trains_scores_and_exports_n4me_without_a_callback(self) -> None:
        envelope = _envelope()
        payload, payloads = _run(_dsl(envelope, _steps("models.pls.cppls", n_components=2)), envelope, _inputs())

        reports = {(report["partition"], report.get("fold_id")) for report in payload["scores"]["reports"]}
        for fold in ("fold:0", "fold:1", "fold:2"):
            for partition in ("validation", "train", "train_pool"):
                self.assertIn((partition, fold), reports)
        self.assertIn(("validation", "avg"), reports)
        self.assertIn(("final", None), reports)

        records = payload["refit_artifacts"]
        self.assertEqual(
            {(record["node_id"], record["controller_id"]) for record in records},
            {("transform:compat.0", "controller:n4m.transformer"), ("model:compat.1", "controller:n4m.regressor")},
        )
        self.assertEqual(set(payloads), {record["artifact"]["id"] for record in records})
        for record in records:
            artifact = record["artifact"]
            state = payloads[artifact["id"]]
            self.assertEqual(artifact["kind"], "n4m_estimator")
            self.assertEqual(artifact["content_fingerprint"], hashlib.sha256(state).hexdigest())
            self.assertEqual(artifact["native_estimator_descriptor"]["format"], "N4ME")

        # Identity-keyed OOF rows cover every sample exactly once.
        validation = [
            block
            for frame in payload["node_results"]
            for block in frame.get("predictions", [])
            if block["partition"] == "validation" and block["producer_node"] == "model:compat.1"
        ]
        self.assertEqual(sorted(sample for block in validation for sample in block["sample_ids"]), sorted(_inputs()["transform:compat.0.x"]["sample_ids"]))

    def test_parameter_sweep_selects_natively(self) -> None:
        envelope = _envelope()
        dsl = _dsl(envelope, _steps("models.pls.cppls", n_components=1))
        dsl["pipeline"][1]["generators"] = [{"kind": "range", "param": "n_components", "start": 1, "stop": 3, "step": 1}]
        payload, _ = _run(dsl, envelope, _inputs())
        self.assertEqual(len(payload["variant_catalog"]), 3)
        self.assertEqual(len(payload["selected_refit_variant_ids"]), 1)
        variants = {report.get("variant_id") for report in payload["scores"]["reports"] if report.get("fold_id") == "avg"}
        self.assertEqual(len(variants), 3)
        # Every call has its time: two steps in three folds for each variant, then the refit of the best one.
        calls = [(call["phase"], call["variant_id"]) for call in payload["node_timings"]]
        self.assertTrue(all(call["elapsed_ns"] > 0 for call in payload["node_timings"]))
        self.assertEqual(sorted(calls), sorted([
            *(("FIT_CV", variant["variant_id"]) for variant in payload["variant_catalog"] for _ in range(6)),
            *(("REFIT", variant) for variant in payload["selected_refit_variant_ids"] for _ in range(2)),
        ]))

    def test_classifier_scores_class_ids(self) -> None:
        envelope = _envelope()
        payload, _ = _run(
            _dsl(envelope, _steps("models.classification.pls_logistic", n_components=2)),
            envelope, _inputs(labels=True), metric="balanced_accuracy",
        )
        blocks = [
            block
            for frame in payload["node_results"]
            for block in frame.get("predictions", [])
            if block["producer_node"] == "model:compat.1"
        ]
        self.assertTrue(blocks)
        self.assertTrue(all(value[0] in (0.0, 1.0, 2.0) for block in blocks for value in block["values"]))
        probabilities = [
            block for frame in payload["node_results"] for block in frame.get("classification_probabilities", [])
        ]
        cv = [block for block in probabilities if block.get("fold_id") is not None]
        self.assertEqual({block["partition"] for block in cv}, {"validation", "train", "train_pool"})
        expected = {
            (partition, f"fold:{number}")
            for number in range(3)
            for partition in ("validation", "train", "train_pool")
        }
        expected.update((partition, fold) for fold in ("avg", "w_avg") for partition in ("validation", "train"))
        expected.add(("final", None))
        self.assertEqual(len(probabilities), len(expected))
        self.assertEqual({(block["partition"], block.get("fold_id")) for block in probabilities}, expected)
        final, = (block for block in probabilities if block["partition"] == "final")
        self.assertEqual(final["sample_ids"], _inputs(labels=True)["transform:compat.0.x"]["sample_ids"])
        self.assertEqual(final["class_labels"], [0.0, 1.0, 2.0])
        self.assertEqual(len(final["values"]), N_SAMPLES)
        for row in final["values"]:
            self.assertEqual(len(row), 3)
            self.assertTrue(all(0 <= value <= 1 for value in row))
            self.assertAlmostEqual(sum(row), 1.0, places=12)

    def test_host_operators_and_unattested_targets_are_refused(self) -> None:
        envelope = _envelope()
        steps = _steps("models.pls.cppls", n_components=2)
        steps[0] = {"class": "sklearn.preprocessing.StandardScaler"}
        with self.assertRaisesRegex(dag_ml.DagMlError, "controller"):
            _run(_dsl(envelope, steps), envelope, _inputs())

        unattested = _envelope(content=False)
        with self.assertRaisesRegex(dag_ml.DagMlError, "target-bound"):
            _run(_dsl(unattested, _steps("models.pls.cppls", n_components=2)), unattested, _inputs())

        # Inputs must exactly cover the plan's data bindings.
        with self.assertRaisesRegex(dag_ml.DagMlError, "exactly cover"):
            _run(_dsl(envelope, _steps("models.pls.cppls", n_components=2)), envelope, {})

    def test_fold_local_train_exclusion_trains_listed_rows_and_refit_excludes(self) -> None:
        # sample:05 is relation-excluded (the REFIT-level filter); the host's
        # fold-local filters kept it in fold:0 and fold:2's train lists.
        envelope = _envelope(excluded=frozenset({5}))

        def fit_rows(payload: dict, partition: str) -> dict:
            return {
                block.get("fold_id"): sorted(block["sample_ids"])
                for frame in payload["node_results"]
                for block in frame.get("predictions", [])
                if block["partition"] == partition and block["producer_node"] == "model:compat.1"
            }

        relations, _ = _run(_dsl(envelope, _steps("models.pls.cppls", n_components=2)), envelope, _inputs())
        fold_local_dsl = _dsl(envelope, _steps("models.pls.cppls", n_components=2))
        fold_local_dsl["split_invocation"]["fold_set"]["train_exclusion"] = "fold_local"
        fold_local, _ = _run(fold_local_dsl, envelope, _inputs())

        excluded = _sample(5)
        relation_train = fit_rows(relations, "train")
        local_train = fit_rows(fold_local, "train")
        for fold in ("fold:0", "fold:2"):
            self.assertNotIn(excluded, relation_train[fold])
            self.assertIn(excluded, local_train[fold])
            self.assertEqual(sorted(local_train[fold]), sorted([*relation_train[fold], excluded]))
        # Validation views are unchanged: the excluded sample is still validated in fold:1.
        self.assertEqual(fit_rows(relations, "validation"), fit_rows(fold_local, "validation"))
        self.assertIn(excluded, fit_rows(fold_local, "validation")["fold:1"])
        # The relation bit still removes it from the REFIT training cohort.
        self.assertEqual(fit_rows(relations, "final"), fit_rows(fold_local, "final"))
        self.assertNotIn(excluded, [sample for rows in fit_rows(fold_local, "final").values() for sample in rows])

    def test_external_test_is_separate_through_transform_cv_and_refit(self) -> None:
        import numpy as np
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        from nirs4all_core import methods

        envelope = _envelope()
        inputs = _inputs()
        source = inputs["transform:compat.0.x"]
        train_ids = source["sample_ids"]
        test_ids = ["heldout:z", "heldout:a"]
        test_x = [[23.0, -31.0, 4.0, 12.0, 9.0, -14.0], [-4.0, 4.0, 28.0, -13.0, 8.0, 3.0]]
        test_y = [[910.0], [-450.0]]

        def fingerprint(value: object) -> str:
            return hashlib.sha256(json.dumps(value).encode("utf-8")).hexdigest()

        attested = dag_ml.attach_predict_cohort_to_envelope(envelope, {
            "role": "external_test",
            "relations": {"records": [
                {"observation_id": f"obs:{sample}", "sample_id": sample} for sample in test_ids
            ]},
            "target_names": ["y"],
            "data_content_fingerprint": fingerprint(test_x),
            "target_content_fingerprint": fingerprint(test_y),
        }).to_dict()
        probe = {"transform:compat.0.x": {
            **source,
            "sample_ids": [*train_ids, *test_ids],
            "x": [*source["x"], *test_x],
            "y": [*source["y"], *test_y],
        }}
        steps = [
            {"ref": "n4m:preprocessing.scaling.standard_scale", "params": {"method_id": "preprocessing.scaling.standard_scale"}},
            {"model": "n4m:models.regularized.ridge", "params": {
                "method_id": "models.regularized.ridge", "alpha": 0.3,
                "center_x": True, "center_y": True, "scale_x": False,
            }},
        ]
        dsl = _dsl(attested, steps)
        dsl["data_bindings"][0]["view_policy"] = {"include_refit_test_view": True}

        def run(data: dict, rows: dict, *, refit: bool) -> dict:
            payload, _ = methods.run_cv_refit_methods_in_process(
                json.dumps(dsl), json.dumps(data), json.dumps(rows), LIBRARY, "rmse", refit=refit,
            )
            return json.loads(payload)

        def blocks(payload: dict) -> dict:
            model_blocks = [
                block for frame in payload["node_results"] for block in frame.get("predictions", [])
                if block["producer_node"] == "model:compat.1"
            ]
            by_scope = {(block["partition"], block.get("fold_id")): block for block in model_blocks}
            self.assertEqual(len(by_scope), len(model_blocks))
            return by_scope

        baseline = blocks(run(envelope, inputs, refit=True))
        x = np.asarray(source["x"])
        y = np.asarray(source["y"])
        future = dict(zip(test_ids, test_x, strict=True))
        canonical = sorted(test_ids)
        expected_test = np.array([future[sample] for sample in canonical])
        folds = dsl["split_invocation"]["fold_set"]["folds"]
        for refit in (False, True):
            with self.subTest(refit=refit):
                payload = run(attested, probe, refit=refit)
                self.assertEqual(len(payload["refit_artifacts"]), 2 if refit else 0)
                actual = blocks(payload)
                expected_scopes = {("test", fold["fold_id"]) for fold in folds}
                if refit:
                    expected_scopes.add(("test", None))
                self.assertEqual({key for key in actual if key[0] == "test"}, expected_scopes)
                self.assertEqual(
                    {key: block for key, block in actual.items() if key[0] != "test"},
                    {key: block for key, block in baseline.items() if refit or key[0] != "final"},
                )
                for fold in folds:
                    fold_id = fold["fold_id"]
                    self.assertEqual(actual["train", fold_id]["sample_ids"], fold["train_sample_ids"])
                    self.assertEqual(actual["validation", fold_id]["sample_ids"], fold["validation_sample_ids"])
                if refit:
                    self.assertEqual(actual["final", None]["sample_ids"], train_ids)
                else:
                    self.assertNotIn(("final", None), actual)

                training_by_fold = {fold["fold_id"]: fold["train_sample_ids"] for fold in folds}
                for _, fold_id in expected_scopes:
                    fitting = [train_ids.index(sample) for sample in training_by_fold.get(fold_id, train_ids)]
                    oracle = make_pipeline(StandardScaler(), Ridge(alpha=0.3)).fit(x[fitting], y[fitting])
                    test = actual["test", fold_id]
                    self.assertEqual(test["sample_ids"], canonical)
                    self.assertEqual(test["target_names"], ["y"])
                    values = oracle.predict(expected_test).reshape(len(test_ids), 1)
                    np.testing.assert_allclose(test["values"], values, rtol=1e-10, atol=1e-10)

    def test_matrices_as_bytes_equal_the_json_inputs_bit_by_bit(self) -> None:
        envelope = _envelope()
        dsl = _dsl(envelope, _steps("models.pls.cppls", n_components=2))
        source = _inputs()["transform:compat.0.x"]
        source["x"][0][:3] = [-0.0, 5e-324, 0.1 + 0.2]

        def pack(rows: list[list[float]]) -> tuple[bytes, int, int]:
            return b"".join(struct.pack("<d", value) for row in rows for value in row), len(rows), len(rows[0])

        def run(rows: dict, **options: object) -> tuple[str, dict]:
            payload, states = _run(dsl, envelope, {"transform:compat.0.x": rows}, **options)
            for frame in payload["node_results"]:
                frame.pop("operator_elapsed_ns", None)
            payload.pop("node_timings")
            return json.dumps(payload), states

        names = {**source, "x": [], "y": None}
        x, y = pack(source["x"]), pack(source["y"])
        self.assertEqual(run(names, matrices=(x, y)), run(source))

        def refusal(rows: dict, **options: object) -> str:
            with self.assertRaises(dag_ml.DagMlError) as caught:
                run(rows, **options)
            return str(caught.exception)

        short = {"sample_ids": source["sample_ids"][:-1]}
        self.assertEqual(refusal({**names, **short}, matrices=(x, y)), refusal({**source, **short}))
        self.assertIn("rows do not match sample identities", refusal({**names, **short}, matrices=(x, y)))
        self.assertEqual(refusal(names, matrices=((b"", 0, 0), y)), refusal({**source, "x": []}))
        rectangular = "`x` is not a non-empty rectangular matrix"
        for wrong in ((x[0], N_SAMPLES, N_FEATURES + 1), (x[0][:-1], *x[1:]), (x[0], 2**63, 2**63)):
            self.assertIn(rectangular, refusal(names, matrices=(wrong, y)))
        self.assertIn("`y` is not a non-empty", refusal(names, matrices=(x, (y[0], N_SAMPLES, 2))))
        for value, text in ((math.nan, "1 of 4 rows have missing values"), (math.inf, "contains an infinite value"), (-math.inf, "contains an infinite value")):
            broken = (struct.pack("<d", value) + x[0][8:], *x[1:])
            self.assertIn(text, refusal(names, matrices=(broken, y)))
        self.assertIn("both in JSON and in `matrices`", refusal(source, matrices=(x, y)))
        # Only immutable bytes are accepted: no buffer of the caller can change during or after the call.
        with self.assertRaises(TypeError):
            run(names, matrices=((bytearray(x[0]), *x[1:]), y))

    def test_core_binding_exposes_the_lane(self) -> None:
        from nirs4all_core import methods
        self.assertIs(methods.run_cv_refit_methods_in_process, native.run_cv_refit_methods_in_process)


if __name__ == "__main__":
    unittest.main()
