"""Compare the public SDK U07 grid with direct Core controller execution in DAG-ML."""

import json
import os
import runpy
import tempfile
from collections import Counter
from pathlib import Path
from unittest import TestCase

import dag_ml
import nirs4all
import nirs4all_core as core
import numpy as np
from nirs4all_core.methods.multimodal import (
    MethodsMultimodalController,
    recipe_for_node,
)
from nirs4all_io.public_dataset import Dataset
from raw_u07 import check_predictions
from sklearn.base import clone
from sklearn.model_selection import ParameterGrid

EXAMPLE = "examples/user/02_data_handling/U07_multimodal.py"


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=2e-7, atol=2e-7, equal_nan=False)


def direct(request, inputs, data, path):
    """Reuse the signed campaign, with a new controller and no SDK runner."""
    plan = dag_ml.project_training_request(request).to_dict()["plan"]
    (node,) = request["graph"]["nodes"]
    (binding,) = plan["node_plans"][node["id"]]["data_bindings"]
    operator = node["operator"]
    ids = list(data.sample_ids)
    sources = {
        name: {
            "sample_ids": ids,
            "values": source.values,
            "descriptor": operator["source_schemas"][name],
        }
        for name, source in data.sources.items()
    }
    with MethodsMultimodalController(
        operators={node["id"]: operator},
        sources=sources,
        targets={"sample_ids": ids, "values": data.y},
        target_names=tuple(data.target_names),
        source_ids=tuple(binding["source_ids"]),
    ) as controller:
        training = dag_ml.execute_training(
            request,
            **inputs,
            op_callback=controller.operator,
            artifact_callback=controller.artifact,
            run_id="run:u07.grid",
            outcome_id="outcome:u07.grid",
            bundle_id="bundle:u07.grid",
        )
        package = training.export_portable_predictor_package(
            "predictor:u07.grid",
            fitted_artifact_mode="portable_required",
            artifact_load_mode="native_portable",
        )
        core.write_native_predictor_package(
            path,
            training.outcome.json().encode(),
            package.json().encode(),
            container_id="archive:u07.grid",
        )
        return controller.audit


def compare(sdk, direct):
    for key in (
        "training_request_fingerprint",
        "data_identities",
        "effective_plan",
        "training_influence",
        "score_set",
        "variant_oof_averages",
        "oof_averages",
        "ensemble_averages",
        "selected_variant_id",
        "selected_variant_fingerprint",
        "outputs",
    ):
        assert direct[key] == sdk[key], key


def verify_grid(outcome, audits, data, train, test, declaration):
    """Check all validation predictions by ID against independent sklearn fits."""
    plan = outcome["effective_plan"]
    folds = plan["fold_set"]
    ids = list(data.sample_ids)
    lookup = {name: index for index, name in enumerate(ids)}
    training = train["dataset"]["sample_ids"]
    assert folds["sample_ids"] == training
    group = dict(zip(ids, data.groups.tolist(), strict=True))

    def groups(names):
        return {group[name] for name in names}

    assert groups(training).isdisjoint(groups(test))
    assignment = dict(zip(training, train["fold_ids"], strict=True))
    scopes = {None: training}
    validation = {}
    for i, fold in enumerate(folds["folds"]):
        key = fold["fold_id"]
        assert key == f"fold{i}"
        scopes[key] = [s for s in training if assignment[s] != str(i)]
        validation[key] = [s for s in training if assignment[s] == str(i)]
        assert fold["train_sample_ids"] == scopes[key]
        assert fold["validation_sample_ids"] == validation[key]
        assert groups(scopes[key]).isdisjoint(groups(validation[key]))
    assert len(validation) == 3
    assert sorted(s for rows in validation.values() for s in rows) == sorted(training)
    influences = {f"fit_cv:{key}": scopes[key] for key in validation}
    influences.update({"refit:full": training, "select:selection:rmse": training})
    for entry in outcome["training_influence"]["entries"]:
        rows = influences.pop(entry["scope_id"])
        assert entry["physical_sample_ids"] == sorted(rows)
        assert entry["group_ids"] == sorted(groups(rows))
    assert not influences

    winner = outcome["selected_variant_id"]
    variants = {}
    for variant in plan["variants"]:
        (choice,) = variant["choices"].values()
        variants[variant["variant_id"]] = choice["value"]
    assert len(variants) == len(plan["variants"]) == 8
    assert list(variants.values()) == list(ParameterGrid(declaration["_grid_"]))
    (node,) = plan["node_plans"].values()
    assert node["params"] == variants[winner]
    # The retained winner reuses its original CV fits. Only its full REFIT is new.
    (graph_node,) = plan["graph_plan"]["graph"]["nodes"]
    recipes = {
        key: recipe_for_node(graph_node["operator"], params)
        for key, params in variants.items()
    }
    keys = {json.dumps(value, sort_keys=True): key for key, value in recipes.items()}
    expected_fits = Counter((key, fold) for key in variants for fold in validation)
    assert len(keys) == len(variants)
    expected_fits[winner, None] = 1
    for audit in audits:
        fits = Counter()
        for event in audit:
            if event["operation"] == "fit":
                assert event["sample_ids"] == scopes[event["fold"]]
                key = keys[json.dumps(event["recipe"], sort_keys=True)]
                fits[key, event["fold"]] += 1
        assert fits == expected_fits

    reports = outcome["score_set"]["reports"]
    assert outcome["score_set"]["selection_metric"] == "rmse"
    assert len(reports) == 47

    def score(variant, partition, fold, rows, predictions):
        (report,) = [
            r
            for r in reports
            if (r.get("variant_id"), r["partition"], r["fold_id"])
            == (variant, partition, fold)
        ]
        assert report["row_count"] == len(rows) and report["target_names"] == ["y"]
        assert (
            report["level"] == "sample" and report["producer_node"] == node["node_id"]
        )
        rmse = float(np.sqrt(np.mean((data.y[rows] - predictions) ** 2)))
        close(report["metrics"]["rmse"], rmse)
        return rmse

    def average_score(average, key, variant, partition, names, predictions):
        block, truth = average["predictions"], average["y_true"]
        assert block["partition"] == partition and block["fold_id"] == key
        assert block["unit_ids"] == truth["unit_ids"]
        ordered = [unit["id"] for unit in block["unit_ids"]]
        assert sorted(ordered) == sorted(names)
        rows = [lookup[s] for s in ordered]
        expected = dict(zip(names, predictions, strict=True))
        values = np.array([expected[s] for s in ordered])
        np.testing.assert_array_equal(truth["values"], data.y[rows, None])
        close(block["values"], values[:, None])
        return score(variant, partition, key, rows, values)

    def matrices(rows):
        return [s.values[rows] for s in data.sources.values()]

    averages = {
        item["variant_id"]: item["oof_averages"]
        for item in outcome["variant_oof_averages"]
    }
    assert len(averages) == len(outcome["variant_oof_averages"]) == 7
    assert winner not in averages
    averages[winner] = outcome["oof_averages"]
    estimator = declaration["model"]
    cv = {}
    full = [lookup[s] for s in training]
    test_predictions, validation_rmse = [], []
    external = [lookup[s] for s in test]
    for variant, params in variants.items():
        model = clone(estimator).set_params(**params)
        oof = np.empty(len(ids))
        for key, names in validation.items():
            fit = [lookup[s] for s in scopes[key]]
            valid = [lookup[s] for s in names]
            model.fit(matrices(fit), data.y[fit])
            oof[valid] = model.predict(matrices(valid))
            loss = score(variant, "validation", key, valid, oof[valid])
            if variant == winner:
                values = model.predict(matrices(external))
                score(variant, "test", key, external, values)
                test_predictions.append(values)
                validation_rmse.append(loss)
        for average, key in zip(averages[variant], ("avg", "w_avg"), strict=True):
            rmse = average_score(
                average, key, variant, "validation", training, oof[full]
            )
            if key == "avg":
                cv[variant] = rmse
    assert winner == min(cv, key=cv.get)
    # DAG-ML validation_score_weights uses inverse validation loss for
    # positive, distinct RMSEs. External test scores never enter the weights.
    losses = np.asarray(validation_rmse)
    assert losses.min() > 0 and not np.isclose(losses.min(), losses.max())
    equal, weighted = outcome["ensemble_averages"]
    average_score(equal, "avg", None, "test", test, np.mean(test_predictions, axis=0))
    average_score(
        weighted,
        "w_avg",
        None,
        "test",
        test,
        np.average(test_predictions, axis=0, weights=1.0 / losses),
    )
    model = (
        clone(estimator)
        .set_params(**variants[winner])
        .fit(matrices(full), data.y[full])
    )
    score(winner, "final", None, full, model.predict(matrices(full)))
    rmse = score(winner, "test", None, external, model.predict(matrices(external)))
    return cv[winner], rmse


def run(root, source):
    example = runpy.run_path(str(source))
    data = example["make_cohort"](17)
    pipeline = example["make_pipeline"](backend="methods")
    declaration = example["make_pipeline"](backend="sklearn")[-1]
    train = json.loads((root / "train.json").read_text())
    current = json.loads((root / "predict.json").read_text())
    fresh = Dataset.from_dict(current).multimodal
    assert len(fresh) == 12 and fresh.y is None
    assert set(fresh.sample_ids).isdisjoint(data.sample_ids)
    assert set(fresh.groups).isdisjoint(data.groups)
    ids = np.asarray(data.sample_ids)
    training = data.take(ids[data.partitions == "train"].tolist())
    test = ids[data.partitions == "test"].tolist()
    assert len(training) == 36 and len(test) == 12
    assert (
        Dataset(
            training, origin_ids=training.groups.tolist(), fold_ids=train["fold_ids"]
        ).to_dict()
        == train
    )
    with tempfile.TemporaryDirectory() as folder:
        paths = {host: Path(folder) / f"{host}.n4a" for host in ("sdk", "core")}
        result = nirs4all.run(
            pipeline,
            data,
            engine="dag-ml",
            random_state=17,
            verbose=0,
            save_charts=False,
            workspace_path=Path(folder) / "sdk",
        )
        try:
            request = result.methods_multimodal_training_request
            inputs = result.methods_multimodal_training_inputs
            sdk_audit = result.methods_multimodal_audit
            result.export(paths["sdk"])
            public_scores = [result.cv_best_score, result.best_rmse]
        finally:
            result.close()
        (envelope,) = inputs["data_envelopes"].values()
        assert envelope["predict_cohort"]["role"] == "external_test"
        assert envelope["predict_cohort"]["physical_sample_ids"] == test
        relations = inputs["relations"]["records"]
        # Coordinator relations are canonicalized by observation ID.
        assert [(r["sample_id"], r["group_id"]) for r in relations] == sorted(
            zip(training.sample_ids, training.groups, strict=True)
        )
        core_audit = direct(request, inputs, data, paths["core"])
        sdk, owner = [
            json.loads(core.read_archive_v2_payloads(path)["training_outcome"])
            for path in paths.values()
        ]
        compare(sdk, owner)
        scores = owner["score_set"]
        for changed in (
            {"selected_variant_id": None},
            {"score_set": {**scores, "reports": scores["reports"][:-1]}},
        ):
            with TestCase().assertRaises(AssertionError):
                compare(sdk, {**owner, **changed})
        expected = verify_grid(
            owner, [sdk_audit, core_audit], data, train, test, declaration
        )
        close(public_scores, expected)
        (node,) = request["graph"]["nodes"]
        params = owner["effective_plan"]["node_plans"][node["id"]]["params"]
        assert recipe_for_node(node["operator"], params) == json.loads(
            (root / "recipe.json").read_text()
        )
        observations = []
        for (host, path), outcome in zip(paths.items(), [sdk, owner], strict=True):
            replay = core.predict_multimodal_archive(path, current)
            assert replay["training_performed"] is False
            check_predictions(
                replay,
                current["dataset"]["sample_ids"],
                "y",
                json.loads((root / "expected.json").read_text())["values"],
                json.loads((root / "oracle-evidence.json").read_text())["predictions"],
            )
            plan = outcome["effective_plan"]
            observations.append(
                {
                    "host": host,
                    "operation": "select",
                    "case": "grid",
                    "outcome": "passed",
                    "request": outcome["training_request_fingerprint"],
                    "folds": plan["fold_set"]["folds"],
                    "groups": dict(
                        zip(data.sample_ids, data.groups.tolist(), strict=True)
                    ),
                    "candidates": plan["variants"],
                    "winner": outcome["selected_variant_id"],
                    "reports": outcome["score_set"]["reports"],
                    "sample_ids": replay["sample_ids"],
                    "values": replay["values"],
                }
            )
        print("U07 SDK and Core grid passed", public_scores)
        return observations


if __name__ == "__main__":
    run(
        Path(os.environ["NIRS4ALL_MULTIMODAL_FIXTURE"]),
        Path(os.environ["NIRS4ALL_SDK_SOURCE"]) / EXAMPLE,
    )
