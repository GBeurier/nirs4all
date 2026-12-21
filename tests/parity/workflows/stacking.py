"""Qualify nested OOF stacking and cold replay against independent Ridge fits."""

import json
import os
import shutil
import subprocess
from copy import deepcopy
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures/native_stack.json"
CASE = "nested-oof-ridge"


def oracle(case):
    import numpy as np
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    record = case["dataset"]
    data = record["dataset"]
    ids = data["sample_ids"]
    rows = {sample: index for index, sample in enumerate(ids)}
    x = np.asarray(data["sources"][0]["array"]["values"], dtype=float)
    y = np.asarray(data["y"]["values"], dtype=float)
    by_fold = {
        sample: fold
        for sample, fold, role in zip(
            ids, record["fold_ids"], data["partitions"]["values"], strict=True
        )
        if role == "train"
    }
    train = sorted(by_fold)
    strengths = [base["params"]["alpha"] for base in case["stack"]["bases"]]
    penalty = case["stack"]["ridge_lambda"]

    def fit(features, targets, alpha):
        return make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(
            features, targets
        )

    def idx(samples):
        return [rows[sample] for sample in samples]

    def base_outputs(fit_ids, query):
        ix = idx(fit_ids)
        return np.column_stack(
            [fit(x[ix], y[ix], alpha).predict(query) for alpha in strengths]
        )

    def meta_fit(samples):
        # DAG's unshuffled KFold sorts IDs then interleaves them into two folds.
        samples = sorted(samples)
        features = np.empty((len(samples), len(strengths)))
        for fold in (0, 1):
            valid = samples[fold::2]
            features[fold::2] = base_outputs(samples[1 - fold :: 2], x[idx(valid)])
        return fit(features, y[idx(samples)], penalty), features

    oof = {alpha: {} for alpha in strengths}
    oof["meta"] = {}
    for fold in sorted(set(by_fold.values())):
        fit_ids = [sample for sample in train if by_fold[sample] != fold]
        val_ids = [sample for sample in train if by_fold[sample] == fold]
        meta, _ = meta_fit(fit_ids)
        features = base_outputs(fit_ids, x[idx(val_ids)])
        for col, alpha in enumerate(strengths):
            oof[alpha].update(zip(val_ids, features[:, col], strict=True))
        oof["meta"].update(zip(val_ids, meta.predict(features), strict=True))

    meta, features = meta_fit(train)
    final = dict(zip(train, meta.predict(features), strict=True))
    query = np.asarray(case["query"]["x"])
    query_features = base_outputs(train, query)
    cold = meta.predict(query_features)
    # The incorrect in-sample stack must disagree substantially at these probes.
    leaky = fit(base_outputs(train, x[idx(train)]), y[idx(train)], penalty).predict(
        query_features
    )
    assert np.max(np.abs(leaky - cold)) > 1
    np.testing.assert_allclose(cold, case["cold_predictions"], atol=1e-10, rtol=0)
    return oof, final, cold


def verify_fit(model, case, expected_oof, expected_final):
    import numpy as np

    assert model["schema"] == "nirs4all.native-stack.v1"
    assert model["config"]["stack"] == case["stack"]
    outcome = model["training_outcome"]
    assert outcome["refit"]["status"] == "completed"
    assert len(outcome["execution_bundle"]["refit_artifacts"]) == 3

    plan = outcome["effective_plan"]
    nodes = {
        node: contract["params"].get("alpha", "meta")
        for node, contract in plan["node_plans"].items()
    }
    assert len(nodes) == 3 and set(nodes.values()) == set(expected_oof)
    seen = set()
    for block in outcome["oof_averages"]:
        d = block["predictions"]
        ids = [sample["id"] for sample in d["unit_ids"]]
        expected = expected_oof[nodes[d["producer_node"]]]
        assert d["partition"] == "validation"
        assert len(ids) == len(expected) and set(ids) == set(expected)
        np.testing.assert_allclose(
            np.ravel(d["values"]),
            [expected[sample] for sample in ids],
            atol=1e-10,
            rtol=0,
        )
        seen.add(d["producer_node"])
    assert seen == set(nodes)

    (block,) = outcome["outputs"][0]["predictions"]
    ids = block["sample_ids"]
    assert block["partition"] == "final" and nodes[block["producer_node"]] == "meta"
    assert len(ids) == len(expected_final) and set(ids) == set(expected_final)
    np.testing.assert_allclose(
        np.ravel(block["values"]),
        [expected_final[sample] for sample in ids],
        atol=1e-10,
        rtol=0,
    )
    influence = {
        sample
        for scope in outcome["training_influence"]["entries"]
        for sample in scope["physical_sample_ids"]
    }
    assert influence == set(expected_final)


def verify_cold(replay, query, expected):
    import numpy as np

    (block,) = replay["outputs"][0]["predictions"]
    assert block["sample_ids"] == query["sample_ids"]
    assert block["partition"] == "final"
    assert {node["phase"] for node in replay["lineage"]} == {"PREDICT"}
    np.testing.assert_allclose(np.ravel(block["values"]), expected, atol=1e-10, rtol=0)


def run(root, env):
    import nirs4all
    from nirs4all_core import NativePipeline, run_pipeline

    case = json.loads(FIXTURE.read_bytes())
    expected_oof, expected_final, expected_cold = oracle(case)
    query = case["query"]
    data, stack = case["dataset"], case["stack"]
    cli, library = os.environ["NIRS4ALL_CORE_CLI"], os.environ["N4M_LIBRARY_PATH"]

    def save(root, name, value):
        path = root / name
        path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")
        return path

    def execute(root, operation, request, name, *flags):
        output = root / name
        subprocess.run(
            [cli, operation, "--input", request, "--output", output, *flags],
            cwd=root,
            env=env,
            check=True,
        )
        return output

    method_flags = ("--methods-library", library)

    def exercise(root, data, run_id):
        fit_request = save(root, "fit.json", {"dataset": data, "stack": stack})
        save(root, "data.json", data)
        save(root, "stack.json", stack)
        save(root, "query.json", query)
        cli_model = execute(
            root,
            "pipeline-run",
            fit_request,
            "cli-model.json",
            *method_flags,
            "--source-id",
            "spectra",
            "--run-id",
            f"{run_id}:cli",
        )
        loaded = execute(root, "pipeline-load", cli_model, "cli-loaded.json")
        cli_record = json.loads(loaded.read_bytes())
        execute(
            root,
            "pipeline-predict",
            save(root, "cli-predict.json", {"model": cli_record, **query}),
            "cli-replay.json",
            *method_flags,
            "--run-id",
            f"{run_id}:cli:cold",
        )

        python_model = run_pipeline(data, stack=stack)
        python_saved = python_model.export(root / "python-model.json")
        save(
            root,
            "python-replay.json",
            NativePipeline.load(python_saved).predict(
                query["x"], sample_ids=query["sample_ids"]
            ),
        )

        sdk = nirs4all.run(
            {"stack": stack},
            data,
            engine="native",
            methods_library_path=library,
            verbose=0,
        )
        sdk_saved = save(root, "sdk-model.json", sdk.record)
        verify_cold(
            sdk.predict(query["x"], sample_ids=query["sample_ids"]),
            query,
            expected_cold,
        )
        save(
            root,
            "sdk-replay.json",
            NativePipeline.load(sdk_saved).predict(
                query["x"], sample_ids=query["sample_ids"]
            ),
        )

        visitor_env = dict(
            env,
            N4M_LIBRARY_PATH=library,
            NIRS4ALL_RAGGED_NODE=os.environ["NIRS4ALL_RAGGED_NODE"],
        )
        for host, exe, flags, suffix in (
            ("r", os.environ.get("RSCRIPT", "Rscript"), ("--vanilla",), "R"),
            ("octave", os.environ.get("OCTAVE", "octave-cli"), ("-qf",), "m"),
            ("node", "node", (), "mjs"),
        ):
            executable = shutil.which(exe)
            assert executable, exe
            subprocess.run(
                [executable, *flags, HERE / f"stacking.{suffix}"],
                cwd=root,
                env=visitor_env,
                check=True,
            )

        records = {}
        for host in ("cli", "sdk", "python", "node", "r", "octave"):
            record = json.loads((root / f"{host}-model.json").read_bytes())
            replay = json.loads((root / f"{host}-replay.json").read_bytes())
            verify_fit(record, case, expected_oof, expected_final)
            verify_cold(replay, query, expected_cold)
            records[host] = record["training_outcome"]
        return cli_record, records

    cli_record, baseline = exercise(root, data, "stacking")
    rows = [
        {"host": host, "operation": op, "case": CASE, "outcome": "passed"}
        for host in baseline
        for op in ("fit", "predict")
    ]

    label_only = deepcopy(data)
    ds = label_only["dataset"]
    test_rows = [
        i for i, role in enumerate(ds["partitions"]["values"]) if role == "test"
    ]
    assert test_rows
    for i in test_rows:
        target = ds["y"]["values"][i]
        ds["y"]["values"][i] = -50000 - i
        assert target != ds["y"]["values"][i]
    intervention = root / "retained-test-labels"
    intervention.mkdir()
    _, changed_outcomes = exercise(
        intervention, label_only, "stacking:retained-test-labels"
    )
    for host, outcome in changed_outcomes.items():
        normal = baseline[host]
        assert (
            outcome["effective_plan"]["fold_set"]["folds"]
            == normal["effective_plan"]["fold_set"]["folds"]
        ), host
        assert (
            outcome["training_influence"]["entries"]
            == normal["training_influence"]["entries"]
        ), host
        rows.append(
            {
                "host": host,
                "operation": "fit_scope",
                "case": "retained-test-labels",
                "outcome": "passed",
            }
        )

    altered = deepcopy(data)
    ds = altered["dataset"]
    for i, role in enumerate(ds["partitions"]["values"]):
        if role == "test":
            ds["sources"][0]["array"]["values"][i] = [1000 + i, -2000, 3000]
            ds["y"]["values"][i] = -50000 - i
    request = save(
        root, "test-intervention.json", {"model": cli_record, "dataset": altered}
    )
    changed = json.loads(
        execute(
            root,
            "pipeline-retrain",
            request,
            "test-intervention-result.json",
            *method_flags,
            "--run-id",
            "stacking:heldout",
        ).read_bytes()
    )
    for key in ("raw_artifact_payloads", "scores"):
        assert (
            cli_record["package"]["execution_bundle"][key]
            == changed["package"]["execution_bundle"][key]
        )
    assert (
        cli_record["training_outcome"]["oof_averages"]
        == changed["training_outcome"]["oof_averages"]
    )
    rows.append(
        {
            "host": "cli",
            "operation": "fit_scope",
            "case": "retained-test-intervention",
            "outcome": "passed",
        }
    )
    return rows
