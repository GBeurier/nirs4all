"""Qualify identity-keyed sample weights through the portable PLS workflow."""

import json
import os
import shutil
import subprocess
from copy import deepcopy
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures/weighted_pls.json"
CASE = "identity-weighted-pls"
MISSING = "missing requested operand for sample q6"
NEGATIVE = "sample weights must be nonnegative and finite"


def oracle(case, effective_weights=None):
    import numpy as np

    record = case["dataset"]
    data = record["dataset"]
    ids = data["sample_ids"]
    x = np.asarray(data["sources"][0]["array"]["values"], dtype=float)
    y = np.asarray(data["y"]["values"], dtype=float)
    lookup = case["operands"]["metadata"]["reliability"]
    if effective_weights is not None:
        lookup = {**lookup, **effective_weights}
    weights = np.array([lookup[sample] for sample in ids], dtype=float)
    folds = np.array(record["fold_ids"], dtype=object)
    train = np.array(data["partitions"]["values"]) == "train"

    def predict(fit, query, row_weights):
        x_fit, y_fit, w = x[fit], y[fit], row_weights[fit]
        x_center = np.average(x_fit, axis=0, weights=w)
        y_center = np.average(y_fit, weights=w)
        z, t = x_fit - x_center, y_fit - y_center
        # A single centered unscaled PLS component lies along the weighted cross moment.
        direction = z.T @ (w * t)
        scores = z @ direction
        response = np.dot(w * scores, t) / np.dot(w * scores, scores)
        return y_center + ((query - x_center) @ direction) * response

    oof = {}
    for fold in sorted(set(folds[train])):
        valid = train & (folds == fold)
        fit = train & ~valid
        oof.update(
            zip(np.asarray(ids)[valid], predict(fit, x[valid], weights), strict=True)
        )
    final = dict(
        zip(np.asarray(ids)[train], predict(train, x[train], weights), strict=True)
    )
    query = np.asarray(case["query"]["x"], dtype=float)
    cold = predict(train, query, weights)
    assert np.max(np.abs(cold - predict(train, query, np.ones_like(weights)))) > 2
    return oof, final, cold


def verify_fit(model, oof, final):
    import numpy as np

    outcome = model["training_outcome"]
    assert outcome["refit"]["status"] == "completed"
    assert len(outcome["execution_bundle"]["refit_artifacts"]) == 1
    assert outcome["oof_averages"]
    for entry in outcome["oof_averages"]:
        block = entry["predictions"]
        ids = [unit["id"] for unit in block["unit_ids"]]
        assert block["partition"] == "validation"
        assert len(ids) == len(oof) and set(ids) == set(oof)
        np.testing.assert_allclose(
            np.ravel(block["values"]),
            [oof[sample] for sample in ids],
            atol=1e-10,
            rtol=0,
        )
    (block,) = outcome["outputs"][0]["predictions"]
    ids = block["sample_ids"]
    assert block["partition"] == "final"
    assert len(ids) == len(final) and set(ids) == set(final)
    np.testing.assert_allclose(
        np.ravel(block["values"]), [final[sample] for sample in ids], atol=1e-10, rtol=0
    )


def verify_influence(model, data, train_ids):
    declarations = dict(
        zip(data["dataset"]["sample_ids"], data["fold_ids"], strict=True)
    )
    expected_scopes = {
        f"fit_cv:native.fold.{index}": (
            "model_fit",
            {sample for sample in train_ids if declarations[sample] != fold},
        )
        for index, fold in enumerate(
            sorted({declarations[sample] for sample in train_ids})
        )
    }
    expected_scopes["refit:full"] = ("model_fit", set(train_ids))
    expected_scopes["select:selection:rmse"] = ("hpo_selection", set(train_ids))
    origins = dict(zip(data["dataset"]["sample_ids"], data["origin_ids"], strict=True))
    entries = model["training_outcome"]["training_influence"]["entries"]
    assert len(entries) == len(expected_scopes)
    for entry in entries:
        kind, sample_ids = expected_scopes.pop(entry["scope_id"])
        assert entry["kind"] == kind
        assert entry["physical_sample_ids"] == sorted(sample_ids)
        assert entry["group_ids"] == sorted({origins[sample] for sample in sample_ids})
    assert not expected_scopes


def run(root, env):
    import nirs4all
    import numpy as np
    from nirs4all_core import NativePipeline, run_pipeline

    case = json.loads(FIXTURE.read_bytes())
    data, recipe, operands, query = (
        case[key] for key in ("dataset", "pipeline", "operands", "query")
    )
    oof, final, cold = oracle(case)
    weights = operands["metadata"]["reliability"]
    active = {weights[sample] for sample in final}
    assert len(active) == len(final) and min(active) > 0
    missing = deepcopy(operands)
    del missing["metadata"]["reliability"]["q6"]
    negative = deepcopy(operands)
    negative["metadata"]["reliability"]["q6"] = -1
    refusals = {"missing": (missing, MISSING), "negative": (negative, NEGATIVE)}
    cli, library = os.environ["NIRS4ALL_CORE_CLI"], os.environ["N4M_LIBRARY_PATH"]

    def save(name, value):
        path = root / f"{name}.json"
        path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")
        return path

    def execute(operation, request, name, *flags, refuses=False):
        output = root / f"{name}.json"
        process = subprocess.run(
            [cli, operation, "--input", request, "--output", output, *flags],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            check=not refuses,
        )
        if refuses:
            assert process.returncode and not output.exists()
            (root / f"{name}.txt").write_text(process.stderr, encoding="utf-8")
        return output

    def fit_python(host, fitter):
        model = fitter(operands)
        path = (
            save("sdk-model", model.record)
            if host == "sdk"
            else model.export(root / "python-model.json")
        )
        if host == "sdk":
            sdk_replay = model.predict(query["x"], sample_ids=query["sample_ids"])
            verify_cold(sdk_replay, query, cold)
        loaded = NativePipeline.load(path)
        save(
            f"{host}-replay", loaded.predict(query["x"], sample_ids=query["sample_ids"])
        )
        for name, (invalid, reason) in refusals.items():
            try:
                fitter(invalid)
            except (ValueError, RuntimeError) as error:
                assert reason in str(error), (host, name, error)
                (root / f"{host}-{name}-refusal.txt").write_text(
                    str(error), encoding="utf-8"
                )
            else:
                raise AssertionError(f"{host} accepted the {name} weight case")

    def verify_cold(replay, query, expected):
        (block,) = replay["outputs"][0]["predictions"]
        assert block["sample_ids"] == query["sample_ids"]
        assert {node["phase"] for node in replay["lineage"]} == {"PREDICT"}
        np.testing.assert_allclose(
            np.ravel(block["values"]), expected, atol=1e-10, rtol=0
        )

    for name, value in (
        ("data", data),
        ("recipe", recipe),
        ("operands", operands),
        ("query", query),
        ("missing", missing),
        ("negative", negative),
    ):
        save(name, value)
    flags = ("--methods-library", library, "--source-id", "spectra")
    create = {"dataset": data, "pipeline": recipe, "operands": operands}
    model = execute(
        "pipeline-run",
        save("cli-fit", create),
        "cli-model",
        *flags,
        "--run-id",
        "weighted-pls:fit",
    )
    loaded = execute("pipeline-load", model, "cli-loaded")
    predict = {"model": json.loads(loaded.read_bytes()), **query}
    execute(
        "pipeline-predict",
        save("cli-predict", predict),
        "cli-replay",
        "--methods-library",
        library,
        "--run-id",
        "weighted-pls:cold",
    )
    for name, (invalid, _) in refusals.items():
        execute(
            "pipeline-run",
            save(f"cli-{name}", {**create, "operands": invalid}),
            f"cli-{name}-refusal",
            *flags,
            "--run-id",
            f"weighted-pls:{name}",
            refuses=True,
        )

    # The generic Methods role admits zero weights. Check it independently
    # from the cross-wrapper profile and from the repeated-origin lookup.
    for name, overrides, removed in (
        ("zero-role", {"q7": 0}, ()),
        (
            "origin-fallback",
            {"q1": weights["origin_pair"], "q3": weights["origin_pair"]},
            ("q1", "q3"),
        ),
    ):
        modified = deepcopy(operands)
        current = modified["metadata"]["reliability"]
        current.update(overrides)
        for sample in removed:
            del current[sample]
        role_oof, role_final, role_cold = oracle(case, overrides)
        assert np.max(np.abs(role_cold - cold)) > 1e-3, name
        role_record = json.loads(
            execute(
                "pipeline-run",
                save(name, {**create, "operands": modified}),
                f"{name}-outcome",
                *flags,
                "--run-id",
                f"weighted-pls:{name}",
            ).read_bytes()
        )
        verify_fit(role_record, role_oof, role_final)
        replay = execute(
            "pipeline-predict",
            save(f"{name}-query", {"model": role_record, **query}),
            f"{name}-replay",
            "--methods-library",
            library,
            "--run-id",
            f"weighted-pls:{name}:predict",
        )
        verify_cold(json.loads(replay.read_bytes()), query, role_cold)

    fit_python("python", lambda weights: run_pipeline(data, recipe, operands=weights))
    fit_python(
        "sdk",
        lambda weights: nirs4all.run(
            recipe,
            data,
            engine="native",
            methods_library_path=library,
            operands=weights,
            verbose=0,
        ),
    )

    visitor = dict(
        env,
        N4M_LIBRARY_PATH=library,
        NIRS4ALL_RAGGED_NODE=os.environ["NIRS4ALL_RAGGED_NODE"],
    )
    for exe, flags, suffix in (
        (os.environ.get("RSCRIPT", "Rscript"), ("--vanilla",), "R"),
        (os.environ.get("OCTAVE", "octave-cli"), ("-qf",), "m"),
        ("node", (), "mjs"),
    ):
        executable = shutil.which(exe)
        assert executable, exe
        subprocess.run(
            [executable, *flags, HERE / f"weighted_pls.{suffix}"],
            cwd=root,
            env=visitor,
            check=True,
        )

    rows = []
    for host in ("cli", "sdk", "python", "node", "r", "octave"):
        model = json.loads((root / f"{host}-model.json").read_bytes())
        verify_fit(model, oof, final)
        verify_influence(model, data, final.keys())
        verify_cold(
            json.loads((root / f"{host}-replay.json").read_bytes()), query, cold
        )
        for name, (_, reason) in refusals.items():
            assert reason in (root / f"{host}-{name}-refusal.txt").read_text(), (
                host,
                name,
            )
        rows.extend(
            {"host": host, "operation": op, "case": CASE, "outcome": outcome}
            for op, outcome in (
                ("fit", "passed"),
                ("predict", "passed"),
                ("fit", "missing_weight"),
            )
        )
    return rows
