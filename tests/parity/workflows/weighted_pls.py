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
    fits = {"operands": (operands, (oof, final, cold))}
    for name, updates, omitted in (
        ("zero-role", {"q7": 0}, ()),
        ("origin-fallback", {}, ("q1", "q3")),
    ):
        modified = deepcopy(operands)
        reliability = modified["metadata"]["reliability"]
        reliability.update(updates)
        for sample in omitted:
            del reliability[sample]
        expected = oracle(
            case, {**updates, **dict.fromkeys(omitted, weights["origin_pair"])}
        )
        assert np.max(np.abs(expected[2] - cold)) > 1e-3, name
        fits[name] = (modified, expected)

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
        for name, (operands, (_, _, expected)) in fits.items():
            stem = host if name == "operands" else f"{host}-{name}"
            model = fitter(operands)
            path = (
                save(f"{stem}-model", model.record)
                if host == "sdk"
                else model.export(root / f"{stem}-model.json")
            )
            if host == "sdk":
                sdk_replay = model.predict(query["x"], sample_ids=query["sample_ids"])
                verify_cold(sdk_replay, query, expected)
            loaded = NativePipeline.load(path)
            save(
                f"{stem}-replay",
                loaded.predict(query["x"], sample_ids=query["sample_ids"]),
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
        ("query", query),
        *((name, value) for name, (value, _) in fits.items()),
        ("missing", missing),
        ("negative", negative),
    ):
        save(name, value)
    flags = ("--methods-library", library, "--source-id", "spectra")
    create = {"dataset": data, "pipeline": recipe, "operands": operands}
    for name, (fit_operands, _) in fits.items():
        stem = "cli" if name == "operands" else f"cli-{name}"
        model = execute(
            "pipeline-run",
            save(f"{stem}-fit", {**create, "operands": fit_operands}),
            f"{stem}-model",
            *flags,
            "--run-id",
            f"weighted-pls:{name}:fit",
        )
        loaded = execute("pipeline-load", model, f"{stem}-loaded")
        predict = {"model": json.loads(loaded.read_bytes()), **query}
        execute(
            "pipeline-predict",
            save(f"{stem}-predict", predict),
            f"{stem}-replay",
            "--methods-library",
            library,
            "--run-id",
            f"weighted-pls:{name}:cold",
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
        for name, (_, (expected_oof, expected_final, expected_cold)) in fits.items():
            stem = host if name == "operands" else f"{host}-{name}"
            case_id = CASE if name == "operands" else f"{CASE}-{name}"
            model = json.loads((root / f"{stem}-model.json").read_bytes())
            verify_fit(model, expected_oof, expected_final)
            verify_influence(model, data, expected_final.keys())
            verify_cold(
                json.loads((root / f"{stem}-replay.json").read_bytes()),
                query,
                expected_cold,
            )
            rows.extend(
                {"host": host, "operation": op, "case": case_id, "outcome": "passed"}
                for op in ("fit", "predict")
            )
        for name, (_, reason) in refusals.items():
            assert reason in (root / f"{host}-{name}-refusal.txt").read_text(), (
                host,
                name,
            )
            rows.append(
                {
                    "host": host,
                    "operation": "fit",
                    "case": CASE,
                    "outcome": f"{name}_weight",
                }
            )
    return rows
