"""Verify pooled OOF R² maximization and cold refit on the bounded PLS study."""

import json
import os
import subprocess
import tempfile
from copy import deepcopy
from pathlib import Path
from unittest import TestCase

import nirs4all
import nirs4all_core as core
import numpy as np
import workspace
from conformal import FIXTURE
from scipy.signal import savgol_filter
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import r2_score

PROPOSALS = ((3, False), (3, False), (3, True), (2, True))
SCORES = (
    0.9486783985607619,
    0.9486783985607619,
    0.9494844150840375,
    0.9198371463771471,
)
REFUSAL = "only train partition"
TOLERANCE = 2e-10
PROBE_IDS = ["new-z", "new-a"]


def features(x):
    snv = (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)
    return savgol_filter(snv, 5, 2, axis=1, mode="interp")


def oracle(data, probe):
    ids = data["sample_ids"]
    x = features(np.asarray(data["sources"][0]["array"]["values"]))
    y = np.asarray(data["y"]["values"])
    assert ids != sorted(ids), "the case must distinguish the order of the table and the order of the names"
    order = np.arange(len(ids))  # The folds follow the table, not the names.
    predictions = []
    scores = []
    for components, scale in PROPOSALS:
        pooled = np.empty(len(y))
        for fold in (0, 1):
            fit, valid = order[1 - fold :: 2], order[fold::2]
            model = PLSRegression(n_components=components, scale=scale).fit(
                x[fit], y[fit]
            )
            pooled[valid] = model.predict(x[valid]).reshape(-1)
        predictions.append(dict(zip(ids, pooled, strict=True)))
        scores.append(r2_score(y, pooled))
    np.testing.assert_allclose(scores, SCORES, rtol=0, atol=TOLERANCE)
    winner = int(np.argmax(scores))
    assert winner == 2 and winner != np.argmin(scores)
    components, scale = PROPOSALS[winner]
    model = PLSRegression(n_components=components, scale=scale).fit(x, y)
    return ids, predictions, scores, model.predict(features(probe)).reshape(-1)


def verify(result, expected):
    ids, predictions, scores, cold = expected
    assert result["refused"] == REFUSAL
    outcome = result["outcome"]["training_outcome"]
    state = outcome["native_hpo_resume_state"]
    assert state["incumbent"]["metric"] == "r2"
    assert state["incumbent"]["direction"] == "maximize"
    assert state["incumbent"]["trial_id"] == 2
    assert (
        outcome["selected_variant_id"]
        == state["incumbent"]["variant_id"]
        == "hpo:trial:2"
    )
    assert outcome["refit"]["status"] == "completed"
    trials = state["terminal_trials"]
    candidates = state["candidates"]
    assert len(trials) == len(candidates) == 4
    for i, (trial, candidate, params, predicted, score) in enumerate(
        zip(trials, candidates, PROPOSALS, predictions, scores, strict=True)
    ):
        detail = trial["trial"]
        actual = detail["parameters"]
        assert detail["id"] == candidate["trial_id"] == i
        assert trial["variant_id"] == candidate["variant_id"] == f"hpo:trial:{i}"
        assert actual["n_components"]["value"] == params[0]
        assert actual["scale"]["category_label"] == str(params[1]).lower()
        np.testing.assert_allclose(detail["score"], score, rtol=0, atol=TOLERANCE)
        blocks = sorted(candidate["predictions"], key=lambda block: block["fold_id"])
        assert len(blocks) == 2
        for fold, block in enumerate(blocks):
            valid_ids = ids[fold::2]
            assert block["partition"] == "validation"
            assert block["sample_ids"] == valid_ids
            np.testing.assert_allclose(
                np.asarray(block["values"]).reshape(-1),
                [predicted[sample] for sample in valid_ids],
                rtol=0,
                atol=TOLERANCE,
            )
    influence = {
        row["scope_id"]: row["physical_sample_ids"]
        for row in outcome["training_influence"]["entries"]
    }
    assert influence["fit_cv:core.fold.0"] == sorted(ids[1::2])
    assert influence["fit_cv:core.fold.1"] == sorted(ids[::2])
    assert influence["refit:full"] == sorted(ids)
    (selection,) = outcome["execution_bundle"]["selections"].values()
    assert (
        selection["objective"] == "maximize" and selection["evaluation_scope"] == "oof"
    )
    assert [row["candidate_id"] for row in selection["ranked_candidates"]] == [
        "hpo:trial:2",
        "hpo:trial:0",
        "hpo:trial:1",
        "hpo:trial:3",
    ]
    np.testing.assert_allclose(
        selection["selected_score"], scores[2], rtol=0, atol=TOLERANCE
    )
    replay = result["replay"]
    (block,) = replay["outputs"][0]["predictions"]
    assert block["sample_ids"] == PROBE_IDS
    assert replay["lineage"] and {row["phase"] for row in replay["lineage"]} == {
        "PREDICT"
    }
    values = np.asarray(block["values"]).reshape(-1)
    np.testing.assert_allclose(values, cold, rtol=0, atol=TOLERANCE)
    return {
        "selected_trial": 2,
        "oof_r2": [row["trial"]["score"] for row in trials],
        "replay_ids": PROBE_IDS,
        "replay_predictions": values.tolist(),
    }


def python_client(tune, data, heldout, request, root, host):
    options = {"trials": 4, "seed": 91, "metric": "r2"}
    result = tune(data, **options, archive=root / f"{host}.n4a")
    replay = result.predict(request["x"], sample_ids=request["sample_ids"])
    bad = root / f"{host}-refused.n4a"
    with TestCase().assertRaisesRegex(RuntimeError, REFUSAL):
        tune(heldout, **options, archive=bad)
    assert not bad.exists()
    return {"outcome": result.outcome, "replay": replay, "refused": REFUSAL}


def cli_client(root):
    cli = os.environ["NIRS4ALL_CORE_CLI"]
    library = os.environ["N4M_LIBRARY_PATH"]

    def invoke(operation, source, output, archive, run):
        return subprocess.run(
            [
                cli,
                operation,
                "--input",
                root / source,
                "--output",
                root / output,
                "--archive",
                root / archive,
                "--methods-library",
                library,
                "--run-id",
                run,
                *(
                    [
                        "--trials",
                        "4",
                        "--seed",
                        "91",
                        "--metric",
                        "r2",
                        "--source-id",
                        "spectra",
                        "--sampler",
                        "random",
                    ]
                    if operation == "tuning-run"
                    else []
                ),
            ],
            text=True,
            capture_output=True,
            check=False,
        )

    train = invoke(
        "tuning-run", "dataset.json", "cli-outcome.json", "cli.n4a", "run:cli:tune"
    )
    train.check_returncode()
    cold = invoke(
        "workflow-predict",
        "predict.json",
        "cli-replay.json",
        "cli.n4a",
        "run:cli:tune:predict",
    )
    cold.check_returncode()
    bad = invoke(
        "tuning-run",
        "heldout.json",
        "cli-bad.json",
        "cli-refused.n4a",
        "run:cli:tune:refusal",
    )
    assert bad.returncode != 0 and REFUSAL in bad.stderr, bad.stderr
    assert not (root / "cli-refused.n4a").exists()
    return {
        "outcome": json.loads((root / "cli-outcome.json").read_bytes()),
        "replay": json.loads((root / "cli-replay.json").read_bytes()),
        "refused": REFUSAL,
    }


def run():
    data = json.loads(FIXTURE.read_bytes())
    probe = np.asarray(data["dataset"]["sources"][0]["array"]["values"])[[7, 2]].copy()
    probe[:, 2] += [0.23, -0.41]
    request = {"x": probe.tolist(), "sample_ids": PROBE_IDS}
    expected = oracle(data["dataset"], probe)
    heldout = deepcopy(data)
    heldout["dataset"]["partitions"]["values"][-1] = "test"
    observations = []
    with tempfile.TemporaryDirectory(prefix="tuning-r2-") as directory:
        root = Path(directory)
        for name, value in (
            ("dataset", data),
            ("heldout", heldout),
            ("predict", request),
        ):
            (root / f"{name}.json").write_text(json.dumps(value, allow_nan=False))
        results = (
            ("cli", cli_client(root)),
            (
                "sdk",
                python_client(
                    nirs4all.tune_native, data, heldout, request, root, "sdk"
                ),
            ),
            (
                "python",
                python_client(core.tune, data, heldout, request, root, "core-python"),
            ),
            *workspace.portable_clients(root, "tuning_r2"),
        )
        for host, result in results:
            details = verify(result, expected)
            observations.append(
                {
                    "host": host,
                    "operation": "tune",
                    "case": "pooled_r2_refit",
                    "outcome": "passed",
                    **details,
                }
            )
            observations.append(
                {
                    "host": host,
                    "operation": "tune",
                    "case": "heldout",
                    "outcome": "invalid_partition",
                }
            )
    return observations
