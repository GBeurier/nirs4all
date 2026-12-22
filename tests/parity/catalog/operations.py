"""Public CLI checks for PLAN, training-only steps and terminal procedures."""

import json
import os
import random
import struct
import subprocess
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from fixtures import numerical
from run import dataset, materialize, stack_case


def execute(command, request, matrix=None, refuse=None):
    with TemporaryDirectory() as work:
        source = Path(work) / "input.json"
        dest = Path(work) / "result.json"
        source.write_text(json.dumps(request))
        args = [
            os.environ["NIRS4ALL_CORE_CLI"],
            command,
            "--methods-library",
            os.environ["NIRS4ALL_METHODS_LIB"],
            "--input",
            source,
            "--output",
            dest,
        ]
        if matrix is None and command.startswith("pipeline-"):
            args.extend(["--run-id", "operations", "--source-id", "spectra"])
        elif matrix is not None:
            binary = Path(work) / "matrix.bin"
            binary.write_bytes(
                b"".join(struct.pack("<d", cell) for row in matrix for cell in row)
            )
            args.extend(
                [
                    "--matrix",
                    binary,
                    "--methods-library-sha256",
                    os.environ["N4M_EXPECTED_LIBRARY_SHA256"],
                ]
            )
        result = subprocess.run(args, check=False, capture_output=True, text=True)
        if refuse:
            assert result.returncode and refuse in result.stderr, result.stderr
            return None
        assert result.returncode == 0, result.stderr
        return json.loads(dest.read_text())


def predictions(model):
    return model["training_outcome"]["outputs"][0]["predictions"][0]


def check_training_only():
    ridge = {"role": "regressor", "method_id": "models.regularized.ridge", "params": {}}
    split = {
        "role": "splitter",
        "method_id": "splitters.kennard_stone",
        "params": {"test_size": 0.25},
    }
    for step in (
        split,
        {"role": "sample_filter", "method_id": "filters.y_outlier", "params": {}},
        {
            "role": "augmenter",
            "method_id": "augmentation.noise.gaussian_noise",
            "params": {},
            "augmentation_policy": {
                "sample_scope": "train_only",
                "feature_scope": "none",
            },
        },
    ):
        request, fits = materialize([step, ridge])
        model = execute("pipeline-run", request)
        assert len(model["package"]["execution_bundle"]["refit_artifacts"]) == 1
        refit = predictions(model)
        if step == split:
            invocation = model["package"]["template"]["campaign"]["split_invocation"]
            assert len(invocation["fold_set"]["folds"]) == 1
            assert (
                refit["sample_ids"]
                == invocation["fold_set"]["folds"][0]["train_sample_ids"]
            )
        else:
            assert refit["sample_ids"] == fits[0]["sample_ids"]
        retrained = execute(
            "pipeline-retrain", {"model": model, "dataset": request["dataset"]}
        )
        assert predictions(retrained) == refit
        probe = dict(zip(fits[0]["sample_ids"], fits[0]["x"], strict=True))
        cold = execute(
            "pipeline-predict",
            {
                "model": model,
                "sample_ids": refit["sample_ids"],
                "x": [probe[i] for i in refit["sample_ids"]],
            },
        )
        block = cold["outputs"][0]["predictions"][0]
        for key in ("sample_ids", "values", "target_names"):
            assert block[key] == refit[key]
        print(step["role"], "refit, retraining and cold prediction passed")
    request, _ = materialize([split])
    request["dataset"]["dataset"]["groups"] = {
        "dtype": "<U3",
        "shape": [24],
        "values": [f"g{i // 2}" for i in range(24)],
    }
    execute("pipeline-run", request, refuse="group")


def check_procedures():
    transform = {
        "role": "transformer",
        "method_id": "preprocessing.scatter.snv",
        "params": {},
    }
    request, _ = materialize([transform])
    data = request["dataset"]["dataset"]
    data.update(y=None, target_names=[])
    data["partitions"]["values"][-2:] = ["test", "test"]
    standalone = execute("pipeline-run", request)
    assert standalone["split"] is None
    (block,) = standalone["blocks"]
    ids = block["sample_ids"]
    assert ids == data["sample_ids"][:-2]
    rng = random.Random(39)
    groups = [i % 2 for i in range(len(ids))]
    for method in ("diagnostics.permanova", "diagnostics.permdisp"):
        params = {"n_permutations": 5}
        draws = {
            "node_id": "chart:procedure",
            "phase": "REFIT",
            "sample_ids": ids,
            "candidate": params,
            "records": [rng.sample(range(len(ids)), len(ids)) for _ in range(5)],
        }
        step = {
            "role": "procedure",
            "method_id": method,
            "params": params,
            "fit_inputs": {
                "groups": {"values": dict(zip(ids, groups, strict=True))},
                "draws": [draws],
            },
        }
        role = "labels" if method == "diagnostics.permanova" else "groups"
        if role == "labels":
            data.update(
                y={"shape": [24], "values": groups + [0, 1], "dtype": "int64"},
                target_names=["class"],
                task_type="classification",
            )
            del step["fit_inputs"]["groups"]
            step["fit_inputs"]["labels"] = {"target": "class"}
        else:
            data.update(y=None, target_names=[], task_type="regression")
        request["pipeline"]["steps"] = [transform, step]
        operation = execute("pipeline-run", request)
        (result,) = operation["blocks"]
        assert result["sample_ids"] == ids
        chart = {
            "sample_ids": ids,
            "cols": 8,
            "package_id": "chart:check",
            "operation": {
                "method_id": method,
                "params": params,
                "draws": draws,
                role: {"sample_ids": ids[::-1], "values": groups[::-1]},
            },
        }
        run = execute("procedure-charts-run", chart, block["values"])
        (expected,) = json.loads(run["record_json"])["procedure_results"]
        assert (
            expected["sample_ids"] == ids and expected["outputs"] == result["outputs"]
        )
        changed = deepcopy(chart)
        changed["operation"]["draws"]["sample_ids"] = ids[::-1]
        execute("procedure-charts-run", changed, block["values"], "recorded draws")
        draws["sample_ids"] = ids[::-1]
        execute("pipeline-run", request, refuse="missing draws for ordered fit scope")
        print(method, "terminal and raw chart match, wrong draw scope refused")


def check_partial():
    step = {
        "role": "procedure",
        "method_id": "diagnostics.regression_metrics",
        "params": {},
        "fit_inputs": {"y": {"target": "measured"}},
    }
    request, _ = materialize([step])
    dataset = request["dataset"]
    dataset.update(schema="nirs4all.dataset.v2", schema_version=2)
    data = dataset["dataset"]
    ids = data["sample_ids"]
    data.update(
        target_names=["measured", "other"],
        y={
            "shape": [24, 2],
            "values": [[i if i != 7 else None, 1] for i in range(24)],
            "dtype": "float64",
        },
        target_mask={
            "dtype": "bool",
            "shape": [24, 2],
            "values": [[i != 7, True] for i in range(24)],
        },
    )
    source = data["sources"][0]
    x = [[i + 0.125] for i in range(24)]
    source["array"].update(shape=[24, 1], values=x)
    source.update(feature_names=["prediction"], axis_coordinates={"wavelength": [900]})
    (result,) = execute("pipeline-run", request)["blocks"]
    observed = [i for i in range(24) if i != 7]
    observed_ids = [ids[i] for i in observed]
    assert result["sample_ids"] == observed_ids
    chart = {
        "sample_ids": observed_ids,
        "cols": 1,
        "package_id": "chart:observed",
        "operation": {
            "method_id": step["method_id"],
            "y": {"sample_ids": observed_ids[::-1], "cols": 1, "y": observed[::-1]},
        },
    }
    run = execute("procedure-charts-run", chart, [x[i] for i in observed])
    (expected,) = json.loads(run["record_json"])["procedure_results"]
    assert expected["outputs"] == result["outputs"]
    print("Named partial target matches the chart on observed rows")


def check_perturbation():
    step = {
        "role": "augmenter",
        "method_id": "augmentation.noise.gaussian_noise",
        "params": {},
        "augmentation_policy": {"sample_scope": "none", "feature_scope": "train_only"},
    }
    request, fits = materialize([step])
    first, second, refit = execute("pipeline-run", request)["blocks"]
    for block, fit in zip([first, second, refit], fits[1:] + fits[:1], strict=True):
        assert block["sample_ids"] == fit["train_ids"]
        assert block["values"] != fit["x"]
        if block["fold_id"]:
            assert block["validation"] == {
                "sample_ids": fit["sample_ids"],
                "values": fit["probe"],
            }
    request["dataset"]["dataset"].update(y=None, target_names=[])
    (target_free,) = execute("pipeline-run", request)["blocks"]
    assert target_free["values"] == refit["values"]
    print("Training perturbation preserves validation and works without targets")


def check_numerical():
    command = "numerical-procedure-run"

    def prepare(name):
        request, _ = numerical({"method_id": name}, 1)
        request["operation"] = request.pop("numerical")
        return request

    request = prepare("model_selection.fanova")
    evaluation = request["operation"]["evaluation"]
    original = execute(command, request)["outputs"]
    evaluation["response"]["y"][0] += 10.0
    changed = execute(command, request)["outputs"]
    assert original["main_effects"] == changed["main_effects"]
    assert original["pair_effects"] == changed["pair_effects"]
    assert (
        original["diagnostics"]["validation_rmse"]
        != changed["diagnostics"]["validation_rmse"]
    )
    evaluation["source"]["sample_ids"][0] = request["sample_ids"][0]
    execute(command, request, refuse="overlaps fit")
    request = prepare("model_selection.mixed_effects")
    ids = request["operation"]["group_columns"][1]["sample_ids"]
    ids[0] = ids[1]
    execute(command, request, refuse="unique")
    request = prepare("diagnostics.preflight_qualification")
    operation = request["operation"]
    reference = operation["kernel"]["reference"]
    for kernel, key in [
        ({"kind": "summary"}, "summary"),
        ({"kind": "pca", "components": 2}, "loadings"),
        ({"kind": "within_tolerance", "tolerance": 0.1, "max_pairs": 5}, "pairs"),
        (
            {
                "kind": "across_tolerance",
                "tolerance": 0.1,
                "max_pairs": 5,
                "reference": reference,
            },
            "pairs",
        ),
    ]:
        operation["kernel"] = kernel
        assert execute(command, request)["outputs"][key]
    keys = request["sample_ids"]
    request["source"] = {"sample_ids": keys, "cols": 1, "x": list(range(len(keys)))}
    operation["kernel"] = {
        "kind": "local_contrast",
        "neighbors": [[keys[i - 1]] for i in range(len(keys))],
        "categorical": False,
    }
    assert "contrast" in execute(command, request)["outputs"]
    print(
        "Structured procedures preserve validation separation and reject malformed identities"
    )


def check_stack():
    request, _ = stack_case({"method_id": "aom_pop.linear_ridge_stack"})
    data = request["dataset"]["dataset"]
    data["partitions"]["values"][-2:] = ["test", "test"]
    before = execute("pipeline-run", request)
    assert execute("stack-export-affine", before)["n4mm"]
    data["sources"][0]["array"]["values"][-1][1] += 2048
    data["y"]["values"][-1] += 2048
    after = execute(
        "pipeline-retrain",
        {
            "model": before,
            "dataset": request["dataset"],
            "operands": request["operands"],
        },
    )
    first, second = (run["package"]["execution_bundle"] for run in (before, after))
    assert first["raw_artifact_payloads"] == second["raw_artifact_payloads"]
    # The test rows are scored, and only their own scores may change.
    fitted, tested = (
        [
            [
                report
                for report in bundle["scores"]["reports"]
                if (report["partition"] == "test") is test
            ]
            for bundle in (first, second)
        ]
        for test in (False, True)
    )
    assert fitted[0] and fitted[0] == fitted[1]
    assert tested[0] and tested[0] != tested[1]
    assert (
        before["training_outcome"]["oof_averages"]
        == after["training_outcome"]["oof_averages"]
    )
    request["stack"]["bases"][0]["params"]["heads"] = "pls"
    execute("pipeline-run", request, refuse="incompatible stack base")
    print(
        "Nested stack retraining preserves all fitted states and OOF evidence under retained-test perturbation"
    )


def check_group_stack():
    request, _ = stack_case({"method_id": "models.ensembles.moment_stack"})
    request["dataset"] = dataset(False, 48, 8)
    del request["operands"]
    data = request["dataset"]["dataset"]
    data["groups"] = {
        "dtype": "<U4",
        "shape": [48],
        "values": [f"g{i // 2}" for i in range(48)],
    }
    request["dataset"]["fold_ids"] = [f"fold{i // 2 % 2}" for i in range(48)]
    for base in request["stack"]["bases"]:
        base["fit_inputs"]["fold_ids"] = {
            "inner_cv": {"kind": "group_kfold", "n_splits": 3}
        }
    package = execute("pipeline-run", request)["package"]
    assert package["effective_plan"]["node_plans"]["model:ridge"]["inner_cv"] == {
        "kind": "group_kfold",
        "n_splits": 2,
    }
    assert len(package["execution_bundle"]["refit_artifacts"]) == 3
    print("Physical groups retained for outer, stacking and base selection folds")


if __name__ == "__main__":
    check_training_only()
    check_procedures()
    check_partial()
    check_perturbation()
    check_numerical()
    check_stack()
    check_group_stack()
