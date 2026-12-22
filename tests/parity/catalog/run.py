"""Generate the catalog denominator from the owner crosswalk and the loaded ABI."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

from fixtures import OPTIONS, PRESETS, SHAPES, fixture, numerical, procedure

HERE = Path(__file__).resolve().parent
COMPOSED = {
    "aom_pop.linear_ridge_stack",
    "models.ensembles.moment_stack",
}


def dataset(classification, n=24, width=8):
    ids = [f"s{7 * i + 3:04}" for i in range(n)]
    x = [
        [((i + 1) * (j + 3) ** 2 + i * i + 3 * j) % 37 + i / 8 for j in range(width)]
        for i in range(n)
    ]
    if width > 8:
        import random

        rng = random.Random(741)
        x = [
            [rng.random() + 0.5 + (j % 7) * 0.1 for j in range(width)] for _ in range(n)
        ]
    y = [
        i // 2 % 2 if classification else row[0] * 2 - row[2] + i / 4
        for i, row in enumerate(x)
    ]
    return {
        "schema": "nirs4all.dataset.v1",
        "schema_version": 1,
        "origin_ids": ids,
        "fold_ids": [None] * n,
        "dataset": {
            "schema": "nirs4all.multimodal-dataset",
            "schema_version": 1,
            "name": "catalog",
            "task_type": "classification" if classification else "regression",
            "sample_ids": ids,
            "sources": [
                {
                    "name": "spectra",
                    "sample_ids": ids,
                    "representation_id": "signal_1d",
                    "axes": ["sample", "wavelength"],
                    "feature_names": None,
                    "axis_units": {},
                    "axis_coordinates": {},
                    "array": {"dtype": "float64", "shape": [n, width], "values": x},
                }
            ],
            "target_names": ["response"],
            "y": {
                "dtype": "int64" if classification else "float64",
                "shape": [n],
                "values": y,
            },
            "groups": None,
            "partitions": {"dtype": "<U5", "shape": [n], "values": ["train"] * n},
        },
    }


def inventory(crosswalk, manifest):
    live = {m["method_id"]: m for m in manifest["methods"]}
    owners = crosswalk["methods"]
    if (
        crosswalk["abi"] != manifest["abi"]
        or len(live) != len(manifest["methods"])
        or set(live) != {k for k, v in owners.items() if v["generic_role"]}
    ):
        raise ValueError("loaded ABI and catalog generic IDs disagree")
    for key, owner in sorted(owners.items()):
        m = live.get(key, {})
        if m and set(m["roles"]) != set(owner["generic_role"]["roles"]):
            raise ValueError(f"{key} role drift")
        route = m.get("kind", "composition" if key in COMPOSED else "dedicated")
        for role in m.get("roles", [route]):
            yield {
                "method_id": key,
                "role": role,
                "route": route,
                "fixture": f"catalog.{key}.{role}.v1",
                "defaults": {
                    p["name"]: p["default"]
                    for p in m.get("params", [])
                    if p["default"] is not None
                },
                "required_params": [
                    p["name"] for p in m.get("params", []) if p["required"]
                ],
                "inputs": {k: v for k, v in m.get("inputs", {}).items() if v != "none"},
                "required_when": m.get("required_when", []),
                "profile": owner["evidence"]["kind"],
                "probabilities": "predict_proba" in m.get("capabilities", []),
                "retention": "retains_training_rows" in m.get("capabilities", []),
                "features": owner["feature_flags"],
            }


def materialize(steps):
    steps = deepcopy(steps)
    first = steps[0]
    name = first["method_id"]
    n, width = SHAPES.get(name, (24, 8))
    record = dataset(first["role"] == "classifier", n, width)
    data = record["dataset"]
    source = data["sources"][0]
    ids = data["sample_ids"]
    x = source["array"]["values"]
    if name in SHAPES:
        y = [sum((j % 3 + 1) * v for j, v in enumerate(row[:8])) for row in x]
        data["y"]["values"] = y
    if name == "models.heads.pls_cox":
        data["target_names"] = ["time", "event"]
        data["y"].update(
            shape=[n, 2], values=[[i + 1, int(i % 3 != 0)] for i in range(n)]
        )
    if name == "models.multiblock.o2pls":
        data["target_names"] = ["y0", "y1", "y2", "y3"]
        data["y"].update(
            shape=[n, 4],
            values=[
                [row[0] + row[4], row[1] - row[5], row[2] + row[7], row[3] - row[8]]
                for row in x
            ],
        )
    if name == "selection.randomization":
        data["y"]["values"] = [row[0] * 2 + row[1] * 0.1 for row in x]
    if first["role"] == "splitter":
        data["y"]["values"] = [i % 5 for i in range(n)]
        if "groups" in first.get("fit_inputs", {}):
            data["groups"] = {
                "dtype": "<U2",
                "shape": [24],
                "values": [f"g{i // 4}" for i in range(n)],
            }
    keys = [f"f{j}" for j in range(width)]
    source["feature_names"] = keys
    axis = [900 + 5 * j for j in range(width)]
    source["axis_coordinates"] = {"wavelength": axis}
    source["axis_units"] = {"wavelength": "nm"}
    numbers = {
        "weight": [1 + i % 5 for i in range(n)],
        "temperature": [i * i % 17 for i in range(n)],
        "inner": [i % 3 for i in range(n)],
        "group": [i // 4 for i in range(n)],
    }
    assignments = [0, 0, 1, 1, 2, 2, 3, 3]
    # Core refuses an operand that no step reads, so supply only the named ones.
    references = [
        value
        for step in steps
        for value in step.get("fit_inputs", {}).items()
        if isinstance(value[1], dict)
    ]
    aux = {
        "metadata": {
            name: {ids[i]: numbers[name][i] for i in reversed(range(n))}
            for name in sorted(
                {ref["metadata"] for _, ref in references if "metadata" in ref}
            )
        }
    }
    if ("feature_groups", {"source": True}) in references:
        aux["feature_groups"] = dict(zip(keys, assignments))
    mapping = first.get("fit_inputs", {})
    domain = mapping.get("target_domain", mapping.get("X_target"))
    paired = [
        [u * (1 + j / 16) + i % 3 for j, u in enumerate(row)] for i, row in enumerate(x)
    ]
    if domain:
        independent = domain == "reference"
        aux["domains"] = {
            domain: {
                "mode": "independent" if independent else "paired",
                "feature_ids": keys,
                "rows": {
                    (f"ref{i:02}" if independent else ids[i]): paired[i]
                    for i in reversed(range(n))
                },
            }
        }
    request = {"dataset": record, "pipeline": {"steps": steps, "candidates": [{}]}}
    if name == "models.heads.pls_cox":
        request["prediction_names"] = ["risk"]
    if mapping:
        request["operands"] = aux
    fits = []
    all_rows = list(range(n))
    for k, (fit, probe) in enumerate(
        [
            (all_rows, all_rows),
            (all_rows[1::2], all_rows[::2]),
            (all_rows[::2], all_rows[1::2]),
        ]
    ):
        direct = {
            "train_ids": [ids[i] for i in fit],
            "x": [x[i] for i in fit],
            "y": [data["y"]["values"][i] for i in fit],
            "probe": [x[i] for i in probe],
            "sample_ids": [ids[i] for i in probe],
        }
        if isinstance(direct["y"][0], list):
            direct["y"] = [cell for row in direct["y"] for cell in row]
        for key in ["sample_weight", "external_parameter", "groups", "fold_ids"]:
            if key in mapping:
                direct[key] = [
                    numbers[mapping[key].get("metadata", "group")][i] for i in fit
                ]
        if "blocks" in mapping:
            direct["blocks"] = [3, 5]
        if "feature_groups" in mapping:
            direct["feature_groups"] = assignments
        if "axis" in mapping:
            direct["axis"] = axis
        if domain:
            direct["target_domain"] = (
                paired if independent else [paired[i] for i in fit]
            )
        if "draws" in mapping:
            n = len(fit)
            direct["draws"] = [
                [(i * i + 3 * i + j) % n for i in range(n)] for j in [1, 2]
            ]
            mapping["draws"].append(
                {
                    "node_id": "model:pls",
                    "candidate": first["params"],
                    "phase": "FIT_CV" if k else "REFIT",
                    "fold_id": f"core.fold.{k - 1}" if k else None,
                    "sample_ids": [ids[i] for i in fit],
                    "records": direct["draws"],
                }
            )
        fits.append(direct)
    return request, fits[:1] if first["role"] == "splitter" else fits


def stack_case(row):
    """Tune two explicit AOM banks inside each nested DAG training population."""
    linear = row["method_id"] == "aom_pop.linear_ridge_stack"
    steps = []
    for i in range(2):
        difference = linear and i
        params = {
            "chain_offsets": [0, 1],
            "op_kinds": [15 if difference else 0],
            "param_offsets": [0, 1 if difference else 0],
            "chain_params": [1.0] if difference else [],
            "cv": 3,
            "scale_x": False,
            "heads": "ridge" if linear or not i else "pls",
            "ridge_lambdas": [0.1, 10.0],
            "pls_components": [1, 2],
        }
        steps.append(
            {
                "method_id": "aom_pop.aom_chain_sweep",
                "role": "regressor",
                "params": params,
                "fit_inputs": {"fold_ids": {"metadata": "inner"}},
            }
        )
    request, fits = materialize(steps)
    del request["pipeline"]
    request["stack"] = {
        "method_id": row["method_id"],
        "bases": steps,
        "inner_folds": 2,
        "ridge_lambda": 0.25,
    }
    return request, fits


def compare_stack(reply, fits):
    if any(reply[k]["status"] != "pass" for k in ("cli", "n4a")):
        return False
    expected, actual = (reply[k]["output"] for k in ("cli", "n4a"))
    if len(expected) != 3 or len(actual) != 3:
        return False
    for target, got, fit in zip(expected, actual, fits, strict=True):
        if got != {
            k: v
            for k, v in target.items()
            if k != "base_oof"
            and (k != "base_predictions" or "meta_training_predictions" not in target)
        }:
            return False
        held = []
        for split in got["inner"]:
            if set(split["train"]) & set(split["validation"]) or set(
                split["train"] + split["validation"]
            ) != set(fit["train_ids"]):
                return False
            held += split["validation"]
        if sorted(held) != sorted(fit["train_ids"]):
            return False
    return True


def compare(reply, fits):
    if any(reply[key]["status"] != "pass" for key in ["cli", "n4a"]):
        return False
    expected = [{"sample_ids": f["sample_ids"]} for f in fits]
    direct = reply["cli"]["output"]
    sdk = reply["n4a"]["output"]
    if len(direct) != 3 or len(sdk) not in (2, 3):
        return False
    for block, identities in zip(direct, expected):
        if (
            block["sample_ids"] != identities["sample_ids"]
            or len(block["values"]) != len(block["sample_ids"])
            or not all(
                len(v) == (4 if len(fits[0]["y"]) == 4 * len(fits[0]["x"]) else 1)
                and all(type(u) in (int, float) for u in v)
                for v in block["values"]
            )
        ):
            return False
    if len(sdk) == 3:
        return sdk == direct
    oof = {key: direct[1][key] + direct[2][key] for key in ("sample_ids", "values")}
    return sdk == [direct[0], oof]


def compare_data(row, fits):
    if any(row[key]["status"] != "pass" for key in ["cli", "n4a"]):
        return False
    direct = row["cli"]["output"]
    blocks = row["n4a"]["output"]
    role = row["role"]
    if role == "splitter":
        return (
            len(direct) == 1
            and bool(blocks)
            and direct[0]
            == [
                {k: b[k] for k in ("train_sample_ids", "validation_sample_ids")}
                for b in blocks
            ]
        )
    if len(blocks) != 3 or len(direct) != 3:
        return False
    for i, (fit, expected, block) in enumerate(
        zip(fits, direct, [blocks[2], *blocks[:2]], strict=True)
    ):
        if block["fold_id"] != (f"core.fold.{i - 1}" if i else None):
            return False
        if role in ("transformer", "selector"):
            if not i:
                expected = {k: v for k, v in expected.items() if k != "validation"}
            if any(block.get(k) != v for k, v in expected.items()):
                return False
            if not block["values"] or not all(
                v and None not in v for v in block["values"]
            ):
                return False
            continue
        if i and block["validation"] != {
            "sample_ids": fit["sample_ids"],
            "values": fit["probe"],
        }:
            return False
        if role == "sample_filter":
            if block["mask"] != expected:
                return False
            for key, source in (("sample_ids", "train_ids"), ("values", "x")):
                if block[key] != [
                    v
                    for v, keep in zip(fit[source], expected["keep"], strict=True)
                    if keep
                ]:
                    return False
        elif role == "augmenter":
            n = len(fit["x"])
            if (
                block["values"] != fit["x"] + expected["values"]
                or block["targets"] != [[v] for v in fit["y"]] + expected["targets"]
            ):
                return False
            if block["sample_ids"][n:] != expected["generated_ids"] or block[
                "target_names"
            ] != ["response"]:
                return False
            if (
                block["parents"] != expected["parents"]
                or block["mixing"] != expected["mixing"]
                or block["sample_ids"][:n] != fit["train_ids"]
                or len(set(block["sample_ids"])) != 2 * n
            ):
                return False
        else:
            return False
    return True


def invoke(runner, message):
    if callable(runner):
        return runner(message)
    reply = json.loads(
        subprocess.check_output([runner], input=json.dumps(message), text=True)
    )
    if reply["schema_version"] != 1 or reply["fixture"] != message["fixture"]:
        raise ValueError("runner response does not match fixture")
    return reply


def measure_procedure(row, runner, paired=False):
    row.update(
        operation="procedure",
        comparison="same_host_direct",
        tolerance="exact",
        fold_locality="pass",
        folds=[],
    )
    for scope in (0, 1, 2):
        request, fits = (
            numerical(row, scope)
            if row["role"] == "dedicated"
            else procedure(row, scope, paired)
        )
        message = {
            "schema_version": 1,
            "fixture": row["fixture"],
            "request": request,
            "direct": fits,
        }
        reply = invoke(runner, message)
        match = (
            reply["cli"]["status"] == reply["n4a"]["status"] == "pass"
            and reply["cli"]["output"] == reply["n4a"]["output"]
            and bool(reply["cli"]["output"][0]["outputs"])
            and reply["cli"]["output"][0]["sample_ids"] == fits[0]["train_ids"]
        )
        # A binding can return the same incorrect schema on both sides.
        if match and row["role"] == "dedicated":
            outputs = reply["n4a"]["output"][0]["outputs"]
            if "validation_scores" in request["numerical"]:
                match = {"mean_tree_variance", "remainder_fraction"} <= outputs[
                    "diagnostics"
                ].keys()
            if "group_columns" in request["numerical"]:
                match = type(outputs["diagnostics"]["fit_state"]) is int
        evidence = {
            "cli": reply["cli"],
            "n4a": reply["n4a"],
            "request": request,
            "direct": fits,
            "parity": {"status": "pass" if match else "fail"},
        }
        if not match:
            evidence["parity"]["reason"] = next(
                (
                    reply[k]["reason"]
                    for k in ("cli", "n4a")
                    if reply[k]["status"] != "pass"
                ),
                "direct typed output mismatch",
            )
        if not scope:
            row.update(evidence)
            if not match:
                row["fold_locality"] = "fail"
                return
            continue
        changed = deepcopy(message)
        source = changed["request"]["source"]
        excluded = 2 - scope
        source["x"][excluded * source["cols"]] += 1
        changed["direct"] = []
        check = invoke(runner, changed)["n4a"]
        passed = (
            match
            and check["status"] == "pass"
            and check["output"] == reply["n4a"]["output"]
        )
        evidence.update(changed=source["sample_ids"][excluded], isolated=passed)
        row["folds"].append(evidence)
        if not passed:
            row["fold_locality"] = "fail"
            evidence["reason"] = check.get(
                "reason", "direct or excluded-row comparison failed"
            )


def measure(row, steps, runner):
    pending = {
        "status": "pending",
        "reason": "no executable Rust fixture for this role yet",
    }
    row.update(cli=pending, n4a=pending, parity=pending, fold_locality="pending")
    stack = row["role"] == "composition" and steps is not None
    if not steps and not stack:
        return
    request, fits = stack_case(row) if stack else materialize(steps)
    model = stack or steps[-1]["role"] in ("regressor", "classifier")
    for fit in fits:
        fit["first_uses_y"] = stack or "y" in row["inputs"]
    message = {
        "schema_version": 1,
        "fixture": row["fixture"],
        "request": request,
        "direct": fits,
        "replay": model,
    }
    row.update(
        operation="cv_refit_predict"
        if model
        else "plan"
        if row["role"] == "splitter"
        else "cv_refit_data",
        request=request,
        direct=fits,
        comparison="same_host_direct",
        tolerance="exact",
    )
    reply = invoke(runner, message)
    row.update(cli=reply["cli"], n4a=reply["n4a"])
    match = (
        compare_stack(reply, fits)
        if stack
        else compare(reply, fits)
        if model
        else compare_data(row, fits)
    )
    if stack:
        row["comparison"] = "same_host_primitive_composition"
    comparison = reply
    if match and row.get("probabilities") and row["role"] == "classifier":
        extra = deepcopy(message)
        extra["request"]["prediction_names"] = ["response"]
        probability = invoke(runner, extra)
        row["probability_check"] = comparison = probability
        match = compare(probability, fits) and all(
            "probabilities" in b and "classes" in b
            for b in probability["n4a"]["output"]
        )
    row["parity"] = {"status": "pass" if match else "fail"}
    if not match:
        row["parity"]["reason"] = (
            "; ".join(comparison[k].get("reason", "") for k in ("cli", "n4a")).strip(
                "; "
            )
            or "same-host output mismatch"
        )
    if not match:
        row["fold_locality"] = "fail"
        print(
            row["method_id"],
            row["role"],
            *[comparison[k].get("reason", "") for k in ("cli", "n4a")],
            flush=True,
        )
        return
    if row["role"] == "splitter":
        row["fold_locality"] = "not_applicable"
        return
    # Change one excluded validation observation per fold. All the other
    # validation rows remain fixed probes for the same training population.
    row["fold_locality"] = "pass"
    row["perturbations"] = []
    for fold in (0, 1):
        changed = deepcopy(message)
        source = changed["request"]["dataset"]["dataset"]
        source["sources"][0]["array"]["values"][fold][1] += 0.125
        y = source["y"]["values"]
        if isinstance(y[fold], list):
            y[fold][0] += 0.5
        else:
            y[fold] = 1 - y[fold] if row["role"] == "classifier" else y[fold] + 0.125
        changed["direct"] = []
        changed["replay"] = False
        check = invoke(runner, changed)["n4a"]
        probe = fits[fold + 1]["sample_ids"][1:]

        def fixed(cell, probe, fold=fold, model=model):
            if not model:
                block = deepcopy(cell["output"][fold])
                block["validation"]["values"] = block["validation"]["values"][1:]
                return block
            block = cell["output"][fold + 1 if len(cell["output"]) == 3 else 1]
            return {
                k: [block[k][block["sample_ids"].index(key)] for key in probe]
                for k in ("values", "probabilities")
                if k in block
            } | {"classes": block.get("classes")}

        passed = check["status"] == "pass" and fixed(check, probe) == fixed(
            row["n4a"], probe
        )
        if passed and "probability_check" in row:
            changed["request"]["prediction_names"] = ["response"]
            check = invoke(runner, changed)["n4a"]
            passed = check["status"] == "pass" and fixed(check, probe) == fixed(
                row["probability_check"]["n4a"], probe
            )
        row["perturbations"].append(
            {
                "fold": fold,
                "changed": source["sample_ids"][fold],
                "probes": probe,
                "pass": passed,
            }
        )
        if not passed:
            row["fold_locality"] = "fail"
            row["perturbations"][-1]["reason"] = check.get(
                "reason", "fixed probe changed"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("crosswalk", type=Path)
    parser.add_argument("runner", type=Path)
    parser.add_argument("output", type=Path)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument(
        "--baseline",
        action="store_true",
        help="run the original composed and operand fixtures",
    )
    scope.add_argument(
        "--generic", action="store_true", help="require every generic method and role"
    )
    parser.add_argument(
        "--sdk", default="rust", choices=("rust", "python", "r", "octave", "wasm")
    )
    parser.add_argument("--entry", type=Path, help="host runner script")
    args = parser.parse_args()
    if args.sdk != "rust" and args.entry is None:
        parser.error("--entry is required for Python, R, Octave and WASM")
    if args.sdk == "python":
        import runpy

        host = runpy.run_path(str(args.entry))
        with host["python_runner"](args.runner) as runner:
            return run_suite(args, host["manifest"](), runner)
    if args.sdk == "wasm":
        from browser import Browser

        browser = Browser(args.runner, args.entry.resolve())
        return run_suite(args, browser.manifest, browser)
    manifest = json.loads(subprocess.check_output([args.runner, "--manifest"]))
    return run_suite(args, manifest)


def check_presets(rows, runner, path):
    """Compare explicit options and preset expansion through both public routes."""
    catalog = {row["method_id"]: row for row in rows}
    with path.open("w") as stream:
        cases = {name: {"options": params} for name, params in OPTIONS.items()}
        for name, (preset, options, common) in PRESETS.items():
            cases[name] = {"preset": common | {"preset": preset}}
            if options is not None:
                cases[name]["explicit"] = common | options
        for name, variants in cases.items():
            primary = catalog[name]
            outputs = []
            for label, params in variants.items():
                probe = {
                    k: primary[k]
                    for k in ("method_id", "role", "inputs", "required_params", "defaults")
                }
                probe["fixture"] = f"{primary['fixture']}.{label}"
                probe["options"] = params
                if probe["role"] == "generic":
                    measure_procedure(probe, runner)
                else:
                    steps = deepcopy(primary["request"]["pipeline"]["steps"])
                    steps[0]["params"].update(probe["options"])
                    measure(probe, steps, runner)
                print(json.dumps(probe, allow_nan=False), file=stream)
                expected = "not_applicable" if probe["role"] == "splitter" else "pass"
                if probe["fold_locality"] != expected:
                    raise ValueError(f"{name} {label} failed: {probe['parity']}")
                outputs.append(
                    [case["n4a"]["output"] for case in [probe, *probe.get("folds", [])]]
                )
            if len(outputs) == 2 and outputs[0] != outputs[1]:
                raise ValueError(f"{name} preset differs from explicit options")


def run_suite(args, manifest, runner=None):
    rows = list(inventory(json.loads(args.crosswalk.read_text()), manifest))
    cases = json.loads((HERE / "baseline.json").read_text())
    cases += json.loads((HERE / "operands.json").read_text())
    fixtures = {(case[0]["method_id"], case[0]["role"]): case for case in cases}
    if len(fixtures) != len(cases):
        raise ValueError("duplicate primary method-role fixture")

    shared = {
        "schema_version": 1,
        "sdk": args.sdk,
        "platform": platform.platform(),
        "abi": manifest["abi"],
        "build": manifest["build"],
        "library_sha256": manifest["sha256"]
        if args.sdk == "wasm"
        else hashlib.sha256(
            Path(os.environ["NIRS4ALL_METHODS_LIB"]).read_bytes()
        ).hexdigest(),
        "core": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=HERE, text=True
        ).strip(),
    }
    if args.sdk != "rust":
        from hosts import Host

        entry = args.entry.resolve()
        shared["sdk_revision"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=entry.parent, text=True
        ).strip()
        args.runner = runner or Host(args.sdk, args.runner, entry, manifest)
        if args.sdk == "python":
            shared["python"] = platform.python_version()
    args.output.mkdir(parents=True, exist_ok=True)

    def run_case(pair):
        row, steps = pair
        try:
            if (
                row["role"] in ("generic", "dedicated")
                and not args.baseline
                and not (args.generic and row["role"] == "dedicated")
            ):
                measure_procedure(row, args.runner)
            else:
                if not args.baseline:
                    if steps:
                        steps = steps[:1]
                        # Qualify the catalog default separately from explicitly
                        # configured model and draw cases in the baseline suite.
                        steps[0]["params"] = {}
                        if "draws" in steps[0].get("fit_inputs", {}):
                            del steps[0]["fit_inputs"]["draws"]
                    else:
                        steps = (
                            []
                            if row["role"] == "composition" and not args.generic
                            else fixture(row)
                        )
                measure(row, steps, args.runner)
            if (
                row["parity"]["status"] == "pending"
                and row["role"] not in ("dedicated", "composition")
                and args.generic
            ):
                raise ValueError("missing generic fixture")
        except (
            ValueError,
            KeyError,
            IndexError,
            subprocess.CalledProcessError,
        ) as error:
            failed = {"status": "fail", "reason": str(error)}
            row.update(cli=failed, n4a=failed, parity=failed, fold_locality="fail")
        if row["fold_locality"] == "fail":
            if row["parity"]["status"] == "pass":
                row["parity"] = {"status": "fail", "reason": "failed scope comparison"}
            print("FAILED", row["method_id"], row["role"], flush=True)
        return row

    work = [(r, fixtures.pop((r["method_id"], r["role"]), None)) for r in rows]
    with (
        (args.output / "records.jsonl").open("w") as stream,
        ThreadPoolExecutor(max_workers=6) as pool,
    ):
        mapper = map if args.sdk == "wasm" else pool.map
        for row in mapper(run_case, work):
            print(
                json.dumps({**shared, **row}, allow_nan=False), file=stream, flush=True
            )
    if fixtures or len(cases) == 0:
        raise ValueError(f"unmatched fixture inventory {fixtures}")
    conditional = next(
        r
        for r in rows
        if r["method_id"] == "preprocessing.orthogonalization.epo"
        and r["role"] == "transformer"
    )
    conditional = {key: conditional[key] for key in ("method_id", "role", "inputs")}
    conditional["fixture"] = "catalog.epo.groups.v1"
    measure(
        conditional,
        [
            {
                "method_id": conditional["method_id"],
                "role": "transformer",
                "params": {"differences": "groups"},
                "fit_inputs": {"groups": {"metadata": "group"}},
            },
            {
                "method_id": "models.regularized.ridge",
                "role": "regressor",
                "params": {},
            },
        ],
        args.runner,
    )
    (args.output / "conditional.json").write_text(json.dumps({**shared, **conditional}))
    with (args.output / "inventory.tsv").open("w") as stream:
        print(
            "method_id",
            "role",
            "route",
            f"{args.sdk}_parity",
            "fold_locality",
            "required_inputs",
            sep="\t",
            file=stream,
        )
        for row in rows:
            required = [
                name for name, usage in row["inputs"].items() if usage == "required"
            ]
            print(
                row["method_id"],
                row["role"],
                row["route"],
                row["parity"]["status"],
                row["fold_locality"],
                ",".join(required) or "-",
                sep="\t",
                file=stream,
            )
    if not args.baseline:
        paired = next(r for r in rows if r["method_id"] == "utilities.transfer_metrics")
        extra = {
            k: paired[k]
            for k in ("method_id", "inputs", "required_params", "role", "fixture")
        }
        extra["fixture"] += ".paired"
        measure_procedure(extra, args.runner, paired=True)
        (args.output / "paired.json").write_text(json.dumps({**shared, **extra}))
        if extra["fold_locality"] != "pass":
            raise ValueError("paired transfer comparison failed")
        check_presets(rows, args.runner, args.output / "presets.jsonl")
    counts = Counter(r["parity"]["status"] for r in rows)
    index = {
        **shared,
        "ids": len({r["method_id"] for r in rows}),
        "generic": len(manifest["methods"]),
        "kinds": Counter(m["kind"] for m in manifest["methods"]),
        "cells": counts,
        "conditional": conditional["parity"],
        "locality": Counter(r["fold_locality"] for r in rows + [conditional]),
        "by_role": {
            role: Counter(r["parity"]["status"] for r in rows if r["role"] == role)
            for role in sorted({r["role"] for r in rows})
        },
    }
    (args.output / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    print(json.dumps(index))
    return int(
        bool(
            counts["fail"]
            or conditional["parity"]["status"] != "pass"
            or index["locality"]["fail"]
            or (counts["pending"] and not (args.baseline or args.generic))
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
