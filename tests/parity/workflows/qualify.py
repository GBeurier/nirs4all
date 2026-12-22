"""Require every named installed workflow observation before reporting success."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from unittest import TestCase


def client_environment(root):
    # POSIX test harness. Expose only shell utilities needed by R and Octave.
    tools = root / "bin"
    tools.mkdir()
    for name in [
        "sh",
        "bash",
        "sed",
        "uname",
        "dirname",
        "basename",
        "rm",
        "mktemp",
        "tr",
        "cat",
        "ls",
        "grep",
        "cut",
        "sort",
        "head",
        "tail",
        "which",
        "id",
        "env",
    ]:
        if path := shutil.which(name):
            (tools / name).symlink_to(path)
    env = {
        k: os.environ[k]
        for k in (
            "R_LIBS_USER",
            "OCTAVE_HOME",
            "NIRS4ALL_CORE_CLI",
            "NIRS4ALL_MATLAB",
            "N4M_EXPECTED_LIBRARY_SHA256",
        )
        if k in os.environ
    }
    env.update(HOME=str(root), PATH=str(tools), WORKSPACE_TEST_PATH=str(tools))
    return env


def build_go_reader(root):
    source = Path(__file__).resolve().parents[3] / "examples/adapters/read-workspace.go"
    reader = root / "read-workspace"
    subprocess.run(["go", "build", "-trimpath", "-o", reader, source], check=True)
    return reader


def required_cells():
    """Define the denominator independently of the hosts and collected results."""
    import onnx_linear

    yield from onnx_linear.expected_observations()
    for host in ("python", "r", "octave", "js"):
        for case in ("valid", "unicode"):
            yield "u07", host, "predict", case, "passed"
        for case in (
            "scalar",
            "blank",
            "empty",
            "multiple",
            "null",
            "null_item",
            "nested_name",
            "number",
            "nested_state",
        ):
            yield "u07", host, "load", case, "invalid_predictor"
    for host in ("sdk", "core"):
        yield "u07", host, "select", "grid", "passed"
    for host in ("cli", "python", "node", "go", "r", "octave"):
        yield "score_links", host, "query", "ridge-experiment-backup", "passed"
        yield "score_links", host, "query", "ridge-full-train-no-validation", "passed"
    for host in ("cli", "python", "r", "octave"):
        yield "score_links", host, "open_experiment", "wrong-score-target", "invalid_score_target"
    yield "score_links", "js", "open_experiment", "wrong-score-target", "inconsistent_projection_target"
    for host in ("cli", "sdk", "python", "node", "r", "octave"):
        for operation in ("fit", "predict"):
            yield "stacking", host, operation, "nested-oof-ridge", "passed"
        yield "stacking", host, "fit_scope", "retained-test-labels", "passed"
    yield "stacking", "cli", "fit_scope", "retained-test-intervention", "passed"
    for host in ("cli", "sdk", "python", "node", "r", "octave"):
        for suffix in ("", "-zero-role", "-origin-fallback"):
            for operation in ("fit", "predict"):
                yield "weighted_pls", host, operation, "identity-weighted-pls" + suffix, "passed"
        for reason in ("missing_weight", "negative_weight"):
            yield "weighted_pls", host, "fit", "identity-weighted-pls", reason
    for host in ("r", "octave", "node", "go"):
        for operation in ("list", "read_prediction", "verify_objects"):
            yield (
                "standalone_workspace",
                host,
                operation,
                "standalone-prediction-backup",
                "passed",
            )
    for host in ("r", "octave", "go"):
        yield (
            "standalone_workspace",
            host,
            "append_prediction",
            "standalone-prediction-fixture",
            "passed",
        )
    from standalone_workspace import RECORD_CASE

    yield "standalone_workspace", "r", "append_record", RECORD_CASE, "passed"
    for host in ("python", "r", "node"):
        for lookup in ("record", "unknown-profile", "unknown-id"):
            yield "standalone_workspace", host, "read_record", f"{RECORD_CASE}-{lookup}", "passed"
    for host in ("sdk", "python", "r", "octave", "js"):
        for order in (
            "ks_snv_pls10",
            "snv_ks_pls10",
            "scaler_ks_pls3",
            "snv_ks_scaler_pls3",
            "snv_ks_scaler_pls3_validation_labels",
        ):
            yield "kennard_stone", host, "validate", order, "passed"
        for order in ("spxy_scaler_pls3", "scaler_spxy_pls3", "snv_spxy_scaler_pls3"):
            yield "spxy", host, "validate", order, "passed"
        for representation in ("json", "yaml"):
            yield (
                "portable_selection",
                host,
                "select",
                f"portable_methods_pipeline_{representation}",
                "passed",
            )
        for case in ("ordered", "permuted"):
            yield "conformal", host, "metrics", case, "passed"
            yield "conformal", host, "metrics", case, "invalid_truth_ids"
    for host in ("cli", "sdk", "python", "r", "octave", "js"):
        yield "conformal", host, "predict", "small-sample-mixed", "passed"
    for host in ("cli", "python", "r", "octave", "js"):
        yield "conformal", host, "calibrate", "strict-rank-finite", "passed"
        yield "conformal", host, "calibrate", "strict-rank-exhausted", "small_sample_rank"
    for host in ("cli", "sdk", "python", "r", "octave", "js"):
        yield "tuning_r2", host, "tune", "pooled_r2_refit", "passed"
        yield "tuning_r2", host, "tune", "heldout", "invalid_partition"
    for profile, targets in (
        ("ragged", ("protein", "moisture")),
        ("classification", ("binary", "grade")),
    ):
        yield from multimodal_cells(profile)
        if profile == "ragged":
            yield profile, "sdk", "fit_scope", "target_refit", "passed"
        else:
            yield profile, "sdk", "fit", "sdk", "passed"
            yield profile, "sdk", "fit_scope", "masked", "passed"
            yield profile, "sdk", "fit_scope", "heldout", "passed"
            for case in ("original", "fresh"):
                yield profile, "sdk", "predict", f"sdk:{case}", "passed"
        for host in ("python", "r", "octave", "node"):
            for target in targets:
                yield profile, host, "query_observations", target, "passed"
            yield profile, host, "fit_scope", "masked", "passed"
            if profile == "ragged":
                yield profile, host, "fit_scope", "heldout", "passed"
                yield profile, host, "fit_scope", "grouped", "passed"
                yield profile, host, "fit_scope", "target_refit", "passed"
                for case in ("cross_fold", "cross_test"):
                    yield profile, host, "fit_scope", case, "invalid_origin"


def multimodal_cells(profile):
    for producer in ("python", "r"):
        yield profile, producer, "fit", producer, "passed"
        for host in ("octave", "node", "go"):
            yield profile, host, "query", producer, "passed"
    for producer in ("octave", "node"):
        yield profile, producer, "fit", producer, "passed"
    for host in ("python", "r", "octave", "node"):
        for producer in ("python", "r", "octave", "node"):
            yield profile, host, "retrain", producer, "passed"
            for case in ("original", "fresh"):
                yield profile, host, "predict", f"{producer}:{case}", "passed"
    for case in ("original", "fresh"):
        yield profile, "workspace", "predict", f"r:{case}", "passed"


def require_complete(observations, *, example=None, client=None):
    expected = Counter(
        cell
        for cell in required_cells()
        if (example is None or cell[0] == example)
        and (client is None or cell[1] == client)
    )
    actual = Counter(
        (profile, row["host"], row["operation"], row["case"], row["outcome"])
        for profile, rows in observations.items()
        for row in rows
    )
    if not expected or expected != actual:
        raise AssertionError(
            f"Missing required observations {expected - actual}. "
            f"Unexpected observations {actual - expected}."
        )


def run_example(name, *, client=None, go_reader=None):
    if name == "onnx_linear":
        import onnx_linear

        return onnx_linear.run()
    if name == "weighted_pls":
        import weighted_pls

        with tempfile.TemporaryDirectory(prefix="weighted PLS ") as folder:
            root = Path(folder)
            return weighted_pls.run(root, client_environment(root))
    if name == "stacking":
        import stacking

        with tempfile.TemporaryDirectory(prefix="nested stacking ") as folder:
            root = Path(folder)
            return stacking.run(root, client_environment(root))
    if name == "score_links":
        import score_links

        with tempfile.TemporaryDirectory(prefix="score links ") as folder:
            root = Path(folder)
            return score_links.run(
                root, client_environment(root), go_reader or build_go_reader(root)
            )
    if name == "standalone_workspace":
        import standalone_workspace

        with tempfile.TemporaryDirectory(prefix="standalone workspace ") as folder:
            root = Path(folder)
            return standalone_workspace.run(
                root, client_environment(root), go_reader or build_go_reader(root)
            )
    if name in ("ragged", "classification"):
        import workspace

        return workspace.run(
            include_go=True, classifier=name == "classification", go_reader=go_reader
        )
    if name == "u07":
        import raw_u07
        import u07_selection

        root = Path(os.environ["NIRS4ALL_MULTIMODAL_FIXTURE"])
        source = Path(os.environ["NIRS4ALL_SDK_SOURCE"]) / u07_selection.EXAMPLE
        return raw_u07.main() + u07_selection.run(root, source)
    if name == "conformal":
        import conformal

        return conformal.run()
    if name == "tuning_r2":
        import tuning_r2

        return tuning_r2.run()
    import kennard_stone

    if name == "portable_selection":
        return kennard_stone.run_portable_selection(client=client)
    return {
        "kennard_stone": kennard_stone.run,
        "spxy": kennard_stone.run_spxy,
    }[name]()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    examples = sorted({cell[0] for cell in required_cells()})
    hosts = sorted({cell[1] for cell in required_cells()})
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--list-examples",
        nargs="?",
        const="all",
        choices=["all", *hosts],
        help="List expected checks by client without loading the clients",
    )
    mode.add_argument(
        "--example",
        choices=examples,
        help="Run one example across its required clients",
    )
    mode.add_argument(
        "--output", type=Path, help="New file for synthetic workflow evidence"
    )
    parser.add_argument(
        "--client",
        choices=sorted(
            {h for p, h, *_ in required_cells() if p == "portable_selection"}
        ),
        help="Run the portable selection example through just this client",
    )
    args = parser.parse_args()
    if args.client and args.example != "portable_selection":
        parser.error("--client requires --example portable_selection")
    if args.list_examples:
        print("client\texample\toperation\tcase\texpected")
        for profile, host, *fields in sorted(required_cells()):
            if args.list_examples in ("all", host):
                print(host, profile, *fields, sep="\t")
        return
    if not __debug__:
        raise RuntimeError("The workflow comparators require enabled Python assertions")
    if args.example:
        rows = run_example(args.example, client=args.client)
        require_complete({args.example: rows}, example=args.example, client=args.client)
        print(f"Verified {len(rows)} observations for {args.example}")
        return

    import conformal
    import u07_selection

    root = Path(os.environ["NIRS4ALL_MULTIMODAL_FIXTURE"])
    files = {
        name: root / name
        for name in (
            "train.json",
            "recipe.json",
            "predictor.json",
            "predict.json",
            "expected.json",
            "oracle-evidence.json",
        )
    }
    files["workflow_dense.json"] = conformal.FIXTURE
    for source in ("onnx_linear.py", "onnx_linear.mjs"):
        files[source] = Path(__file__).with_name(source)
    files["standalone_prediction.json"] = (
        Path(__file__).resolve().parents[1] / "fixtures" / "standalone_prediction.json"
    )
    files["native_stack.json"] = (
        Path(__file__).resolve().parents[1] / "fixtures" / "native_stack.json"
    )
    files["weighted_pls.json"] = (
        Path(__file__).resolve().parents[1] / "fixtures" / "weighted_pls.json"
    )
    files["u07_example"] = (
        Path(os.environ["NIRS4ALL_SDK_SOURCE"]) / u07_selection.EXAMPLE
    )
    files["sdk_cases"] = (
        Path(os.environ["NIRS4ALL_SDK_SOURCE"])
        / "tests/integration/parity/cases_baseline.py"
    )
    parity = Path(__file__).resolve().parents[1]
    for extension in ("json", "yaml"):
        name = f"portable_methods_pipeline.{extension}"
        files[name] = parity / "fixtures" / name
    files["portable_python_oracle.json"] = (
        parity / "expected/portable_python_oracle.json"
    )
    files.update(
        {
            key: Path(os.environ[key])
            for key in (
                "NIRS4ALL_CORE_CLI",
                "N4M_LIBRARY_PATH",
                "NIRS4ALL_RAGGED_NODE",
                "NIRS4ALL_ORT_JS",
                "NIRS4ALL_METHODS_JS",
            )
        }
    )
    inputs = {
        key: hashlib.sha256(path.read_bytes()).hexdigest()
        for key, path in files.items()
    }
    with tempfile.TemporaryDirectory(prefix="workflow readers ") as folder:
        go_reader = build_go_reader(Path(folder))
        observations = {
            name: run_example(name, go_reader=go_reader) for name in examples
        }
    require_complete(observations)
    # A missing consumer result must fail even if another replaces it and
    # the number of observations is unchanged.
    for example in ("u07", "standalone_workspace", "score_links", "stacking", "weighted_pls", "onnx_linear"):
        rows = observations[example]
        for damaged in (rows[:-1], [*rows[:-1], rows[0]]):
            with TestCase().assertRaisesRegex(
                AssertionError, "Missing required observations"
            ):
                require_complete({**observations, example: damaged})
    if args.output:
        with args.output.open("x", encoding="utf-8") as file:
            json.dump(
                {
                    "schema": "nirs4all.workflow-evidence.v1",
                    "sha256": inputs,
                    "observations": observations,
                },
                file,
                allow_nan=False,
            )
    print(
        f"Verified {sum(map(len, observations.values()))} required workflow observations"
    )


if __name__ == "__main__":
    main()
