"""Write with each installed package and read the files in fresh processes."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import check
import generate

CORE = generate.PACK.parent
BINDINGS = CORE / "bindings"
CLIENTS = {
    "python": [sys.executable, generate.LAUNCHER],
    "r": [os.getenv("RSCRIPT", "Rscript"), Path(os.getenv("NIRS4ALL_R_SOURCE", CORE.parent / "nirs4all-r")) / "tests/conformance/run_scenarios.R"],
    "octave": [os.getenv("OCTAVE", "octave-cli"), "-qf", BINDINGS / "matlab/tests/conformance/run_scenarios.m"],
    "node": [os.getenv("NODE", "node"), BINDINGS / "wasm/tests/conformance/run_scenarios.mjs"],
}
# Use the scenario recipes and rows. Only the producer and consumer change.
SCENARIOS = {
    "native.y_processing.pls_two_targets": "pipeline",
    "native.classification.text_classes": "pipeline",
    "native.stack.new_rows.mean": "pipeline",
    "native.sources.named": "pipeline",
    "native.multimodal.ragged": "multimodal",
    "native.workspace.shared": "workspace",
    "native.model.folder": "experiment",
}


def observation(work, host):
    result = json.loads((work / f"{host}.observation.json").read_bytes())
    if result["status"] != "ok":
        raise SystemExit(f"{host} {work.name}: {result['message']}")
    return result


def write(root, host):
    for name, kind in SCENARIOS.items():
        work = root / name
        work.mkdir(parents=True)
        scenario = generate.PACK / "scenarios" / f"{name}.yaml"
        plan = json.loads(subprocess.check_output([os.getenv("N4T_VERIFY", "n4t-verify"), "plan", scenario]))
        if kind == "pipeline":
            plan["operations"] = ["write", "predict"]
        (work / "plan.json").write_text(json.dumps(plan))
    subprocess.run([*CLIENTS[host], root, *SCENARIOS], check=True)


def exchanges(root, reads):
    for writer in CLIENTS:
        source = root / writer
        write(source, writer)
        for name, kind in SCENARIOS.items():
            work = source / name
            plan = json.loads((work / "plan.json").read_bytes())
            result = observation(work, writer)
            suffix = {"pipeline": "n4a", "multimodal": "model.json"}.get(kind, kind)
            key = f"{writer}.{name}"
            case = {"id": key, "kind": kind, "file": f"{writer}.{suffix}", "open": {}, "predict": {},
                    "query": plan["query"] or plan["query_record"]}
            if kind == "workspace":
                saved = result["replay"][writer]
                case["run_id"] = saved["catalog"]["runs"][0]["run_id"]
                expected = {"stored": check.stored(saved)}
                del case["predict"], case["query"]
            else:
                replay = result["replay"]
                expected = {key: replay[key] for key in ("sample_ids", "target_names", "y_pred")}
                for field in ("class_names", "y_proba"):
                    if field in replay:
                        expected[field] = replay[field]
            if kind in ("workspace", "experiment"):
                expected["scores"] = check.scores(result["fit"])
            if not all(expected.values()):
                raise SystemExit(f"{key}: the writer returned empty values")
            check.plan(work, case, reads / key)
            yield key, kind, expected

    out = generate.Writer(root / "host")
    generate.classifier(out)
    (case, fitted), = out.cases
    key = "python.host"
    del case["retrain"], case["data"]
    check.plan(out.folder, case | {"id": key}, reads / key)
    yield key, "host", fitted


def compare(host, kind, expected, seen):
    opened = seen["open"]
    if opened["status"] != "ok":
        return [opened["message"]]
    if kind == "workspace":
        actual = {"stored": check.stored(opened["value"]), "scores": check.scores(opened["value"])}
    else:
        replay = seen["predict"]
        refusal = check.expected_refusal(host, kind, "predict")
        if refusal:
            return check.judge_operation("predict", {}, replay, refusal)
        if replay["status"] != "ok":
            return [replay["message"]]
        actual = replay["value"] if kind == "host" else replay["value"]["prediction"]
        if kind == "experiment":
            actual["scores"] = check.scores(opened["value"])
    return check.differences(expected, actual, 1e-12)


def main():
    # A configured Python bridge would let another client run the Python model.
    os.environ.pop("NIRS4ALL_HOST_PYTHON", None)
    report = []
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        reads = root / "read"
        cases = list(exchanges(root, reads))
        ids = [key for key, _, _ in cases]
        for host, command in CLIENTS.items():
            subprocess.run([*command, reads, *ids], check=True)
            for key, kind, expected in cases:
                seen = observation(reads / key, host)
                errors = compare(host, kind, expected, seen["fit"])
                report.append({"case": key, "reader": host, "versions": seen["versions"], "errors": errors})
                for error in errors[:3]:
                    print(f"{key} -> {host}: {error}", file=sys.stderr)
    print(json.dumps(report, indent=2))
    failures = sum(bool(row["errors"]) for row in report)
    print(f"{len(report)} reads, {failures} failed", file=sys.stderr)
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
