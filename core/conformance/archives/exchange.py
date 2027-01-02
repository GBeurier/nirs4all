"""Write with each installed package and read the files in fresh processes."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import nirs4all_io
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

import nirs4all

PACK = Path(__file__).resolve().parents[1]
CORE = PACK.parent
BINDINGS = CORE / "bindings"
SDK = Path(os.getenv("NIRS4ALL_SDK_SOURCE", CORE.parent))
CLIENTS = {
    "python": [sys.executable, SDK / "tests/conformance/run_scenarios.py"],
    "r": [os.getenv("RSCRIPT", "Rscript"), Path(os.getenv("NIRS4ALL_R_SOURCE", CORE.parent / "r")) / "tests/conformance/run_scenarios.R"],
    "octave": [os.getenv("OCTAVE", "octave-cli"), "-qf", BINDINGS / "matlab/tests/conformance/run_scenarios.m"],
    "node": [os.getenv("NODE", "node"), BINDINGS / "wasm/tests/conformance/run_scenarios.mjs"],
}
# Use the scenario recipes and rows. Only the producer and consumer change.
SCENARIOS = {
    "native.y_processing.pls_two_targets": "pipeline",
    "native.classification.text_classes": "pipeline",
    "native.stack.new_rows.mean": "pipeline",
    "native.sources.named": "pipeline",
    "native.workspace.shared": "workspace",
    "native.model.folder": "results",
}


# What a folder of results or a workspace keeps of a run, as the writer and the reader see it.
KEPT = ("models", "ranking", "scores", "folds", "predictions", "average", "fold_samples")


def score_lines(answers: dict) -> dict:
    """Each score by what it measures."""
    table = answers["scores"]
    names = ("target", "partition", "basis", "fold", "class", "metric")
    keys = zip(*(table[name] for name in names if name in table), strict=True)
    lines: dict = {}
    for key, value in zip(keys, table["value"], strict=True):
        lines.setdefault(key, []).append(value)
    return lines


def foreign_scores(file: dict, run: dict) -> list[str]:
    """The scores of a model file that the run does not have."""
    held, own = score_lines(file), score_lines(run)
    if not held:
        return ["the file holds no score"]

    def known(value, values):
        return any(value == one or None not in (value, one) and abs(value - one) <= 1e-12 for one in values)

    return [f"score {key}: {value}" for key, values in held.items() for value in values if not known(value, own.get(key, []))]


def differences(expected, observed, atol: float, where: str = "") -> list[str]:
    """What `observed` lacks or holds with another value; more content is accepted."""
    if isinstance(expected, dict):
        if not isinstance(observed, dict):
            return [f"{where}: {observed!r} is no object"]
        return [line for key, value in expected.items() for line in differences(value, observed.get(key), atol, f"{where}/{key}")]
    if isinstance(expected, list):
        if not isinstance(observed, list) or len(observed) != len(expected):
            return [f"{where}: expected {len(expected)} items"]
        return [line for i, pair in enumerate(zip(expected, observed, strict=True)) for line in differences(*pair, atol, f"{where}/{i}")]
    if type(expected) in (int, float) and type(observed) in (int, float):
        return [] if abs(expected - observed) <= atol else [f"{where}: {observed!r} instead of {expected!r}"]
    return [] if expected == observed else [f"{where}: {observed!r} instead of {expected!r}"]


def prepare(folder, case, work):
    """Copy the files of one case and write the plan of its reader."""
    shutil.rmtree(work / "files", ignore_errors=True)
    (work / "files").mkdir(parents=True)
    plan = {"id": case["id"], "route": "archive", "kind": case["kind"], "recipe": None,
            "operations": [name for name in ("open", "predict") if name in case]}
    if "columns" in case:
        plan["columns"] = case["columns"]
    for name in ("file", "query"):
        if name in case:
            source, target = folder / case[name], work / "files" / Path(case[name]).name
            (shutil.copytree if source.is_dir() else shutil.copyfile)(source, target)
            plan[name] = str(target)
    (work / "plan.json").write_text(json.dumps(plan))


def classifier(folder):
    """A fitted scikit-learn recipe with text classes and groups; the rows to read and its predictions before the export."""
    data = json.loads((PACK / "batteries/fixtures/classification_multiclass.json").read_text())
    x, ids = np.asarray(data["x"]), [f"row{i}" for i in range(len(data["x"]))]
    labels = np.asarray(["dry", "medium", "wet"])[np.unique(data["labels"], return_inverse=True)[1]]
    train = nirs4all_io.dataset({"spectra": x}, y=labels, sample_ids=ids, task_type="classification", metadata={"plot": data["groups"]})
    query = nirs4all_io.dataset({"spectra": x[:4]}, sample_ids=ids[:4])
    result = nirs4all.run([StandardScaler(), {"split": GroupKFold(3), "group": "plot"}, LogisticRegression(max_iter=500)], train.multimodal,
                          save_artifacts=False, random_state=17, verbose=0, save_charts=False, plots_visible=False)
    predicted = nirs4all.predict(result, query.multimodal)
    folder.mkdir()
    result.export(folder / "python_classes.n4a")
    (folder / "query.json").write_text(json.dumps(query.to_dict()))
    case = {"kind": "host", "file": "python_classes.n4a", "query": "query.json", "open": {}, "predict": {}}
    return case, {"predict": {"table": {"sample_ids": list(predicted.sample_ids), "predicted": np.ravel(predicted.predicted).tolist()}}}


def observation(work, host):
    result = json.loads((work / f"{host}.observation.json").read_bytes())
    if result["status"] != "ok":
        raise SystemExit(f"{host} {work.name}: {result['message']}")
    return result


def write(root, host):
    for name, kind in SCENARIOS.items():
        work = root / name
        work.mkdir(parents=True)
        scenario = PACK / "scenarios" / f"{name}.yaml"
        plan = json.loads(subprocess.check_output([os.getenv("N4T_VERIFY", "n4t-verify"), "plan", scenario]))
        if kind == "pipeline":
            plan["operations"] = ["export", "predict"]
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
            suffix = "n4a" if kind == "pipeline" else kind
            key = f"{writer}.{name}"
            case = {"id": key, "kind": kind, "file": f"{writer}.{suffix}", "open": {}, "predict": {},
                    "query": plan["query"] or plan["query_record"], "columns": plan["columns"]}
            if kind == "workspace":
                del case["predict"], case["query"]
                expected = {"open": result["replay"][writer]}
            else:
                expected = {"open": {"results": result["fit"]}, "predict": result["replay"]}
            if not all(expected["open"]["results"][name] for name in KEPT) or not all(expected.values()):
                raise SystemExit(f"{key}: the writer returned empty values")
            prepare(work, case, reads / key)
            yield key, kind, expected

    case, fitted = classifier(root / "host")
    key = "python.host"
    prepare(root / "host", case | {"id": key}, reads / key)
    yield key, "host", fitted


def compare(host, kind, expected, seen):
    opened, errors = seen["open"], []
    if opened["status"] != "ok":
        return [opened["message"]]
    if kind != "workspace":
        replay = seen["predict"]
        if kind == "host" and host != "python":
            refused = replay["status"] == "refused" and "needs a `python` host" in replay["message"]
            return [] if refused else [f"expected a refusal without a Python host: {replay}"]
        if replay["status"] != "ok":
            return [replay["message"]]
        errors = differences(expected["predict"], replay["value"], 1e-12)
    if kind == "host":
        return errors
    run, found = expected["open"], opened["value"]
    if kind == "pipeline":
        return errors + foreign_scores(found, run["results"])
    if kind == "workspace":
        errors += differences(run["recipe"], found["recipe"], 0)
        found = found["results"]
    return errors + differences({name: run["results"][name] for name in KEPT}, found, 1e-12)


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
