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
    "native.model.folder": "experiment",
}


def walk(document):
    """Every object of a JSON document, the outer ones first."""
    if isinstance(document, dict):
        yield document
        if isinstance(document.get("payload_json"), str):  # a workspace record keeps the text of its host
            yield from walk(json.loads(document["payload_json"]))
        document = list(document.values())
    if isinstance(document, list):
        for value in document:
            yield from walk(value)


def cells(block: dict):
    """The (sample ID, target name, value) cells of one prediction block."""
    values = block.get("values", block.get("y_pred"))
    names = block.get("target_names") or ["y"]
    width = 1 if len(names) == 1 else len(names)
    if values and not isinstance(values[0], list):
        values = [values[i : i + width] for i in range(0, len(values), width)]
    for sample, row in zip(block["sample_ids"], values, strict=True):
        for name, value in zip(names, row, strict=True):
            yield sample, name, value


def blocks(document) -> list[dict]:
    return [item for item in walk(document) if isinstance(item.get("sample_ids"), list) and item.get("values", item.get("y_pred"))]


def stored(document) -> dict:
    """The out-of-fold averages that a result keeps, by model and sample ID."""
    table: dict = {}
    for block in blocks(document):
        if block.get("fold_id") == "avg" and str(block.get("partition")).startswith("val"):
            model = block.get("config_name") or block.get("variant_id")
            for sample, name, value in cells(block):
                table.setdefault(f"{model} {name}", {}).setdefault(sample, value)
    return table


def scores(document) -> dict:
    """The primary metric of every score report, by target, variant, partition and fold."""
    table = {}
    for report in walk(document):
        metrics = report.get("metrics")
        if isinstance(metrics, dict) and "partition" in report and "fold_id" in report:
            key = "+".join(report.get("target_names") or ["y"]), report.get("variant_id"), report["partition"], report["fold_id"]
            table.setdefault(" ".join(map(str, key)), metrics.get("rmse", metrics.get("accuracy")))
    return table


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
    if "run_id" in case:
        plan["run_id"] = case["run_id"]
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
    return case, {"sample_ids": predicted.sample_ids, "values": np.ravel(predicted.y_pred).tolist()}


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
            suffix = "n4a" if kind == "pipeline" else kind
            key = f"{writer}.{name}"
            case = {"id": key, "kind": kind, "file": f"{writer}.{suffix}", "open": {}, "predict": {},
                    "query": plan["query"] or plan["query_record"]}
            if kind == "workspace":
                saved = result["replay"][writer]
                case["run_id"] = saved["catalog"]["runs"][0]["run_id"]
                expected = {"stored": stored(saved)}
                del case["predict"], case["query"]
            else:
                replay = result["replay"]
                expected = {key: replay[key] for key in ("sample_ids", "target_names", "y_pred")}
                for field in ("class_names", "y_proba"):
                    if field in replay:
                        expected[field] = replay[field]
            if kind in ("workspace", "experiment"):
                expected["scores"] = scores(result["fit"])
            if not all(expected.values()):
                raise SystemExit(f"{key}: the writer returned empty values")
            prepare(work, case, reads / key)
            yield key, kind, expected

    case, fitted = classifier(root / "host")
    key = "python.host"
    prepare(root / "host", case | {"id": key}, reads / key)
    yield key, "host", fitted


def compare(host, kind, expected, seen):
    opened = seen["open"]
    if opened["status"] != "ok":
        return [opened["message"]]
    if kind == "workspace":
        actual = {"stored": stored(opened["value"]), "scores": scores(opened["value"])}
    else:
        replay = seen["predict"]
        if kind == "host" and host != "python":
            refused = replay["status"] == "refused" and "needs a `python` host" in replay["message"]
            return [] if refused else [f"expected a refusal without a Python host: {replay}"]
        if replay["status"] != "ok":
            return [replay["message"]]
        actual = replay["value"] if kind == "host" else replay["value"]["prediction"]
        if kind == "experiment":
            actual["scores"] = scores(opened["value"])
    return differences(expected, actual, 1e-12)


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
