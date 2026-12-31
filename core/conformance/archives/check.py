"""Check that a host still reads the files written by an earlier release.

    python check.py plan <output-dir>
    python check.py judge <output-dir> <host>

`run_host.sh` calls both. `plan` copies the files of each `<version>/` folder
into `<output-dir>/archive.<version>.<case>/` with a plan for the launchers, so
that no host touches the committed files. `judge` compares the observation of a
host with `expected.json`, which the release wrote with its files, and expects
a clear refusal when a Python operator has no host. It uses the standard library only.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OPERATIONS = ("open", "predict", "retrain")
PATHS = ("file", "query", "data")


def cases() -> list[tuple[Path, dict]]:
    """Every case of every release, narrowed by the SCENARIOS patterns."""
    patterns = os.environ.get("SCENARIOS", "*").split()
    found = []
    for expected in sorted(HERE.glob("*/expected.json")):
        for case in json.loads(expected.read_text(encoding="utf-8"))["cases"]:
            case["id"] = f"archive.{expected.parent.name}.{case['name']}"
            if any(fnmatch.fnmatch(case["id"], pattern) for pattern in patterns):
                found.append((expected.parent, case))
    return found


def plan(folder: Path, case: dict, work: Path) -> None:
    """Copy the files of one case and write its plan."""
    shutil.rmtree(work / "files", ignore_errors=True)
    (work / "files").mkdir(parents=True)
    document = {"id": case["id"], "route": "archive", "kind": case["kind"], "recipe": None}
    document["operations"] = [name for name in OPERATIONS if name in case]
    document |= {name: case[name] for name in ("run_id", "needs") if name in case}
    for name in PATHS:
        if name in case:
            source, target = folder / case[name], work / "files" / Path(case[name]).name
            (shutil.copytree if source.is_dir() else shutil.copyfile)(source, target)
            document[name] = str(target)
    if case["kind"] == "canonical":
        document["sha256"] = hashlib.sha256(Path(document["file"]).read_bytes()).hexdigest()
    (work / "plan.json").write_text(json.dumps(document), encoding="utf-8")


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


def predictions(document) -> dict:
    """`{sample ID: {target: value}}` of the first block that holds each cell."""
    table: dict = {}
    for block in blocks(document):
        for sample, name, value in cells(block):
            table.setdefault(sample, {}).setdefault(name, value)
    return table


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


def inventory(expected: list, document, atol: float) -> list[str]:
    """Each recorded object against the closest object of the document."""
    objects = list(walk(document))
    return [line for wanted in expected for line in min((differences(wanted, item, atol) for item in objects), key=len, default=["no document"])]


def expected_refusal(host: str, kind: str, name: str) -> str | None:
    if kind == "host" and host != "python" and name != "open":
        return "needs a `python` host"
    return None


def judge_operation(name: str, expected: dict, observed: dict, refusal: str | None) -> list[str]:
    status, message = observed.get("status"), observed.get("message", "")
    if refusal is not None:
        if status != "refused":
            return [f"the host answered; expected the refusal {refusal!r}"]
        return [] if refusal in message else [f"unclear refusal: {message}"]
    if status != "ok":
        return [f"{status}: {message}"]
    value, atol = observed.get("value"), expected.get("atol", 0.0)
    failures = inventory(expected["inventory"], value, atol) if "inventory" in expected else []
    for reader in (predictions, stored, scores):
        recorded = expected.get(reader.__name__)
        if recorded:
            found = reader(value.get("prediction", value) if reader is predictions else value)
            # A container inspection reports members, not scores: the retrain result has them.
            if reader is not scores or found or name != "open":
                failures += differences(recorded, found, atol, reader.__name__)
    return failures


def judge(output: Path, host: str) -> int:
    failed = skipped = 0
    found = cases()
    for _, case in found:
        path = output / case["id"] / f"{host}.observation.json"
        observation = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"status": "no observation"}
        if observation["status"] == "skipped":
            skipped += 1
            print(f"{host} {case['id']}: SKIP: {observation['message']}")
            continue
        lines = [] if observation["status"] == "ok" else [f"{observation['status']}: {observation.get('message', '')}"]
        for name in OPERATIONS:
            if name in case and not lines:
                refusal = expected_refusal(host, case["kind"], name)
                observed = (observation.get("fit") or {}).get(name, {})
                lines = [f"{name}: {line}" for line in judge_operation(name, case[name], observed, refusal)]
        failed += bool(lines)
        for line in lines[:5]:
            print(f"{host} {case['id']}: {line}")
    print(f"{host}: {len(found)} saved files, {len(found) - failed - skipped} pass, {skipped} skipped, {failed} fail")
    return failed


def main(action: str, output: str, host: str = "") -> int:
    if action == "judge":
        return min(judge(Path(output), host), 1)
    if not any(HERE.glob("*/expected.json")):
        print(f"SKIP: no files of an earlier release in {HERE}; generate.py writes them", file=sys.stderr)
    for folder, case in cases():
        plan(folder, case, Path(output) / case["id"])
        print(case["id"])
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
