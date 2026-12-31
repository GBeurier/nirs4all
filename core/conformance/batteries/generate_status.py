"""Write hosts/python-status.tsv: one line per battery case, from a junit report.

    pytest tests/batteries --junitxml=junit.xml          # in the nirs4all repository
    python generate_status.py <nirs4all repository> junit.xml [later partial reports ...]
"""

import collections
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).parent


def outcomes(report: str) -> dict[str, tuple[str, str]]:
    found = {}
    for test in ET.parse(report).getroot().iter("testcase"):
        skipped = test.find("skipped")
        if test.find("failure") is not None or test.find("error") is not None:
            found[test.get("name")] = "failed", ""
        elif skipped is None:
            found[test.get("name")] = "passed", ""
        else:
            kind = "xfailed" if "xfail" in (skipped.get("type") or "") else "skipped"
            found[test.get("name")] = kind, skipped.get("message") or ""
    return found


def status(outcome: tuple[str, str], direct: dict | None, refusal: dict | None, defect: str | None, tolerance: dict | None) -> tuple[str, str]:
    if outcome[0] in ("failed", "skipped"):
        return outcome
    if direct and direct["outcome"] == "refused":
        return "refused by Methods", f"{direct['status']}: {direct['detail']}"
    if refusal:
        return "defect" if refusal["kind"] == "defect" else "refused by the SDK", f"{refusal['message']} | {refusal['reason']}"
    if defect:
        return "equal, but defect", defect
    if tolerance:
        return "equal within tolerance", f"atol {tolerance['atol']}, rtol {tolerance['rtol']}: {tolerance['reason']}"
    return "equal", ""


def main(repository: str, *reports: str) -> None:
    ran = {test: outcome for report in reports for test, outcome in outcomes(report).items()}
    nodes = json.loads((HERE / "nodes.v0.json").read_text())["nodes"]
    host = json.loads((HERE / "hosts/python.json").read_text())
    third = json.loads((Path(repository) / "tests/batteries/third_party.json").read_text())
    rows = []
    for node in nodes:
        for case in node["cases"]:
            name, role = case["id"], case["role"]
            tests = {"": f"test_{role}[{name}]"}
            if role == "multi_source":
                tests = {f"@{form}": next(t for t in (f"test_{role}[{name}-{form}]", f"test_{role}[{form}-{name}]") if t in ran) for form in ("sources", "blocks")}
            elif f"test_augmenter_batch[{name}]" in ran:
                tests["@batch"] = f"test_augmenter_batch[{name}]"
            for form, test in tests.items():
                tolerance = host["tolerances"].get(name + form) or host["tolerances"].get(f"role:{role}")
                rows.append(("methods", name + form, role, *status(ran[test], case["direct"], host["refusals"].get(name + form), host["defects"].get(name + form), tolerance)))
    for test, outcome in ran.items():
        match = re.fullmatch(r"test_sklearn_(\w+)\[(\w+?)(?:-(\w+))?\]", test)
        if match:
            role, name, fixture = match.groups()
            entry = third["scikit-learn"][role]["nodes"].get(name, {})
            rows.append(("scikit-learn", name + (f".{fixture}" if fixture else ""), role, *status(outcome, None, entry.get("refusal"), None, entry.get("tolerance"))))
    for role, section in third["scikit-learn"].items():
        rows += [("scikit-learn", name, role, "not applicable", reason) for name, reason in section["not_applicable"].items()]
    for name, entry in third["libraries"].items():
        rows.append((entry["module"], name, entry["role"], *status(ran[f"test_library[{name}]"], None, None, None, None)))
    for role, fixture in (("regressor", "regression"), ("classifier", "classification_binary"), ("classifier", "classification_multiclass")):
        rows.append(("autogluon", f"TabularPredictor.{fixture}", role, *status(ran[f"test_autogluon[{role}-{fixture}]"], None, None, None, None)))
    torch = {"atol": 0, "rtol": 1e-5, "reason": "float32 sums over a shuffled batch"}
    rows.append(("torch", "sequential module", "regressor", *status(ran["test_torch_module"], None, None, None, torch)))
    rows.sort(key=lambda row: (row[0] != "methods", row[0], row[2], row[1]))
    lines = ["library\tcase\trole\tstatus\tdetail", *("\t".join(re.sub(r"\s+", " ", cell) for cell in row) for row in rows)]
    (HERE / "hosts/python-status.tsv").write_text("\n".join(lines) + "\n")
    for (library, state), count in sorted(collections.Counter(("methods" if row[0] == "methods" else "third party", row[3]) for row in rows).items()):
        print(f"{library}: {count} {state}")


if __name__ == "__main__":
    main(*sys.argv[1:])
