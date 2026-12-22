"""Exercise refusal and identity invariants through the same public Rust route."""

import argparse
import json
import subprocess
from copy import deepcopy
from pathlib import Path

from run import HERE, materialize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runner", type=Path)
    runner = parser.parse_args().runner
    cases = json.loads((HERE / "operands.json").read_text())

    def request(name):
        steps = next(c for c in cases if c[0]["method_id"].split(".")[-1] == name)
        return materialize(deepcopy(steps))[0]

    def check(name, record, reason=None):
        msg = {"schema_version": 1, "fixture": name, "request": record, "direct": []}
        cell = json.loads(
            subprocess.check_output([runner], input=json.dumps(msg), text=True)
        )["n4a"]
        if reason is None:
            if cell["status"] != "pass":
                raise AssertionError((name, cell["reason"]))
        elif cell["status"] != "fail" or reason not in cell["reason"]:
            raise AssertionError((name, cell.get("reason", "unexpected success")))
        print(name, cell.get("reason", "accepted"))
        return cell.get("output")

    case = request("weighted_pls")
    ids = case["dataset"]["dataset"]["sample_ids"]
    case["pipeline"]["steps"][0]["params"]["unsafe_flags"] = [
        "allow_training_rows_in_artifact"
    ]
    check("retention permission in params", case, "unsafe_flags")
    case = request("kernel")
    del case["pipeline"]["steps"][0]["allow_training_rows_in_artifact"]
    check("missing retention permission", case, "retains training rows")
    case = request("axis_unit_conversion")
    case["pipeline"]["steps"][0]["fit_inputs"]["axis"]["unit"] = "cm-1"
    check("incompatible axis", case, "incompatible axis unit")
    case = request("interval_select")
    partition_ids = case["dataset"]["dataset"]["sample_ids"]
    case["pipeline"]["steps"][0]["fit_inputs"]["fold_ids"] = {
        "folds": {"3": partition_ids[::2], "7": partition_ids[1::2]}
    }
    case["operands"]["metadata"].pop("inner", None)
    check("restricted outer split", case, "restricted partition lost an internal fold")
    case = request("di_pls")
    case["operands"]["domains"]["reference"]["origins"] = {"ref07": ids[7]}
    check("reference shares origin", case, "overlapping reference domain")
    case["dataset"]["dataset"]["partitions"]["values"][7] = "test"
    check("reference shares retained origin", case, "overlapping reference domain")
    case = request("ds")
    rows = case["operands"]["domains"]["standards"]["rows"]
    del rows[ids[7]]
    check("missing paired sample", case, "missing requested operand")
    case = request("ds")
    expected = check("paired standards", case)
    domain = case["operands"]["domains"]["standards"]
    domain["feature_ids"] = domain["feature_ids"][::-1]
    for row in domain["rows"].values():
        row.reverse()
    if check("reversed paired features", case) != expected:
        raise AssertionError("feature identity changed predictions")
    case = request("bagging_pls")
    draws = case["pipeline"]["steps"][0]["fit_inputs"]["draws"]
    draws[1]["sample_ids"].reverse()
    check("wrong draw order", case, "missing draws for ordered fit scope")
    draws[1]["sample_ids"].reverse()
    draws.append(draws[1])
    check("ambiguous draws", case, "ambiguous recorded draws")
    case = request("weighted_pls")
    case["dataset"]["origin_ids"] = [ids[i // 2 * 2] for i in range(len(ids))]
    case["dataset"]["fold_ids"] = [f"fold{i % 2}" for i in range(len(ids))]
    check("split repetitions", case, "origin")
    case["dataset"]["fold_ids"] = [f"fold{i // 2 % 2}" for i in range(len(ids))]
    check("intact repetitions", case)
    case = request("weighted_pls")
    data = case["dataset"]["dataset"]
    data["partitions"]["values"][-2:] = ["test", "test"]
    before = check("retained test", case)
    data["sources"][0]["array"]["values"][-1][1] += 1024
    data["y"]["values"][-1] += 1000
    after = check("changed retained test", case)
    if before != after or set(ids[-2:]).intersection(before[0]["sample_ids"]):
        raise AssertionError("retained rows affected training predictions")
    case = request("epo")
    groups = [f"g{i // 4}" for i in range(len(ids))]
    case["dataset"]["dataset"]["groups"] = {
        "dtype": "<U2",
        "shape": [len(ids)],
        "values": groups,
    }
    case["dataset"]["fold_ids"] = [f"fold{i // 4 % 2}" for i in range(len(ids))]
    step = case["pipeline"]["steps"][0]
    step["params"] = {"differences": "groups"}
    step["fit_inputs"] = {"groups": {"relations": True}}
    relations = check("relation groups", case)
    step["fit_inputs"] = {"groups": {"metadata": "group"}}
    case["operands"] = {"metadata": {"group": {ids[i]: i // 4 for i in range(len(ids))}}}
    if check("explicit groups", case) != relations:
        raise AssertionError("group codes disagree with relation identities")


if __name__ == "__main__":
    main()
