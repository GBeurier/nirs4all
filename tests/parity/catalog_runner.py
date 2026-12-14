#!/usr/bin/env python3
"""Python host for the Core catalog runner protocol v1."""

from __future__ import annotations

import ctypes
import json
import math
import os
import subprocess
import sys
import time
from functools import cache
from pathlib import Path
from typing import Any
from unittest.mock import patch

import n4m
import numpy as np
from n4m import roles
from nirs4all_core import N4mRolePipeline, methods

import nirs4all
from nirs4all.api.catalog import analyze
from nirs4all.pipeline import PipelineRunner
from nirs4all.pipeline.dagml import in_process_runner, node_runner


def _number(value: float) -> float | str:
    if math.isnan(value):
        return "NaN"
    return value if math.isfinite(value) else "Infinity" if value > 0 else "-Infinity"


def _entry(name: str, value: Any) -> dict[str, Any]:
    if isinstance(value, float):
        return {"name": name, "kind": "scalar", "value": _number(value)}
    if not isinstance(value, np.ndarray):
        return {"name": name, "kind": "string_vector", "values": list(value)}
    if value.ndim == 2:
        rows, cols = value.shape
        return {"name": name, "kind": "double_matrix", "rows": rows, "cols": cols, "values": [[_number(x) for x in row] for row in value.tolist()]}
    kind = {np.dtype("int32"): "int_vector", np.dtype("int64"): "int64_vector"}[value.dtype]
    return {"name": name, "kind": kind, "values": [x if abs(x) < 2**53 else str(x) for x in value.tolist()]}


@cache
def _defaults() -> dict[str, dict[str, Any]]:
    """Use loaded catalog defaults even when a generated constructor has drifted."""
    return {entry["method_id"]: {p["name"]: p["default"] for p in entry["params"] if p["default"] is not None} for entry in roles.manifest()["methods"]}


def direct(case: dict[str, Any], fit: dict[str, Any]) -> Any:
    """Apply the direct Python binding to the independent arguments supplied by Core."""
    ids, samples = fit["train_ids"], fit["sample_ids"]
    x, probe = fit["x"], fit["probe"]
    operands = {k: v for k, v in fit.items() if k not in {"train_ids", "sample_ids", "x", "probe", "y", "first_uses_y"}}
    if "target_domain" in operands:
        operands["X_target"] = operands.pop("target_domain")
    steps = case["pipeline"]["steps"]
    for index, step in enumerate(steps):
        role = step["role"]
        params = {**_defaults()[step["method_id"]], **step["params"]}
        if role == "augmenter" and fit["first_uses_y"]:
            params["return_lineage"] = True
        op = roles.method_class(step["method_id"])(**params)
        y = np.asarray(fit["y"]).reshape(len(x), -1) if index or fit["first_uses_y"] or role == "classifier" else None
        if role == "procedure":
            return {"sample_ids": ids, "outputs": [_entry(k, v) for k, v in op.run(x, y, **operands).items()]}
        if role == "splitter":
            return [{"train_sample_ids": [ids[i] for i in train], "validation_sample_ids": [ids[i] for i in test]} for train, test in op.split(x, y, **operands)]
        if role == "augmenter":
            result = op.run(x, y, **operands)
            mixing = None
            if y is not None:
                mixing = [{"partner": ids[i], "primary_weight": float(w)} for i, w in zip(result["partner_indices"], result["primary_weights"].flat, strict=True)]
            generated = json.loads(methods.generated_sample_ids_json("transform:0", json.dumps(ids), json.dumps(mixing)))
            return {"values": result["X"].tolist(), "targets": result.get("Y", np.asarray(fit["y"]).reshape(-1, 1)).tolist(), "parents": ids, "mixing": mixing, "generated_ids": generated}
        op.fit(x, y, **operands)
        operands = {}
        if role == "sample_filter":
            return {"keep": op.get_mask(x, y).tolist(), "sample_ids": ids}
        if role in ("selector", "transformer"):
            x, probe = op.transform(x), op.transform(probe)
            if index + 1 == len(steps):
                block = {"sample_ids": ids, "values": x.tolist(), "validation": {"sample_ids": samples, "values": probe.tolist()}}
                if role == "selector":
                    block["feature_ids"] = [f"f{i}" for i in op.selected_indices_]
                return block
        else:
            prediction = {"sample_ids": samples, "values": op.predict(probe).reshape(len(samples), -1).tolist()}
            if role == "classifier" and "prediction_names" in case:
                prediction.update(classes=op.classes_.tolist(), probabilities=op.predict_proba(probe).tolist())
            return prediction
    raise ValueError("empty fixture")


def sdk(case: dict[str, Any], replay: bool) -> Any:
    if "operation" in case:
        (result,) = analyze(case["source"], case["operation"])["procedure_results"]
        return [{"sample_ids": result["sample_ids"], "outputs": result["outputs"]}]
    if replay:
        with nirs4all.session(pipeline=case["pipeline"], engine="native") as session:
            fitted = session.run(**{k: v for k, v in case.items() if k != "pipeline"})
    else:
        fitted = nirs4all.run(engine="native", **case)
    if fitted.execution_lane != "native_methods":
        raise AssertionError("unexpected execution lane")
    record = fitted.record
    data = case["dataset"]["dataset"]
    x = data["sources"][0]["array"]["values"]
    if "blocks" in record:
        blocks = record["blocks"]
        if not blocks:
            return record["split"]["fold_set"]["folds"]
        if "prediction_names" not in case:
            return blocks
        blocks = [blocks[-1], *blocks[:-1]]
        if replay:
            model = N4mRolePipeline.from_json(json.dumps(blocks[0]["fitted"]))
            if model.predict(x).reshape(len(x), -1).tolist() != blocks[0]["values"]:
                raise AssertionError("operation replay mismatch")
            if "probabilities" in blocks[1]:
                blocks[0].update(classes=model.pipeline.classes_.tolist(), probabilities=model.pipeline.predict_proba(x).tolist())
        for block in blocks:
            if block.pop("prediction_names") != case["prediction_names"]:
                raise AssertionError("prediction order changed")
            for key in ("phase", "fold_id", "fitted"):
                block.pop(key, None)
        return blocks
    outcome = record["training_outcome"]
    final = outcome["outputs"][0]["predictions"][0]
    if final["target_names"] != data["target_names"] or final["partition"] != "final":
        raise AssertionError("incorrect refit partition or target order")
    if replay:
        cold = fitted.predict(x, sample_ids=data["sample_ids"])["outputs"][0]["predictions"][0]
        if any(cold[key] != final[key] for key in ("values", "target_names", "sample_ids")):
            raise AssertionError("cold replay mismatch")
    oof = outcome["oof_averages"][0]["predictions"]
    return [{"sample_ids": final["sample_ids"], "values": final["values"]}, {"sample_ids": [u["id"] for u in oof["unit_ids"]], "values": oof["values"]}]


def cell(operation: Any) -> dict[str, Any]:
    start = time.perf_counter_ns()
    try:
        result = {"status": "pass", "output": operation()}
    except Exception as error:
        result = {"status": "fail", "reason": f"{type(error).__name__}: {error}"}
    return dict(result, elapsed_ns=time.perf_counter_ns() - start)


def invoke(message: dict[str, Any]) -> dict[str, Any]:
    if message["schema_version"] != 1:
        raise ValueError("unsupported catalog fixture version")
    case = message["request"]
    return {"schema_version": 1, "fixture": message["fixture"], "cli": cell(lambda: [direct(case, fit) for fit in message["direct"]]), "n4a": cell(lambda: sdk(case, message.get("replay", False)))}


def forbidden(*args: Any, **kwargs: Any) -> None:
    raise AssertionError("unexpected Python execution on a pure Methods graph")


def manifest() -> dict[str, Any]:
    if not Path(n4m.lib._name).samefile(os.environ["NIRS4ALL_METHODS_LIB"]):
        raise AssertionError("direct and SDK bindings must use the same Methods library")
    revision = ctypes.c_char_p(n4m.lib.n4m_get_git_revision()).value
    return dict(roles.manifest(), build={"version": n4m.version(), "revision": revision.decode(), "info": n4m.build_info(), "linkage": "dynamic"})


def suite(driver: Path, crosswalk: Path, output: Path) -> int:
    """Use Core's fixtures and comparator in process to amortize SDK imports.

    Usage: catalog_runner.py --suite CORE/tests/parity/catalog/run.py CROSSWALK OUTPUT
    """
    import importlib.util
    from contextlib import redirect_stdout
    from io import StringIO

    sys.path.insert(0, str(driver.resolve().parent))
    spec = importlib.util.spec_from_file_location("core_catalog", driver)
    if spec is None or spec.loader is None:
        raise ImportError(str(driver))
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    script = Path(__file__).resolve()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=script.parent, text=True).strip()

    def dispatch(_runner: Path, message: dict[str, Any]) -> dict[str, Any]:
        reply = invoke(message)
        if reply["fixture"] != message["fixture"] or reply["schema_version"] != 1:
            raise ValueError("catalog response identity mismatch")
        return reply

    with patch.object(harness, "invoke", dispatch), patch.object(sys, "argv", [str(driver), str(crosswalk), str(script), str(output), "--generic"]), redirect_stdout(StringIO()):
        code = int(harness.main())

    # Core's v1 writer labels every host as Rust. Preserve all comparisons
    # and correct only host provenance and the inventory column heading.
    def provenance(row: dict[str, Any]) -> dict[str, Any]:
        row.update(sdk="python", sdk_revision=revision, python=sys.version.split()[0])
        for key in ("parity", "cli", "n4a"):
            field = row.get(key, {})
            if field.get("status") == "pending":
                field["reason"] = "outside the generic role batch"
        return row

    for name in ("index", "conditional", "paired"):
        path = output / f"{name}.json"
        path.write_text(json.dumps(provenance(json.loads(path.read_text())), indent=2, allow_nan=False) + "\n")
    records = output / "records.jsonl"
    records.write_text("".join(json.dumps(provenance(json.loads(line)), allow_nan=False) + "\n" for line in records.read_text().splitlines()))
    inventory = output / "inventory.tsv"
    inventory.write_text(inventory.read_text().replace("rust_parity", "python_parity", 1))
    print((output / "index.json").read_text())
    return code


if __name__ == "__main__":
    if "--manifest" in sys.argv:
        print(json.dumps(manifest()))
    else:
        with patch.object(PipelineRunner, "__init__", forbidden), patch.object(node_runner, "run_node", forbidden), patch.object(in_process_runner, "run_node", forbidden):
            if sys.argv[1:2] == ["--suite"]:
                raise SystemExit(suite(*map(Path, sys.argv[2:])))
            print(json.dumps(invoke(json.load(sys.stdin)), allow_nan=False))
