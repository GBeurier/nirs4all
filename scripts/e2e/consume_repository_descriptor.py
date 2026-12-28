#!/usr/bin/env python3
"""Consume a repository-served pipeline through nirs4all-core bindings."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any


PIPELINE_ARTIFACT = "repository-pipeline.n4a.json"
RESOLUTION_ARTIFACT = "provider-resolution.json"
OUTPUT_ARTIFACT = "cross-language-consumption.json"
EXECUTION_TOLERANCE = 1e-10


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _stable_hash(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _load_python(pipeline_path: Path) -> dict[str, Any]:
    import nirs4all

    definition = _read_json(pipeline_path)
    plan = nirs4all.command("portable-pipeline-plan", {"definition_yaml": pipeline_path}, {"schema_version": 1})
    return {
        "surface": "bindings/python",
        "status": "passed",
        "name": plan["name"],
        "random_state": plan["root_seed"],
        "classes": [step.get("model", step)["class"] for step in definition["pipeline"]],
        "pipeline": definition,
    }


def _wasm(source: str | dict, dataset: dict | None = None) -> dict[str, Any]:
    modules = Path(os.environ["NODE_CLIENT"]).resolve() / "node_modules"
    code = """
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const core = await import(pathToFileURL(process.argv[1]));
const methods = await import(pathToFileURL(process.argv[2]));
core.use_wasm({ methods });
const { source, dataset } = JSON.parse(readFileSync(0, 'utf8'));
const definition = await core.load_pipeline_definition(source, { methods });
if (dataset === null) {
  console.log(JSON.stringify({
    surface: 'bindings/wasm', status: 'passed', node: process.version,
    name: definition.name, random_state: definition.random_state ?? null,
    classes: await core.portable_class_names(definition), pipeline: definition,
  }));
} else {
  const request = { schema_version: 1, definition };
  const { profile } = await core.command('portable-pipeline-plan', {}, request);
  const result = await core.command('portable-pipeline-run', {}, { ...request, profile, dataset });
  console.log(JSON.stringify({
    node: process.version, methods_version: methods.version(), result: JSON.parse(core.native_json(result)),
  }));
}
"""
    proc = subprocess.run(
        [os.getenv("NODE", "node"), "--input-type=module", "-e", code,
         modules / "nirs4all/src/index.js", modules / "@nirs4all/methods/dist/index.js"],
        input=json.dumps({"source": source, "dataset": dataset}, allow_nan=False),
        text=True,
        capture_output=True,
        timeout=60,
    )
    if proc.returncode:
        raise RuntimeError(proc.stderr.strip() or f"node exited with {proc.returncode}")
    return json.loads(proc.stdout)


def _load_javascript_wasm(pipeline_path: Path) -> dict[str, Any]:
    return _wasm(pipeline_path.read_text())


def _as_float_list(values: Any) -> list[float]:
    return [float(value) for value in list(values or [])]


def _as_int_list(values: Any) -> list[int]:
    return [int(value) for value in list(values or [])]


def _max_abs_diff(actual: list[Any], expected: list[Any]) -> float:
    if len(actual) != len(expected):
        raise AssertionError(f"length mismatch: {len(actual)} != {len(expected)}")
    return max((abs(float(a) - float(e)) for a, e in zip(actual, expected)), default=0.0)


def _variant_evidence(variant: dict[str, Any]) -> dict[str, Any]:
    predictions = _as_float_list(variant.get("predictions"))
    return {
        "n_components": int(variant["n_components"]),
        "rmse": float(variant["rmse"]),
        "prediction_count": len(predictions),
        "predictions": predictions,
    }


def _execution_evidence(surface: str, actual: dict[str, Any], extra: dict[str, Any] | None = None) -> dict[str, Any]:
    split = actual.get("split") or {}
    selected = _variant_evidence(actual["selected"])
    evidence = {
        "surface": surface,
        "status": "passed",
        "name": actual.get("name"),
        "rows": int(actual["rows"]),
        "cols": int(actual["cols"]),
        "split": {
            "kind": split.get("kind"),
            "train_count": len(split.get("trainIndices") or []),
            "test_count": len(split.get("testIndices") or []),
            "trainIndices": _as_int_list(split.get("trainIndices")),
            "testIndices": _as_int_list(split.get("testIndices")),
        },
        "preprocessing": actual.get("preprocessing") or [],
        "variants": [_variant_evidence(variant) for variant in list(actual.get("variants") or [])],
        "selected": selected,
        "target_count": len(actual.get("targets") or []),
        "targets": _as_float_list(actual.get("targets")),
    }
    if extra:
        evidence.update(extra)
    return evidence


def _run_python_execution(pipeline_path: Path, dataset: dict[str, Any]) -> dict[str, Any]:
    import nirs4all

    actual = nirs4all.command("portable-pipeline-run", {"methods_library": os.environ["N4M_LIBRARY_PATH"], "definition_yaml": pipeline_path},
                              {"schema_version": 1, "dataset": dataset})
    return _execution_evidence("bindings/python", actual)


def _run_javascript_wasm_execution(pipeline_path: Path, dataset: dict[str, Any]) -> dict[str, Any]:
    payload = _wasm(pipeline_path.read_text(), dataset)
    return _execution_evidence("bindings/wasm", payload["result"], {"node": payload["node"]})


def _preprocessing_contract(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compare the supported stateless operators' effective arguments.

    R spells out SNV defaults; Python/WASM encode them as an empty list.
    WASM also records an empty fitted state for stateless operations. Raw
    metadata remains in the runtime evidence; only these known encodings are
    translated here. Other operators retain their complete metadata.
    """
    contract = []
    for step in steps:
        kind = step.get("type")
        if kind not in {"StandardNormalVariate", "SavitzkyGolay"}:
            contract.append(step)
            continue
        if set(step) not in ({"type", "params"}, {"type", "params", "state"}):
            raise AssertionError(f"Unexpected stateless preprocessing metadata: {step}")
        if "state" in step and step["state"] != []:
            raise AssertionError(f"Stateless preprocessing must have empty fitted state: {step}")
        params = step["params"]
        if kind == "StandardNormalVariate":
            if params == []:
                params = {"ddof": 0, "with_mean": True, "with_std": True}
            elif not (
                isinstance(params, dict)
                and set(params) == {"ddof", "with_mean", "with_std"}
                and type(params["ddof"]) is int
                and params["ddof"] >= 0
                and type(params["with_mean"]) is bool
                and type(params["with_std"]) is bool
            ):
                raise AssertionError(f"Invalid SNV preprocessing metadata: {step}")
        contract.append({"type": kind, "params": params})
    return contract


def _strict_prediction_comparison(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    split_match = {
        "kind": left["split"].get("kind") == right["split"].get("kind"),
        "train_indices": left["split"].get("trainIndices") == right["split"].get("trainIndices"),
        "test_indices": left["split"].get("testIndices") == right["split"].get("testIndices"),
    }
    left_preprocessing = _preprocessing_contract(left["preprocessing"])
    right_preprocessing = _preprocessing_contract(right["preprocessing"])
    preprocessing_match = left_preprocessing == right_preprocessing
    selected_n_components_match = int(left["selected"]["n_components"]) == int(right["selected"]["n_components"])
    targets_abs_max = _max_abs_diff(left["targets"], right["targets"])

    left_variants = list(left.get("variants") or [])
    right_variants = list(right.get("variants") or [])
    if len(left_variants) != len(right_variants):
        raise AssertionError(f"execution variant count mismatch: {len(left_variants)} != {len(right_variants)}")

    prediction_abs_max = 0.0
    rmse_abs_max = 0.0
    variants = []
    for left_variant, right_variant in zip(left_variants, right_variants):
        n_components_match = int(left_variant["n_components"]) == int(right_variant["n_components"])
        prediction_abs = _max_abs_diff(left_variant["predictions"], right_variant["predictions"])
        rmse_abs = abs(float(left_variant["rmse"]) - float(right_variant["rmse"]))
        prediction_abs_max = max(prediction_abs_max, prediction_abs)
        rmse_abs_max = max(rmse_abs_max, rmse_abs)
        variants.append(
            {
                "n_components": int(left_variant["n_components"]),
                "n_components_match": n_components_match,
                "prediction_abs_max": prediction_abs,
                "rmse_abs": rmse_abs,
            }
        )

    passed = (
        all(split_match.values())
        and preprocessing_match
        and selected_n_components_match
        and targets_abs_max <= EXECUTION_TOLERANCE
        and prediction_abs_max <= EXECUTION_TOLERANCE
        and rmse_abs_max <= EXECUTION_TOLERANCE
        and all(item["n_components_match"] for item in variants)
    )
    return {
        "status": "passed" if passed else "failed",
        "surfaces": [left["surface"], right["surface"]],
        "tolerance": EXECUTION_TOLERANCE,
        "split_match": split_match,
        "preprocessing_match": preprocessing_match,
        "preprocessing_contract": {"left": left_preprocessing, "right": right_preprocessing},
        "selected_n_components_match": selected_n_components_match,
        "targets_abs_max": targets_abs_max,
        "prediction_abs_max": prediction_abs_max,
        "rmse_abs_max": rmse_abs_max,
        "variants": variants,
    }


def _execution_dataset_from_provider_resolution(resolution: dict[str, Any]) -> dict[str, Any]:
    dataset = ((resolution.get("dataset") or {}).get("execution_dataset") or {})
    if not isinstance(dataset, dict):
        raise AssertionError("provider resolution must include dataset.execution_dataset")
    required = ("X", "y", "rows", "cols")
    missing = [key for key in required if key not in dataset]
    if missing:
        raise AssertionError(f"provider execution dataset is missing required field(s): {', '.join(missing)}")
    rows = int(dataset["rows"])
    cols = int(dataset["cols"])
    if rows <= 0 or cols <= 0:
        raise AssertionError("provider execution dataset must have positive rows and cols")
    if len(dataset["X"]) != rows or len(dataset["y"]) != rows:
        raise AssertionError("provider execution dataset row counts do not match rows/y")
    if any(len(row) != cols for row in dataset["X"]):
        raise AssertionError("provider execution dataset feature rows do not match cols")
    expected_sha = (resolution.get("dataset") or {}).get("execution_dataset_sha256")
    actual_sha = _stable_hash(dataset)
    if expected_sha and expected_sha != actual_sha:
        raise AssertionError("provider execution dataset sha256 does not match resolution metadata")
    return dataset


def _runtime_execution(pipeline_path: Path, resolution: dict[str, Any]) -> dict[str, Any]:
    dataset = _execution_dataset_from_provider_resolution(resolution)
    runtime_results = []
    runtime_errors = []
    for surface, runner in (
        ("bindings/python", _run_python_execution),
        ("bindings/wasm", _run_javascript_wasm_execution),
    ):
        try:
            runtime_results.append(runner(pipeline_path, dataset))
        except Exception as exc:
            runtime_errors.append({"surface": surface, "reason": str(exc)})

    if runtime_errors:
        raise AssertionError(f"repository pipeline execution failed on required runtime surface(s): {runtime_errors}")

    python_result = next((result for result in runtime_results if result["surface"] == "bindings/python"), None)
    wasm_result = next((result for result in runtime_results if result["surface"] == "bindings/wasm"), None)
    if python_result is None or wasm_result is None:
        raise AssertionError("repository pipeline execution requires Python and JavaScript/WASM runtime evidence")

    comparisons = {
        "python_vs_wasm": _strict_prediction_comparison(python_result, wasm_result),
    }
    failures = {name: comparison for name, comparison in comparisons.items() if comparison["status"] != "passed"}
    if failures:
        raise AssertionError(f"Repository pipeline execution diverged across runtime surfaces: {failures}")

    return {
        "status": "passed",
        "dataset": {
            "kind": dataset.get("kind", "provider_materialized_dataset"),
            "rows": dataset["rows"],
            "cols": dataset["cols"],
            "target_count": len(dataset["y"]),
            "sha256": _stable_hash(dataset),
            "provider_resolution_sha256": (resolution.get("dataset") or {}).get("execution_dataset_sha256"),
            "source_csv_sha256": (resolution.get("dataset") or {}).get("execution_dataset_csv_sha256"),
            "io_package_summary_sha256": (resolution.get("dataset") or {}).get("io_package_summary_sha256"),
        },
        "runtime_results": runtime_results,
        "comparison": comparisons["python_vs_wasm"],
        "comparisons": comparisons,
    }


def consume(artifacts_dir: Path) -> dict[str, Any]:
    pipeline_path = artifacts_dir / PIPELINE_ARTIFACT
    resolution_path = artifacts_dir / RESOLUTION_ARTIFACT
    if not pipeline_path.is_file():
        raise FileNotFoundError(f"missing repository pipeline artifact: {pipeline_path}")
    if not resolution_path.is_file():
        raise FileNotFoundError(f"missing provider resolution artifact: {resolution_path}")

    resolution = _read_json(resolution_path)
    python = _load_python(pipeline_path)
    javascript_wasm = _load_javascript_wasm(pipeline_path)
    execution = _runtime_execution(pipeline_path, resolution)

    parity = {
        "classes_match": python["classes"] == javascript_wasm["classes"],
        "random_state_match": python["random_state"] == javascript_wasm["random_state"],
        "name_match": python["name"] == javascript_wasm["name"],
    }
    if not all(parity.values()):
        raise AssertionError(f"Python and JavaScript/WASM repository consumption diverged: {parity}")

    return {
        "schema_version": "n4a.e2e.repository-consumption/v1",
        "status": "passed",
        "pipeline_id": resolution["repository"]["pipeline_id"],
        "repository_index_count": resolution["repository"]["catalog_count"],
        "source_artifacts": {
            "provider_resolution": str(resolution_path),
            "repository_pipeline": str(pipeline_path),
        },
        "python": python,
        "javascript_wasm": javascript_wasm,
        "parity": parity,
        "execution": execution,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    artifacts_dir = args.artifacts_dir.expanduser().resolve()
    result = consume(artifacts_dir)
    _write_json(artifacts_dir / OUTPUT_ARTIFACT, result)
    print(json.dumps(result["parity"], ensure_ascii=True, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
