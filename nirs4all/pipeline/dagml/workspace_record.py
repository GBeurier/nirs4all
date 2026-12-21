"""Python authoring context paired with a verified DAG experiment in Core."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from nirs4all.api.result import RunResult
from nirs4all.pipeline.config.component_serialization import serialize_component

PROFILE = "nirs4all.python.run.v1"


def describe_run(
    result: RunResult, pipeline: Any, dataset: Any, *, name: str, project: str | None,
    report_naming: str, parent_run_id: str | None, random_state: int | None,
) -> dict[str, Any]:
    """Keep authored steps and the original evaluation scope without embedding samples."""
    data = result.predictions
    metadata, = result.per_dataset.values()
    return {
        "name": name, "project": project, "parent_run_id": parent_run_id,
        "created_at": datetime.now(UTC).isoformat(),
        "config": {"engine": result.execution_engine, "pipeline": serialize_component(pipeline),
                   "report_naming": report_naming, "random_state": random_state},
        "dataset": {"name": dataset.name, "hash": dataset.content_hash(),
                    "repetition": data.repetition_column, "aggregate": data.aggregate_column,
                    "aggregate_method": data.aggregate_method, "aggregate_exclude_outliers": data.aggregate_exclude_outliers},
        "provenance": {key: metadata[key] for key in (
            "execution_profile", "evaluation", "execution_lane", "refit_enabled", "fold_file_holdout", "output_role",
            "relation_replay_manifest", "relation_materialization_manifest", "retrain_lineage", "tuning_profile",
        ) if key in metadata},
    }


def _output_chain(
    row: dict[str, Any], source: dict[str, Any], primary: dict[str, Any],
    entry: dict[str, Any], run_id: str, fitted: dict[str, Any],
) -> dict[str, Any]:
    """A chain names one exact DAG output. CV and REFIT share its identity."""
    from .node_runner import _artifact_id

    variant = source["variant_id"]
    producer = primary["producer_node"]
    refit = entry["host_refit"]
    retained = bool(refit and variant == entry["winner_variant_id"] and producer == refit["requirement"]["node"])
    model_class = row.get("model_classname", "")
    preprocessing = row.get("preprocessings", "")
    estimator = fitted.get(_artifact_id(producer, variant))
    if estimator is not None:
        steps = getattr(estimator, "steps", None)
        operator = type(steps[-1][1] if steps else estimator)
        model_class = f"{operator.__module__}.{operator.__qualname__}"
        if steps:
            preprocessing = ">".join(type(step).__name__ for _, step in steps[:-1])
    return {
        "chain_id": run_id if retained else str(uuid4()), "pipeline_id": str(uuid4()),
        "variant_id": variant, "producer_node": producer, "producer_port": primary["producer_port"],
        "config_name": source["config_name"], "model_class": model_class, "preprocessings": preprocessing,
        "model_name": row["model_name"], "model_step_idx": row["step_idx"],
        **{field: row[field] for field in ("best_params", "branch_id", "branch_name", "branch_path", "target_processing") if row.get(field) is not None},
        **{field: source[field] for field in ("target_domain_context",) if field in source},
        "predictions": [],
    }


def _record_group_labels(
    labels: dict[str, dict[str, Any]], row: dict[str, Any], dataset: dict[str, Any],
) -> None:
    """Keep one label per physical observation across all fold and terminal blocks."""
    from nirs4all.data.predictions import Predictions

    identities = row["metadata"].get("physical_sample_id")
    if not identities:
        return
    for column in dict.fromkeys((dataset["repetition"], dataset["aggregate"])):
        if not isinstance(column, str) or column == "y":
            continue
        values = Predictions._grouping_metadata(row, column).get(column)
        if values is None:
            raise ValueError(f"Missing observation grouping column {column!r}")
        table = labels.setdefault(column, {})
        for key, value in zip(identities, values, strict=True):
            if table.setdefault(key, value) != value:
                raise ValueError(f"Conflicting {column!r} labels for observation {key!r}")


def run_companion(
    result: RunResult, header: dict[str, Any], run_id: str, entry: dict[str, Any],
    *, parent: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Pair SDK presentation IDs with native scopes, never with row offsets."""
    outputs: dict[tuple[str, str, str | None], dict[str, Any]] = {}
    observations: dict[str, dict[str, Any]] = {}
    presentations: dict[str, dict[str, Any]] = {}
    fitted = {item["artifact_id"]: item["estimator"] for item in result._dagml_refit_artifacts}
    for row in result.predictions._buffer:
        evidence = row["result_metadata"].get("aggregate_evidence")
        if evidence is not None:
            base = presentations.get(evidence["source_prediction_id"])
            if (not base or "aggregate_view" in base or evidence["selection_score"] is not False
                    or row["fold_id"] != base["fold_id"] + "_agg" or row["partition"] != base["partition"]
                    or evidence["column"] != header["dataset"]["aggregate"]):
                raise ValueError("An aggregate view must name one matching source measurement")
            base["aggregate_view"] = {key: row[key] for key in ("id", "created_at", "scores", "n_samples")}
            continue
        _record_group_labels(observations, row, header["dataset"])
        source = row["result_metadata"]["dagml_projection"]
        role = row["partition"]
        if row.get("refit_context") == "full_train" and role == "val":
            role = "test"
        primary = source["score_provenance"][role]
        key = (source["variant_id"], primary["producer_node"], primary["producer_port"])
        if key not in outputs:
            outputs[key] = _output_chain(row, source, primary, entry, run_id, fitted)
        chain = outputs[key]
        chain["predictions"].append({
            "prediction_id": row["id"], "partition": row["partition"], "fold_id": str(row["fold_id"]),
            "native_partition": role, "created_at": row["created_at"], "step_idx": row["step_idx"],
            "projection": {key: source[key] for key in ("schema", "producer_node", "role", "unavailable_partitions",
                                                       "target_domains", "target_domain_context") if key in source},
            "aggregations": {role: link["aggregation"] for role, link in source["score_provenance"].items() if "aggregation" in link},
        })
        presentations[row["id"]] = chain["predictions"][-1]
    chains = list(outputs.values())
    if entry["host_refit"] and sum(chain["chain_id"] == run_id for chain in chains) != 1:
        raise ValueError("A retained workspace REFIT must identify exactly one SDK output")
    if observations:
        header["observation_groups"] = observations
    text = json.dumps({**header, "chains": chains}, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return {
        "profile": PROFILE, "record_id": run_id, "payload_json": text, "fingerprint": hashlib.sha256(text.encode()).hexdigest(),
        "references": [{"kind": "run", "run_id": run_id, "sha256": entry["sha256"]}, *([parent] if parent else [])],
    }, chains
