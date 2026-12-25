"""Python authoring context paired with a verified DAG experiment in Core."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import UTC, date, datetime
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import numpy as np
from sklearn.pipeline import Pipeline

from nirs4all.api.result import RunResult
from nirs4all.pipeline.config.component_serialization import serialize_component
from nirs4all.pipeline.config.stored_recipes import write_defaults
from nirs4all.pipeline.random_state import run_seed
from nirs4all.utils.transform_output import SpectralTransform
from nirs4all.workspace._project import PROFILE

if TYPE_CHECKING:
    from .tuning_contracts import TuningResult


def measurement_partition(row: dict[str, Any]) -> str:
    """Resolve the SDK's full-train validation alias to its only native measurement."""
    role: str = row["partition"]
    return "test" if role == "val" and row.get("refit_context") == "full_train" else role


def _observed_labels(dataset: Any, partition: str) -> tuple[np.ndarray, np.ndarray]:
    """Keep the original-to-encoded mapping of observed rows in one physical partition."""
    from .target_missing import missing_target_rows

    raw = np.asarray(dataset.y({"partition": partition, "y": "raw"}, include_augmented=False))
    numeric = np.asarray(dataset.y({"partition": partition}, include_augmented=False))
    observed = ~missing_target_rows(raw)
    return raw[observed], numeric[observed]


def _class_names(raw: np.ndarray) -> np.ndarray:
    if raw.dtype.kind == "M" or raw.dtype.kind == "O" and all(isinstance(value, date) for value in raw.flat):
        return raw.astype(str).astype(object)  # The workspace keeps dates as ISO text, which has the same order.
    # File readers can deliver nominal integer codes in a floating matrix.
    if raw.dtype.kind != "f":
        return raw
    if (not np.isfinite(raw).all() or (raw < -(1 << 63)).any()
            or (raw >= 1 << 63).any() or not np.array_equal(raw, np.trunc(raw))):
        raise ValueError("A fixed numeric classification axis requires exact signed int64 labels")
    return raw.astype(np.int64)


def _held_out_labels(dataset: Any, vocabulary: dict[str, Any]) -> list[str]:
    """Decode test-only truth IDs without extending the fitted class vocabulary."""
    from .methods_classification import _typed_labels

    raw, numeric = _observed_labels(dataset, "test")
    if not len(raw):
        return []
    names = _typed_labels(_class_names(raw))
    learned = vocabulary["label_names"]
    mapping = dict(enumerate(learned))
    for label, code in zip(names, numeric.ravel(), strict=True):
        if (type(label) is not type(learned[0]) or not np.isfinite(code) or code < 0 or int(code) != code
                or mapping.setdefault(int(code), label) != label):
            raise ValueError("Test labels have an ambiguous class ID mapping")
    if set(mapping) != set(range(len(mapping))) or len(set(mapping.values())) != len(mapping):
        raise ValueError("Test-only class IDs must extend the training vocabulary without gaps or aliases")
    return [str(mapping[index]) for index in range(len(learned), len(mapping))]


def _operator_name(value: Any) -> str:
    """Name an authored feature operator without importing its implementation."""
    if isinstance(value, dict):
        return _operator_name(value.get("class", value.get("preprocessing", value.get("feature_augmentation"))))
    if isinstance(value, list):
        return "+".join(filter(None, map(_operator_name, value)))
    if isinstance(value, str):
        return value.rsplit(".", 1)[-1]
    return getattr(value, "__name__", type(value).__name__) if value is not None else ""


def _model_reference(step: Any) -> str:
    """Keep the original operator path for reports that retain no fitted object."""
    if isinstance(step, dict):
        step = step.get("model", step.get("residual", step))
    if isinstance(step, dict):
        step = step.get("class")
    if step is None or isinstance(step, list):
        return ""
    if isinstance(step, str):
        return step
    operator = step if isinstance(step, type) else type(step)
    return f"{operator.__module__}.{operator.__qualname__}"


def annotate_recipe(result: RunResult, pipeline: Any, recipes: dict[str, list[Any]], model_step: int | None) -> None:
    """Attach the one-based authored location and the selected feature steps to each output."""
    from .public_normalization import _is_bare_transform, normalize_model_steps
    from .sequential_models import _is_model_checkpoint

    if not isinstance(pipeline, list):
        return
    steps = normalize_model_steps(pipeline)
    positions = [pos for pos, step in enumerate(steps) if _is_model_checkpoint(step)]
    if len(positions) != 1 or len(steps) != len(pipeline):
        return
    position = positions[0]
    location = model_step if model_step is not None else position + 1
    features = [
        i for i, step in enumerate(steps[:position])
        if _is_bare_transform(step) or isinstance(step, dict) and {"preprocessing", "feature_augmentation", "_or_"} & step.keys()
    ]
    labels: dict[str, tuple[str, str]] = {}
    for row in result.predictions.iter_entries():
        projection = row["result_metadata"]["dagml_projection"]
        row["step_idx"] = projection["model_step_idx"] = location
        label = projection["config_name"]
        concrete = recipes.get(label) if recipes else steps
        if concrete is not None and len(concrete) == len(steps):
            if label not in labels:
                names = ">".join(filter(None, (_operator_name(concrete[i]) for i in features)))
                labels[label] = names, _model_reference(concrete[position])
            names, reference = labels[label]
            if names:
                row["preprocessings"] = projection["preprocessings"] = names
            if reference:
                row["model_classname"] = projection["model_classname"] = reference


def _target_bins(data: Any) -> list[int]:
    """The bin numbers, when a classifier learned continuous targets cut into bins and gave probabilities."""
    axes = {tuple(labels) for row in data._buffer
            if (labels := row["result_metadata"].get("dagml_projection", {}).get("class_labels")) is not None}
    return [int(label) for label in axes.pop()] if len(axes) == 1 else []


def describe_run(
    result: RunResult, pipeline: Any, dataset: Any, *, name: str, project: str | None, started_at: datetime,
    report_naming: str, parent_run_id: str | None, random_state: int | None, tuning: TuningResult | None = None,
    resolved_recipes: dict[str, list[Any]] | None = None, generator_choices: dict[str, list[dict[str, Any]]] | None = None,
    failed_variants: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Keep authored steps and the original evaluation scope without embedding samples."""
    from .operator_parameters import encode_constructor_value

    data = result.predictions
    metadata, = result.per_dataset.values()
    provenance = {key: metadata[key] for key in (
        "execution_profile", "evaluation", "execution_lane", "refit_enabled", "fold_file_holdout", "output_role", "validation_source", "refit_scope",
        "relation_replay_manifest", "relation_materialization_manifest", "retrain_lineage", "tuning_profile", "target_missing",
    ) if key in metadata}
    score = result.cv_best_score
    provenance["cv_best_score"] = score if math.isfinite(score) else None
    if tuning is not None:
        provenance["tuning"] = tuning.to_dict()
    extra: dict[str, Any] = {}
    if not dataset.is_classification:
        if bins := _target_bins(data):
            extra["class_vocabulary"] = {"schema_version": 1, "class_labels": bins, "label_names": bins}
    elif any(row["task_type"] == "classification" for row in data._buffer):
        from .methods_classification import BINARY_TARGETS_PROFILE, classification_vocabulary, encode_labels
        raw, numeric = _observed_labels(dataset, "train")
        if raw.dtype.kind == "f":
            provenance["class_label_source_dtype"] = raw.dtype.name
        if raw.ndim == 2 and raw.shape[1] > 1:
            # The indicator alphabet is fixed by the recipe, independently of observed classes. Other columns have no common alphabet.
            if any(report.get("metric_profile") == BINARY_TARGETS_PROFILE for report in (result._dagml_score_set or {}).get("reports", ())):
                extra["class_vocabulary"] = {"schema_version": 1, "class_labels": [0, 1], "label_names": [0, 1]}
        else:
            raw = _class_names(raw)
            vocabulary = classification_vocabulary(raw, list(range(len(raw))))
            if not np.array_equal(encode_labels(raw, vocabulary).ravel(), numeric.ravel()):
                raise ValueError("Training labels do not match the fixed classification vocabulary")
            extra["class_vocabulary"] = vocabulary
            if any(row["partition"] == "test" and row["task_type"] == "classification" for row in data._buffer):
                extra["held_out_label_names"] = _held_out_labels(dataset, vocabulary)
    if any(report.get("grouping_key") is not None for report in (result._dagml_score_set or {}).get("reports", ())):
        from .experimental_units import unit_policy

        cohort = dataset.cohort
        extra["independent_units"] = {
            "policy": unit_policy(cohort.task_type),
            "unit_by_sample": dict(zip(cohort.sample_ids, cohort.independent_unit_ids, strict=True)),
        }
    if failed_variants:
        extra["failed_variants"] = [{"pipeline_id": str(uuid4()), **row} for row in failed_variants]
    return {
        **extra,
        "name": name, "project": project, "parent_run_id": parent_run_id,
        "created_at": started_at.isoformat(), "completed_at": datetime.now(UTC).isoformat(),
        "config": {"engine": result.execution_engine, "pipeline": encode_constructor_value(write_defaults(serialize_component(pipeline))),
                   "resolved_recipes": encode_constructor_value(write_defaults(resolved_recipes)),
                   "report_naming": report_naming, "random_state": run_seed(random_state)},
        "dataset": {"name": dataset.name, "hash": dataset.content_hash(),
                    "repetition": data.repetition_column, "aggregate": data.aggregate_column,
                    "aggregate_method": data.aggregate_method, "aggregate_exclude_outliers": data.aggregate_exclude_outliers},
        "provenance": provenance,
        "generator_choices": generator_choices or {},
    }


def _output_chain(
    row: dict[str, Any], source: dict[str, Any], primary: dict[str, Any],
    entry: dict[str, Any], run_id: str, fitted: dict[str, Any],
) -> dict[str, Any]:
    """A chain names one exact DAG output. CV and REFIT share its identity."""
    from .methods_lane import _Float64FeatureEdge
    from .node_runner import _artifact_id
    from .source_steps import SourceSteps

    variant = source["variant_id"]
    producer = primary["producer_node"]
    refit = entry["host_refit"]
    named = (refit or {}).get("outputs", [])
    retained = bool(refit and not named and variant == entry["winner_variant_id"] and producer == refit["requirement"]["node"])
    binding = next((item["output_binding_id"] for item in named if item["variant_id"] == variant
                    and item["requirement"]["node"] == producer and item["producer_port"] == primary["producer_port"]), None)
    model_class = row.get("model_classname", "")
    preprocessing = row.get("preprocessings", "")
    artifact = fitted.get(_artifact_id(producer, variant), {})
    estimator = artifact.get("estimator")
    if estimator is not None:
        steps = estimator.steps if isinstance(estimator, Pipeline) else None
        operator = type(steps[-1][1] if steps else estimator)
        model_class = f"{operator.__module__}.{operator.__qualname__}"
        if steps and not preprocessing:
            preprocessing = ">".join(
                type(step.operator if isinstance(step, SpectralTransform) else step).__name__
                for _, part in steps[:-1] for step in (part.chains[0] if isinstance(part, SourceSteps) else [part]) if not isinstance(step, _Float64FeatureEdge)
            )
    return {
        "chain_id": run_id if retained else str(uuid4()), "pipeline_id": str(uuid4()),
        **({"output_binding_id": binding} if binding is not None else {}),
        "variant_id": variant, "producer_node": producer, "producer_port": primary["producer_port"],
        "config_name": source["config_name"], "model_class": model_class, "preprocessings": preprocessing,
        "model_name": row["model_name"], "model_step_idx": row["step_idx"],
        "best_params": artifact.get("best_params", {}),
        **{field: row[field] for field in ("branch_id", "branch_name", "branch_path", "target_processing") if row.get(field) is not None},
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
            value = None if value != value else value  # NaN is a missing label. It differs from itself and is not JSON.
            if isinstance(value, (np.number, np.bool_)):
                value = value.item()  # An object array keeps NumPy numbers, which are not JSON.
            if isinstance(value, bytes):
                value = value.decode(errors="replace")
            elif isinstance(value, date) or isinstance(value, float) and math.isinf(value):
                value = str(value)  # A date or an infinite name is no JSON. Its text names the same sample.
            if table.setdefault(key, value) != value:
                raise ValueError(f"Conflicting {column!r} labels for observation {key!r}")


def _unscored_prediction(
    row: dict[str, Any], source: dict[str, Any], chain: dict[str, Any], vocabulary: dict[str, Any] | None,
) -> dict[str, Any]:
    """Keep the PREDICT block separate from measured folds of the same REFIT."""
    origin = row["result_metadata"].get("target_missing_prediction")
    if (not origin or origin.get("phase") != "PREDICT" or origin.get("predict_cohort_role") != "inference"
            or row["fold_id"] != "final" or row["scores"] or source["score_provenance"]
            or any(row.get(key) is not None for key in ("val_score", "test_score", "train_score"))
            or any(np.size(row[key]) for key in ("y_true", "weights"))):
        raise ValueError("An unscored workspace output requires target-free REFIT inference")
    ids = row["metadata"]["physical_sample_id"]
    indices = [int(i) for i in row["sample_indices"]]
    points = np.asarray(row["y_pred"])
    if (len(ids) != len(indices) or len(set(indices)) != len(indices) or min(indices, default=-1) < 0
            or points.ndim not in (1, 2) or len(points) != len(ids)):
        raise ValueError("Unscored prediction rows must match original sample identities")
    domain = origin.get("target_domain")
    output = {"prediction_id": row["id"], "producer_node": chain["producer_node"], "producer_port": chain["producer_port"]}
    if row["task_type"] == "classification":
        if domain is not None:
            ids_in_domain = list(range(len(domain["class_labels"])))
            vocabulary = {"schema_version": 1, "class_labels": ids_in_domain, "label_names": ids_in_domain}
            output["target_domain"] = domain
        if (not vocabulary or len(source["target_names"]) != 1 or points.size != len(ids)
                or not np.isin(points, vocabulary["class_labels"]).all()):
            raise ValueError("An unscored classification output requires one fitted class axis")
        prediction = {
            "schema_version": 1, "sample_labels": ids, "target_name": source["target_names"][0],
            "vocabulary": vocabulary, "predicted_class_ids": points.ravel().astype(np.int64).tolist(),
        }
        if np.size(row["y_proba"]):
            prediction["probabilities"] = {"class_ids": vocabulary["class_labels"], "values": np.asarray(row["y_proba"]).tolist()}
        output.update(profile="dag-ml.standalone-classification-prediction.v1", prediction=prediction)
    elif row["task_type"] == "regression" and domain is None and not np.size(row["y_proba"]):
        output["prediction"] = {
            "schema_version": 1, "sample_labels": ids, "target_names": source["target_names"],
            "points": points.reshape(len(ids), -1).tolist(),
        }
    else:
        raise ValueError("Unsupported target-free prediction task or evidence")
    chain["predictions"].append({
        "prediction_id": row["id"], "partition": "prediction", "native_partition": "prediction",
        "fold_id": "final", "created_at": row["created_at"], "step_idx": row["step_idx"],
        "projection": source, "aggregations": {}, "sample_indices": indices, "point_rank": points.ndim,
        "target_missing_prediction": {key: value for key, value in origin.items() if key != "target_domain"}, "metric": row["metric"],
    })
    return output


def run_companion(
    result: RunResult, header: dict[str, Any], run_id: str, entry: dict[str, Any],
    *, parent: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Pair SDK presentation IDs with native scopes, never with row offsets."""
    outputs: dict[tuple[str, str, str | None], dict[str, Any]] = {}
    observations: dict[str, dict[str, Any]] = {}
    origins: dict[str, str] = {}
    presentations: dict[str, dict[str, Any]] = {}
    unscored = None
    fitted = {item["artifact_id"]: item for item in result._dagml_refit_artifacts}
    choices = header.pop("generator_choices", {})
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
        source = row["result_metadata"]["dagml_projection"]
        role = measurement_partition(row)
        if role == "prediction":
            if row["task_type"] == "classification" and len(source["target_names"]) > 1:
                continue  # The stored form of unscored classes has one target.
            if unscored is not None:
                raise ValueError("A workspace import supports one unscored REFIT output")
            unscored = row, source
            continue
        _record_group_labels(observations, row, header["dataset"])
        labels = row["metadata"]
        if "origin_sample_id" in labels:
            origins.update((name, origin) for name, origin in zip(labels["physical_sample_id"], labels["origin_sample_id"], strict=True) if origin != name)
        primary = source["score_provenance"][role]
        key = (source["variant_id"], primary["producer_node"], primary["producer_port"])
        if key not in outputs:
            variant = source["variant_id"]
            outputs[key] = {
                **_output_chain(row, source, primary, entry, run_id, fitted), "duration_ms": result._dagml_variant_durations.get(variant),
                "generator_choices": choices.get(source["config_name"]) or result._dagml_variant_choices.get(variant, []),
            }
        chain = outputs[key]
        branch_view = row["result_metadata"].get("branch_view_of")
        if branch_view is not None:
            base = presentations.get(branch_view)
            if (not base or base not in chain["predictions"] or "branch_view_of" in base
                    or base["partition"] != row["partition"] or base["fold_id"] != str(row["fold_id"])):
                raise ValueError("A branch view must name one matching terminal measurement")
        chain["predictions"].append({
            "prediction_id": row["id"], "partition": row["partition"], "fold_id": str(row["fold_id"]),
            **({"branch_view_of": branch_view, "branch_id": row["branch_id"], "branch_name": row["branch_name"]}
               if branch_view is not None else {}),
            "native_partition": role, "created_at": row["created_at"], "step_idx": row["step_idx"],
            "n_features": row["n_features"],
            "projection": {key: source[key] for key in ("schema", "producer_node", "role", "unavailable_partitions", "averages_specimens", "stacking_role",
                                                       "target_domains", "target_domain_context") if key in source},
            "aggregations": {role: link["aggregation"] for role, link in source["score_provenance"].items() if "aggregation" in link},
        })
        presentations[row["id"]] = chain["predictions"][-1]
    chains = list(outputs.values())
    named = (entry["host_refit"] or {}).get("outputs")
    if named:
        bound = [chain["output_binding_id"] for chain in chains if "output_binding_id" in chain]
        if sorted(bound) != sorted(item["output_binding_id"] for item in named):
            raise ValueError("Named REFITs require one measured SDK chain per output")
    elif entry["host_refit"] and sum(chain["chain_id"] == run_id for chain in chains) != 1:
        raise ValueError("A retained workspace REFIT must identify exactly one SDK output")
    if observations:
        header["observation_groups"] = observations
    if origins:
        header["sample_origins"] = origins
    fields: dict[str, Any] = {}
    vocabulary = header.pop("class_vocabulary", None)
    if unscored is not None:
        row, source = unscored
        key = (source["variant_id"], source["producer_node"], source.get("producer_port"))
        if key not in outputs or key[0] != entry["winner_variant_id"]:
            raise ValueError("Unscored prediction must identify a selected REFIT output")
        fields["unscored_prediction"] = _unscored_prediction(row, source, outputs[key], vocabulary)
    text = json.dumps({**header, "chains": chains}, sort_keys=True, separators=(",", ":"), allow_nan=False)
    fields["companion"] = {
        "profile": PROFILE, "record_id": run_id, "payload_json": text, "fingerprint": hashlib.sha256(text.encode()).hexdigest(),
        "references": [{"kind": "run", "run_id": run_id, "sha256": entry["sha256"]}, *([parent] if parent else [])],
    }
    return fields, chains
