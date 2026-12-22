"""Retain the ordered, independently fitted outputs of one DAG selection."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from nirs4all import __version__

from .node_runner import _artifact_id

if TYPE_CHECKING:
    from nirs4all.api.result import RunResult

CODEC = "nirs4all-sdk-ranked-n4a.v1"
SHAPE = "ranked_refits"


@dataclass(frozen=True)
class RankedRefits:
    """Keep the original DAG artifact IDs with their estimators and target inverses."""

    bindings: tuple[tuple[str, str], ...]
    models: dict[str, Any]

    def predict(self, X: Any) -> Any:
        """Use the first selected variant for a single-output consumer."""
        return self.models[self.bindings[0][0]].predict(X)


def ranked_outputs(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Check the ordered binding table without loading any estimator."""
    outputs = manifest.get("dagml_ranked_refits")
    if (manifest.get("source_type") != "dagml_native" or manifest.get("dagml_native_export_shape") != SHAPE
            or "dagml_independent_output_topology" in manifest or "dagml_source_training_capture_ref" in manifest
            or "dagml_initial_full_refit_package_ref" in manifest
            or not isinstance(outputs, list) or len(outputs) < 2 or manifest.get("dagml_artifact_count") != len(outputs)):
        raise ValueError("Invalid ranked REFIT archive")
    seen = set()
    for rank, item in enumerate(outputs, 1):
        if not isinstance(item, dict):
            raise ValueError("Invalid ranked REFIT binding")
        node, variant = item.get("producer_node"), item.get("variant_id")
        if (not isinstance(node, str) or not node or not isinstance(variant, str) or not variant or variant in seen
                or item.get("output_binding_id") != f"output:rank_{rank}"
                or item.get("artifact_id") != _artifact_id(node, variant)
                or not isinstance(item.get("producer_port"), str) or not item["producer_port"]
                or item.get("controller_id") != "controller:nirs4all.model"
                or not isinstance(item.get("controller_version"), str)):
            raise ValueError("Invalid ranked REFIT binding")
        seen.add(variant)
    if outputs[0]["variant_id"] != manifest.get("dagml_selected_variant_id"):
        raise ValueError("Ranked REFIT order disagrees with the DAG selection")
    return outputs


def selected_model(model: RankedRefits, manifest: dict[str, Any], output: str | None) -> Any:
    """Resolve the winning or explicitly requested fitted model without a new fit."""
    outputs = ranked_outputs(manifest)
    if (model.bindings != tuple((item["artifact_id"], item["producer_port"]) for item in outputs)
            or set(model.models) != {item["artifact_id"] for item in outputs}):
        raise ValueError("Ranked REFIT models disagree with their ordered bindings")
    if output is None:
        return model.models[model.bindings[0][0]]
    for item in outputs:
        if item["output_binding_id"] == output:
            return model.models[item["artifact_id"]]
    raise ValueError(f"Archive has no ranked output {output!r}")


def ranked_artifacts(
    result: RunResult, captured: list[dict[str, Any]],
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Resolve the selected variants against measured final producers exactly once."""
    variants = result._dagml_ranked_variants
    artifacts = {a["artifact_id"]: a for a in captured}
    if len(artifacts) != len(variants) or len(captured) != len(variants) or result._dagml_score_set is None:
        raise ValueError("Ranked REFITs require one captured estimator per selected variant")
    if not variants or variants[0] != result._dagml_selected_variant_id:
        raise ValueError("Ranked REFITs do not match the DAG winner")
    outputs = []
    terminals: dict[str, set[tuple[str, str]]] = {}
    for report in result._dagml_score_set["reports"]:
        if report["partition"] == "final" and report.get("fold_id") is None:
            terminals.setdefault(report["variant_id"], set()).add((report["producer_node"], report["producer_port"]))
    for rank, variant in enumerate(variants, 1):
        if len(terminals.get(variant, ())) != 1:
            raise ValueError("Ranked REFITs require one measured terminal per variant")
        (node, port), = terminals[variant]
        identifier = _artifact_id(node, variant)
        artifact = artifacts.get(identifier)
        if artifact is None:
            raise ValueError("Ranked REFIT artifact does not match the selected variant")
        binding = {
            "output_binding_id": f"output:rank_{rank}", "producer_node": node, "producer_port": port,
            "variant_id": variant, "artifact_id": identifier, "controller_id": artifact["controller_id"],
            "controller_version": __version__,
        }
        outputs.append((binding, artifact))
    return outputs


def export_ranked(
    result: RunResult, native: dict[str, Any], path: str | Path, retain: Callable[[Any], None] | None,
) -> Path:
    """Bind each selected variant to its own scored REFIT and exact captured state."""
    from nirs4all.api.result import _dagml_native_bundle_provenance, _DagmlExportedModel
    from nirs4all.pipeline.bundle import write_single_model_bundle

    manifest = native["manifest"]
    outputs = []
    models = {}
    for binding, artifact in ranked_artifacts(result, native["artifacts"]):
        outputs.append(binding)
        models[binding["artifact_id"]] = _DagmlExportedModel(artifact["estimator"], artifact.get("y_transform"))
    provenance = _dagml_native_bundle_provenance(
        manifest, export_path="dagml_native_ranked", artifact_count=len(models), export_shape=SHAPE,
    )
    provenance.update(dagml_selected_variant_id=result._dagml_selected_variant_id, dagml_ranked_refits=outputs)
    ranked_outputs(provenance)
    ranked = RankedRefits(tuple((item["artifact_id"], item["producer_port"]) for item in outputs), models)
    if retain is not None:
        retain(ranked)
    winner = result.cv_best
    if winner is None:
        raise ValueError("Ranked REFITs require an identified cross-validation winner")
    return write_single_model_bundle(
        ranked, path, model_label=winner["model_name"], pipeline_uid=manifest["run_id"],
        provenance=provenance, train_steps=None,
    )
