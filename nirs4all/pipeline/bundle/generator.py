"""
Bundle Generator - Export trained pipelines as standalone bundles.

This module provides the BundleGenerator class for exporting trained pipelines
to ``.n4a`` archives for deployment, sharing, or archival.

Bundle format:
    .n4a: Full nirs4all bundle (Core ``.n4a`` V1 host container) containing:
        - host/bundle_manifest.json: Bundle metadata and version info
        - pipeline.json: Minimal pipeline configuration / chain.json
        - trace.json: Execution trace for deterministic replay
        - artifacts/: Directory with artifact binaries
        - fold_weights.json: CV fold weights (if applicable)

Supports two export paths:

1. **Store-based** (preferred): ``export_from_chain(chain_id, output_path)``
   loads the chain from ``WorkspaceStore`` and packages it into a bundle.

2. **Resolver-based**: ``export(source, output_path)``
   resolves from a prediction dict / folder / bundle and packages artifacts.

Example:
    >>> from nirs4all.pipeline.bundle import BundleGenerator
    >>>
    >>> # Store-based export (preferred)
    >>> generator = BundleGenerator(workspace_path)
    >>> bundle_path = generator.export_from_chain("abc123", "exports/model.n4a")
    >>>
    >>> # Resolver-based export
    >>> bundle_path = generator.export(best_prediction, "exports/model.n4a")
"""

import json
import logging
import tempfile
from datetime import UTC, datetime, timezone
from enum import Enum, StrEnum
from pathlib import Path
from typing import Any, Optional, Union

from nirs4all.pipeline.resolver import PredictionResolver, ResolvedPrediction
from nirs4all.pipeline.trace import ExecutionTrace

logger = logging.getLogger(__name__)

# Bundle format version for compatibility checking
BUNDLE_FORMAT_VERSION = "1.0"


def chain_artifact_names(model_step_index: int, shared_artifacts: dict[str, Any], fold_artifacts: dict[str, str]) -> dict[str, str]:
    """Map an exact stored chain to the canonical bundle replay member names."""
    names = {}
    for step_index, values in shared_artifacts.items():
        if str(step_index).startswith("_"):
            continue
        artifacts = values if isinstance(values, list) else [values]
        for sub_index, artifact_id in enumerate(artifacts):
            if artifact_id:
                names[f"step_{step_index}_sub{sub_index}"] = artifact_id
    for fold_id, artifact_id in fold_artifacts.items():
        if artifact_id:
            fold = str(fold_id).removeprefix("fold_")
            names[f"step_{model_step_index}_fold{fold}"] = artifact_id
    return names


def _extra_member(name: str, payload: bytes) -> Any:
    """Map one caller-supplied root-level member to its host container member."""
    from nirs4all.pipeline.dagml.host_container import BLOB_CONTENT_TYPE, JOBLIB_CONTENT_TYPE, JSON_CONTENT_TYPE, HostMember

    if name == "dagml_initial_full_refit_package.json":
        kind, content_type = "full_refit", JSON_CONTENT_TYPE
    elif name == "dagml_source_training_capture.json":
        kind, content_type = "training_evidence", JSON_CONTENT_TYPE
    elif name.startswith("dagml_source_sidecar_") and name.endswith(".joblib"):
        kind, content_type = "attachment", JOBLIB_CONTENT_TYPE
    elif name.endswith(".json"):
        kind, content_type = "provenance", JSON_CONTENT_TYPE
    else:
        kind, content_type = "attachment", BLOB_CONTENT_TYPE
    return HostMember(name, bytes(payload), kind, content_type)


def json_member(path: str, document: Any, kind: str, **dumps: Any) -> Any:
    """A JSON host member whose bytes are exactly ``json.dumps(document, indent=2, **dumps)``."""
    from nirs4all.pipeline.dagml.host_container import JSON_CONTENT_TYPE, HostMember

    return HostMember(path, json.dumps(document, indent=2, **dumps).encode("utf-8"), kind, JSON_CONTENT_TYPE)


def bundle_manifest_member(manifest: dict[str, Any]) -> Any:
    """The SDK bundle manifest member (the former root ``manifest.json``)."""
    from nirs4all.pipeline.dagml.host_container import BUNDLE_CONTENT_TYPE, BUNDLE_MANIFEST_MEMBER, HostMember

    return HostMember(BUNDLE_MANIFEST_MEMBER, json.dumps(manifest, indent=2).encode("utf-8"), "provenance", BUNDLE_CONTENT_TYPE)


def model_artifact_member(archive_path: str, source: Path, fingerprint: str | None = None) -> Any:
    """A fitted-state file streamed by Core; the loader joblib-loads every ``artifacts/*`` member."""
    from nirs4all.pipeline.dagml.host_container import JOBLIB_CONTENT_TYPE, HostMember

    return HostMember(archive_path, source, "model", JOBLIB_CONTENT_TYPE, fingerprint=fingerprint)


class BundleFormat(StrEnum):
    """Supported bundle export formats.

    Attributes:
        N4A: Full ZIP bundle with all artifacts and metadata
    """
    N4A = "n4a"

    def __str__(self) -> str:
        return self.value


def require_n4a_format(value: str | BundleFormat) -> None:
    """Refuse every export format other than ``.n4a``."""
    if str(value).lower().removeprefix(".") != "n4a":
        raise ValueError(f"Unsupported bundle format {str(value)!r}. Models are exported as .n4a archives (format='n4a').")


def write_single_model_bundle(
    model: Any,
    output_path: str | Path,
    *,
    model_label: str = "model",
    pipeline_uid: str = "",
    preprocessing_chain: str = "",
    provenance: dict[str, Any] | None = None,
    extra_members: dict[str, bytes] | None = None,
    train_steps: list[Any] | None = None,
) -> Path:
    """Write a minimal, valid ``.n4a`` host container whose sole step is one predict-capable model.

    Unlike :class:`BundleGenerator` (which packages a workspace *chain* of per-step / per-fold
    artifacts resolved from a :class:`~nirs4all.pipeline.resolver.PredictionResolver`), this writes a
    SELF-CONTAINED single-model bundle from one in-hand object: the bundle's only step is ``model``,
    whose ``predict(X)`` already performs the entire forward pass (feature transforms → estimator →
    optional y-inverse). It is the bundle-format counterpart of a bare ``joblib.dump(model)`` and
    needs NO workspace, store, resolver, or trace.

    Its purpose is the dag-ml NATIVE ``.n4a`` export: a single-model dag-ml run captures its refit
    model as exactly such a predict-capable object (``_DagmlExportedModel``), and this packages it
    into a portable bundle WITHOUT re-fitting the pipeline on the legacy engine.

    The output is a Core ``.n4a`` V1 host container (``bundle_format_version``
    :data:`BUNDLE_FORMAT_VERSION`): a ``host/bundle_manifest.json`` with
    ``model_step_index == 1``, a ``pipeline.json`` carrying a single ``model`` step, and one
    ``artifacts/step_1_foldfinal_<label>.joblib`` payload. An unmodified :class:`BundleLoader` reads
    it through the no-trace index path and predicts by loading that single refit artifact and calling
    ``model.predict(X)`` directly — so the bundle reload-predict reproduces ``model.predict`` exactly.
    Directory-backed host estimators add individually hashed ``host_artifacts/`` files to the
    manifest and container. The model and sidecar files are streamed by Core from the staging
    directory, never held in memory by this function.

    Args:
        model: A predict-capable object (``predict(X) -> np.ndarray``). Must be joblib-serializable
            and importable by its module path at load time (e.g. a module-level wrapper class).
        output_path: Destination bundle path; a ``.n4a`` suffix is enforced.
        model_label: Human-readable model name used only for the manifest/pipeline label and the
            artifact filename. The loader keys on the step index, not this label, so it is cosmetic
            (sanitized to ``[A-Za-z0-9_]``).
        pipeline_uid: Optional source-run identifier recorded in the manifest.
        preprocessing_chain: Optional preprocessing-chain summary string for the manifest.
        provenance: Optional ADDITIVE manifest fields recording the export origin (e.g. the dag-ml
            run / plan / variant ids and an ``export_path`` marker). Older loaders ignore unknown
            manifest keys (:meth:`BundleMetadata.from_dict`), so this never breaks bundle reads.
        extra_members: Optional additional named members supplied by the caller. Names must
            be plain root-level files distinct from the bundle's standard members.
        train_steps: Optional REPLAYABLE training pipeline steps (the JSON-serialized form produced by
            :func:`~nirs4all.pipeline.config.component_serialization.serialize_component`, one entry per
            original run step). When given they are written as an ADDITIVE ``train_pipeline.json`` member
            so ``retrain(mode="full")`` can re-train the ORIGINAL pipeline structure from scratch. The
            predict path is untouched: ``pipeline.json`` keeps the single cosmetic model step the loader
            keys on, and older loaders ignore the extra member. Without it the bundle stays predict-only
            (its ``pipeline.json`` model label is cosmetic, not an importable component reference).

    Returns:
        The written bundle path (with the enforced ``.n4a`` suffix).
    """
    import joblib

    from nirs4all.pipeline.dagml.host_artifacts import file_fingerprint, stage_host_artifacts
    from nirs4all.pipeline.dagml.host_container import BLOB_CONTENT_TYPE, HostMember, write_host_container

    output_path = Path(output_path)
    if not output_path.suffix.lower().endswith(".n4a"):
        output_path = output_path.with_suffix(".n4a")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Sanitize the label to a single artifact-filename token; the ``foldfinal`` marker (not the label)
    # is what routes the loader to its single-refit-model path, so the label cannot affect correctness.
    safe_label = "".join(ch if ch.isalnum() else "_" for ch in model_label).strip("_") or "model"

    import nirs4all

    manifest: dict[str, Any] = {
        "bundle_format_version": BUNDLE_FORMAT_VERSION,
        "nirs4all_version": getattr(nirs4all, "__version__", "unknown"),
        "created_at": datetime.now(UTC).isoformat(),
        "pipeline_uid": pipeline_uid,
        "source_type": "single_model",
        "model_step_index": 1,
        "fold_strategy": "single",
        "preprocessing_chain": preprocessing_chain,
    }
    if provenance:
        manifest.update(provenance)
    extra_members = extra_members or {}
    reserved = {"manifest.json", "pipeline.json", "train_pipeline.json"}
    if any(
        not name or "/" in name or "\\" in name or name in reserved
        for name in extra_members
    ):
        raise ValueError("extra bundle members must have unique root-level filenames")

    pipeline_config = {
        "steps": [{"model": {"class": model_label}}],
        "model_step_index": 1,
    }

    artifact_member = f"artifacts/step_1_foldfinal_{safe_label}.joblib"
    with tempfile.TemporaryDirectory(prefix="nirs4all_bundle_stage_") as stage_name:
        stage = Path(stage_name)
        with stage_host_artifacts(model, stage, "host_artifacts") as host_artifacts:
            artifact_path = stage / artifact_member
            artifact_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(model, artifact_path)
        artifact_fingerprint = file_fingerprint(artifact_path)[0]
        manifest["artifact_integrity"] = {artifact_member: artifact_fingerprint}
        if host_artifacts:
            manifest["host_artifacts"] = host_artifacts
        members = [bundle_manifest_member(manifest), json_member("pipeline.json", pipeline_config, "recipe")]
        if train_steps is not None:
            members.append(json_member("train_pipeline.json", {"steps": train_steps}, "recipe"))
        members.extend(_extra_member(name, payload) for name, payload in extra_members.items())
        # The foldfinal token routes replay to the captured final model.
        members.append(model_artifact_member(artifact_member, artifact_path, artifact_fingerprint))
        for directory in host_artifacts:
            for file_ref in directory["files"]:
                members.append(HostMember(file_ref["uri"], stage / file_ref["uri"], "attachment", BLOB_CONTENT_TYPE, fingerprint=file_ref["content_fingerprint"]))
        write_host_container(output_path, members)

    return output_path


class BundleGenerator:
    """Generate standalone prediction bundles from trained pipelines.

    This class exports trained pipelines to bundle formats that can be
    used for deployment, sharing, or archival without requiring the
    original workspace or full nirs4all installation.

    Attributes:
        workspace_path: Path to the workspace root
        resolver: PredictionResolver for resolving prediction sources
        verbose: Verbosity level for logging

    Example:
        >>> generator = BundleGenerator(workspace_path)
        >>> generator.export(best_prediction, "model.n4a")
    """

    def __init__(
        self,
        workspace_path: str | Path,
        verbose: int = 0,
        store: Any | None = None,
    ):
        """Initialize bundle generator.

        Args:
            workspace_path: Path to workspace root.
            verbose: Verbosity level (0=quiet, 1=info, 2=debug).
            store: Optional WorkspaceStore instance.  When provided, the
                ``export_from_chain`` method becomes available.
        """
        self.workspace_path = Path(workspace_path)
        self.resolver = PredictionResolver(workspace_path, store=store)
        self.verbose = verbose
        self.store = store

    # -----------------------------------------------------------------
    # Store-based export (preferred path)
    # -----------------------------------------------------------------

    def export_from_chain(
        self,
        chain_id: str,
        output_path: str | Path,
        fmt: Union[str, "BundleFormat"] = "n4a",
    ) -> Path:
        """Export a chain from WorkspaceStore as a standalone bundle.

        This is the preferred export path.  It reads the chain directly
        from the workspace store, collects all referenced artifacts, and
        packages them into the requested format.

        Args:
            chain_id: Chain identifier stored in WorkspaceStore.
            output_path: Destination file path.
            fmt: Export format. Only ``"n4a"`` is supported.

        Returns:
            Path to the created bundle file.

        Raises:
            RuntimeError: If no store was provided at construction time.
            KeyError: If the chain does not exist.
        """
        if self.store is None:
            raise RuntimeError(
                "BundleGenerator requires a WorkspaceStore to export from "
                "chain_id.  Pass store= to the constructor."
            )

        require_n4a_format(fmt)
        self.store._validate_chain_export(chain_id)
        return Path(self.store.export_chain(chain_id, Path(output_path), format="n4a"))

    # -----------------------------------------------------------------
    # Resolver-based export
    # -----------------------------------------------------------------

    def export(
        self,
        source: dict[str, Any] | str | Path,
        output_path: str | Path,
        format: str | BundleFormat = BundleFormat.N4A,
        include_metadata: bool = True,
    ) -> Path:
        """Export a prediction source to a bundle.

        Args:
            source: Prediction source (prediction dict, folder path, etc.)
            output_path: Path for the output bundle
            format: Bundle format. Only 'n4a' is supported.
            include_metadata: Whether to include full metadata in bundle

        Returns:
            Path to the created bundle

        Raises:
            ValueError: If format is not supported
            FileNotFoundError: If source cannot be resolved
        """
        require_n4a_format(format)

        # Resolve the prediction source
        resolved = self.resolver.resolve(source, verbose=self.verbose)

        if resolved.raw_input_predictor is not None:
            selected_id = resolved.target_model.get("model_artifact_id")
            if selected_id and selected_id != resolved.raw_input_predictor.root.artifact_id:
                raise ValueError(f"Selected fitted artifact {selected_id!r} does not match the FINAL raw-input closure")
            return write_single_model_bundle(
                resolved.raw_input_predictor, output_path, model_label="FittedPredictor", pipeline_uid=resolved.pipeline_uid,
                train_steps=resolved.train_pipeline,
                provenance={"execution_profile": resolved.raw_input_predictor.profile,
                            "source_model_artifact_id": resolved.raw_input_predictor.root.artifact_id},
            )

        # A selected prediction must export its own fitted model, never an
        # earlier base model left behind by incomplete artifact resolution.
        target = resolved.target_model
        target_artifact_id = target.get("model_artifact_id")
        if target_artifact_id:
            artifacts = (
                resolved.artifact_provider.get_artifacts_for_step(resolved.model_step_index)
                if resolved.artifact_provider is not None and resolved.model_step_index is not None else []
            )
            if target_artifact_id not in {artifact_id for artifact_id, _ in artifacts}:
                raise ValueError(f"Cannot export selected model: target artifact {target_artifact_id!r} is unavailable.")

        from nirs4all.pipeline.analysis.topology import require_legacy_raw_input_closure

        require_legacy_raw_input_closure(resolved.minimal_pipeline, resolved.model_step_index, target)

        if self.verbose > 0:
            logger.info(f"Exporting bundle from {resolved.source_type} source")

        return self._export_n4a(resolved, output_path, include_metadata)

    def _export_n4a(
        self,
        resolved: ResolvedPrediction,
        output_path: str | Path,
        include_metadata: bool,
    ) -> Path:
        """Export to the ``.n4a`` host container format.

        Bundle structure (declared member order)::

            model_bundle.n4a (Core .n4a V1 host container)
            ├── host/bundle_manifest.json   # Bundle metadata
            ├── relation_replay_manifest.json  # when present
            ├── pipeline.json               # Minimal pipeline config
            ├── trace.json                  # Execution trace
            ├── fold_weights.json           # For CV ensemble
            └── artifacts/
                ├── step_0_MinMaxScaler_sub0.joblib
                └── step_4_fold0_PLSRegression_sub0.joblib

        Args:
            resolved: Resolved prediction source
            output_path: Output path for bundle
            include_metadata: Whether to include full metadata

        Returns:
            Path to created bundle
        """
        from nirs4all.pipeline.dagml.host_container import write_host_container

        output_path = Path(output_path)

        # Ensure .n4a extension
        if not output_path.suffix.lower().endswith('.n4a'):
            output_path = output_path.with_suffix('.n4a')

        # Create parent directory if needed
        output_path.parent.mkdir(parents=True, exist_ok=True)

        manifest = self._create_bundle_manifest(resolved, include_metadata)
        if resolved.chain is not None:
            manifest["branch_path"] = resolved.chain.get("branch_path") or []
        members = [bundle_manifest_member(manifest)]
        relation_replay_manifest = self._relation_replay_manifest_payload(resolved)
        if relation_replay_manifest is not None:
            members.append(json_member('relation_replay_manifest.json', relation_replay_manifest, 'provenance', sort_keys=True))
        members.append(json_member('pipeline.json', self._extract_pipeline_config(resolved), 'recipe'))
        if resolved.chain is not None:
            chain_payload = {key: resolved.chain[key] for key in ("steps", "model_step_idx", "fold_artifacts", "shared_artifacts")}
            chain_payload["branch_path"] = resolved.chain.get("branch_path") or []
            members.append(json_member('chain.json', chain_payload, 'provenance'))
        if resolved.trace:
            members.append(json_member('trace.json', resolved.trace.to_dict(), 'provenance'))
        if resolved.fold_weights:
            # Convert int keys to strings for JSON
            members.append(json_member('fold_weights.json', {str(k): v for k, v in resolved.fold_weights.items()}, 'provenance'))

        with tempfile.TemporaryDirectory(prefix="nirs4all_bundle_stage_") as stage_name:
            artifact_members = self._artifact_members(resolved, Path(stage_name))
            members.extend(artifact_members)
            write_host_container(output_path, members)

        if self.verbose > 0:
            logger.info(f"Bundle created: {output_path}")
            logger.info(f"  Artifacts: {len(artifact_members)}")
            logger.info(f"  Size: {output_path.stat().st_size / 1024:.1f} KB")

        return output_path

    def _create_bundle_manifest(
        self,
        resolved: ResolvedPrediction,
        include_metadata: bool
    ) -> dict[str, Any]:
        """Create bundle manifest with metadata.

        Args:
            resolved: Resolved prediction source
            include_metadata: Whether to include full metadata

        Returns:
            Manifest dictionary
        """
        import nirs4all

        manifest = {
            "bundle_format_version": BUNDLE_FORMAT_VERSION,
            "nirs4all_version": getattr(nirs4all, '__version__', 'unknown'),
            "created_at": datetime.now(UTC).isoformat(),
            "pipeline_uid": resolved.pipeline_uid,
            "source_type": str(resolved.source_type),
            "model_step_index": resolved.model_step_index,
            "fold_strategy": str(resolved.fold_strategy),
            "preprocessing_chain": resolved.get_preprocessing_chain(),
        }

        if include_metadata and resolved.manifest:
            manifest["original_manifest"] = {
                "dataset": resolved.manifest.get("dataset", ""),
                "name": resolved.manifest.get("name", ""),
                "created_at": resolved.manifest.get("created_at", ""),
            }

        if resolved.trace:
            manifest["trace_id"] = resolved.trace.trace_id

            # Extract metadata partitioner routing info from trace
            routing_info = self._extract_partitioner_routing_info(resolved.trace)
            if routing_info:
                manifest["partitioner_routing"] = routing_info

        relation_replay_manifest = self._relation_replay_manifest_payload(resolved)
        if relation_replay_manifest is not None:
            manifest["relation_replay_manifest"] = {
                "path": "relation_replay_manifest.json",
                "version": relation_replay_manifest.get("version"),
                "fingerprint": relation_replay_manifest.get("fingerprint"),
            }

        return manifest

    def _relation_replay_manifest_payload(
        self,
        resolved: ResolvedPrediction,
    ) -> dict[str, Any] | None:
        """Return an optional embedded N9 relation replay manifest payload."""
        manifest = resolved.manifest or {}
        payload = manifest.get("relation_replay_manifest_payload")
        if payload is None:
            payload = manifest.get("relation_replay_manifest")
        if not isinstance(payload, dict):
            return None
        if "path" in payload and set(payload).issubset({"path", "version", "fingerprint"}):
            return None
        json.dumps(payload, default=str)
        return payload

    def _extract_partitioner_routing_info(
        self,
        trace: ExecutionTrace
    ) -> dict[str, Any] | None:
        """Extract metadata partitioner routing information from trace.

        This information is needed for prediction mode to route samples
        to the correct branch based on metadata values.

        Args:
            trace: Execution trace

        Returns:
            Routing info dict or None if no partitioner was used
        """
        routing_info = {}

        for step in trace.steps:
            if step.operator_class == "MetadataPartitionerController":
                step_routing = {
                    "step_index": step.step_index,
                    "branch_count": 0,
                    "partitions": [],
                }

                # Extract partition info from step metadata
                if step.metadata:
                    step_routing["column"] = step.metadata.get("column")
                    step_routing["partitions"] = step.metadata.get("partitions", [])
                    step_routing["branch_count"] = step.metadata.get("branch_count", 0)
                    step_routing["group_values"] = step.metadata.get("group_values")
                    step_routing["min_samples"] = step.metadata.get("min_samples", 1)

                    # Store partition-to-branch mapping
                    partitioner_config = step.metadata.get("metadata_partitioner_config", {})
                    if partitioner_config:
                        step_routing.update(partitioner_config)

                routing_info[str(step.step_index)] = step_routing

        return routing_info if routing_info else None

    def _extract_pipeline_config(
        self,
        resolved: ResolvedPrediction
    ) -> dict[str, Any]:
        """Extract pipeline configuration from resolved prediction.

        Args:
            resolved: Resolved prediction source

        Returns:
            Pipeline configuration dictionary
        """
        # Start with minimal pipeline steps
        steps = []
        for step in resolved.minimal_pipeline:
            if isinstance(step, dict):
                steps.append(step)
            else:
                # Convert to dict if needed
                steps.append({"step": step})

        config = {
            "steps": steps,
            "model_step_index": resolved.model_step_index,
        }

        # Add trace step info if available
        if resolved.trace:
            config["trace_steps"] = [
                {
                    "step_index": s.step_index,
                    "operator_type": s.operator_type,
                    "operator_class": s.operator_class,
                }
                for s in resolved.trace.steps
            ]

        return config

    def _artifact_members(
        self,
        resolved: ResolvedPrediction,
        stage: Path,
    ) -> list[Any]:
        """Dump resolved artifacts to ``stage`` and return them as streamed host members.

        Args:
            resolved: Resolved prediction source
            stage: Existing directory that outlives the container write

        Returns:
            One ``artifacts/<name>_sub<k>.joblib`` member per artifact, in step then
            provider order (the declared order replay relies on).
        """
        import joblib

        members: list[Any] = []

        if not resolved.artifact_provider:
            return members

        if resolved.chain is not None:
            chain = resolved.chain
            names = chain_artifact_names(chain["model_step_idx"], chain.get("shared_artifacts") or {}, chain.get("fold_artifacts") or {})
            step_indices = {int(name.split("_")[1]) for name in names}
            objects = {artifact_id: value for index in step_indices
                       for artifact_id, value in resolved.artifact_provider.get_artifacts_for_step(index)}
            for name, artifact_id in names.items():
                if artifact_id not in objects:
                    raise ValueError(f"Cannot export fitted chain: artifact {artifact_id!r} is unavailable")
                staged = stage / f"artifact_{len(members)}.joblib"
                joblib.dump(objects[artifact_id], staged)
                members.append(model_artifact_member(f"artifacts/{name}.joblib", staged))
            return members

        # For each step, write artifacts
        step_indices = set()
        if resolved.trace:
            for step in resolved.trace.steps:
                step_indices.add(step.step_index)
        elif hasattr(resolved.artifact_provider, 'artifact_map'):
            # Store-resolved predictions have no trace; get steps from artifact_map
            step_indices = set(resolved.artifact_provider.artifact_map.keys())

        for step_index in sorted(step_indices):
            artifacts = resolved.artifact_provider.get_artifacts_for_step(step_index)

            for sub_idx, (artifact_id, artifact_obj) in enumerate(artifacts):
                try:
                    # Get artifact record for accurate step/fold info
                    record = None
                    if hasattr(resolved.artifact_provider, 'artifact_loader'):
                        record = resolved.artifact_provider.artifact_loader.get_record(artifact_id)

                    # Create filename from artifact info (pass step_index from loop)
                    artifact_name = self._artifact_filename(
                        artifact_id, artifact_obj, record, step_index=step_index
                    )
                    archive_path = f"artifacts/{artifact_name.removesuffix('.joblib')}_sub{sub_idx}.joblib"

                    staged = stage / f"artifact_{len(members)}.joblib"
                    joblib.dump(artifact_obj, staged)
                    members.append(model_artifact_member(archive_path, staged))

                    if self.verbose > 1:
                        logger.debug(f"  Added artifact: {archive_path}")

                except Exception as e:
                    raise RuntimeError(f"Failed to serialize artifact {artifact_id}: {e}") from e

        return members

    def _artifact_filename(
        self,
        artifact_id: str,
        artifact_obj: Any,
        record: Any | None = None,
        step_index: int | None = None
    ) -> str:
        """Generate filename for artifact.

        Args:
            artifact_id: Artifact ID (V2 or V3 format)
            artifact_obj: Artifact object
            record: Optional ArtifactRecord for step/fold info
            step_index: Optional step index (from loop context)

        Returns:
            Filename for artifact
        """
        # Get step_idx and fold_part from artifact record if available (V3)
        step_idx = step_index if step_index is not None else 0
        fold_part = "all"

        if record is not None:
            step_idx = getattr(record, 'step_index', step_idx) or step_idx
            fold_id = getattr(record, 'fold_id', None)
            fold_part = str(fold_id) if fold_id is not None else "all"
        else:
            # Fallback: parse from artifact_id
            # Check V3 format (contains $)
            if "$" in artifact_id:
                # V3: pipeline$hash:fold
                fold_part = artifact_id.split(":")[-1] if ":" in artifact_id else "all"
                # step_idx already set from parameter
            else:
                # V2: pipeline:branch:step:fold or pipeline:step:fold
                parts = artifact_id.split(":")
                if len(parts) >= 2:
                    try:
                        step_idx = int(parts[-2]) if step_index is None else step_idx
                        fold_part = parts[-1]
                    except ValueError:
                        pass

        # Get class name
        class_name = artifact_obj.__class__.__name__

        # Generate filename
        if fold_part != "all":
            return f"step_{step_idx}_fold{fold_part}_{class_name}.joblib"
        else:
            return f"step_{step_idx}_{class_name}.joblib"
