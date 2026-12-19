"""
Bundle Generator - Export trained pipelines as standalone bundles.

This module provides the BundleGenerator class for exporting trained pipelines
to various bundle formats (.n4a, .n4a.py) for deployment, sharing, or archival.

Bundle Formats:
    .n4a: Full nirs4all bundle (Core ``.n4a`` V1 host container) containing:
        - host/bundle_manifest.json: Bundle metadata and version info
        - pipeline.json: Minimal pipeline configuration / chain.json
        - trace.json: Execution trace for deterministic replay
        - artifacts/: Directory with artifact binaries
        - fold_weights.json: CV fold weights (if applicable)

    .n4a.py: Portable Python script with:
        - Embedded artifacts (base64 encoded)
        - Standalone predict() function
        - No nirs4all dependency (only numpy, joblib required)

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

import base64
import contextlib
import json
import logging
import os
import tempfile
from collections.abc import Generator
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


@contextlib.contextmanager
def _atomic_output_path(output_path: Path) -> Generator[Path, None, None]:
    """Stage an export beside its destination and replace it only on success."""
    with tempfile.NamedTemporaryFile(dir=output_path.parent, prefix=f".{output_path.name}.", suffix=".tmp", delete=False) as staged:
        staged_path = Path(staged.name)
    try:
        yield staged_path
        os.replace(staged_path, output_path)
    finally:
        staged_path.unlink(missing_ok=True)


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
        N4A_PY: Portable Python script with embedded artifacts
    """
    N4A = "n4a"
    N4A_PY = "n4a.py"

    def __str__(self) -> str:
        return self.value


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
        >>>
        >>> # Export to portable script
        >>> generator.export(best_prediction, "model.n4a.py", format="n4a.py")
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
            fmt: Export format (``"n4a"`` or ``"n4a.py"``).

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

        output_path = Path(output_path)

        # Normalise format
        if isinstance(fmt, str):
            fmt_lower = fmt.lower().lstrip(".")
            if fmt_lower == "n4a":
                fmt = BundleFormat.N4A
            elif fmt_lower in ("n4a.py",):
                fmt = BundleFormat.N4A_PY
            else:
                raise ValueError(f"Unsupported bundle format: {fmt}")

        self.store._validate_chain_export(chain_id)
        if fmt == BundleFormat.N4A:
            return Path(self.store.export_chain(chain_id, output_path, format="n4a"))

        if fmt == BundleFormat.N4A_PY:
            if self.store.get_raw_input_predictor(chain_id) is not None:
                raise NotImplementedError("Captured FINAL Python-host dependency closures export as n4a bundles")
            return self._export_chain_as_py(chain_id, output_path)

        raise ValueError(f"Unsupported bundle format: {fmt}")

    def _export_chain_as_py(
        self,
        chain_id: str,
        output_path: Path,
    ) -> Path:
        """Export a chain as a portable Python script.

        Args:
            chain_id: Chain identifier in WorkspaceStore.
            output_path: Destination file path.

        Returns:
            Path to the created script.
        """
        assert self.store is not None, "Store required for chain export"
        chain = self.store.get_chain(chain_id)
        if chain is None:
            raise KeyError(f"Chain not found: {chain_id}")

        output_path = Path(output_path)
        if not str(output_path).endswith(".n4a.py"):
            output_path = Path(str(output_path) + ".n4a.py")
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Collect artifacts
        artifacts_data: dict[str, str] = {}
        step_info: dict[int, dict[str, str]] = {}
        artifact_keys: dict[str, str] = {}

        fold_artifacts = chain.get("fold_artifacts") or {}
        shared_artifacts = chain.get("shared_artifacts") or {}
        model_step_idx = chain["model_step_idx"]
        pipeline = self.store.get_pipeline(chain["pipeline_id"]) or {}
        expanded = pipeline.get("expanded_config") or []
        configs = expanded.get("steps", []) if isinstance(expanded, dict) else expanded
        self._require_portable_script_pipeline(configs)
        target_steps = {idx + 1 for idx, config in enumerate(configs) if isinstance(config, dict) and "y_processing" in config}

        # Shared (preprocessing) artifacts
        for str_idx, artifact_ids_val in shared_artifacts.items():
            if str(str_idx).startswith("_") or not artifact_ids_val:
                continue
            idx = int(str_idx)
            # shared_artifacts values are lists of artifact IDs
            aid_list = artifact_ids_val if isinstance(artifact_ids_val, list) else [artifact_ids_val]
            for sub_idx, artifact_id in enumerate(aid_list):
                obj = self.store.load_artifact(artifact_id)
                encoded = self._encode_artifact(obj)
                key = f"step_{idx}" if len(aid_list) == 1 else f"step_{idx}_sub{sub_idx}"
                artifacts_data[key] = encoded
                artifact_keys[artifact_id] = key
                if idx not in step_info:
                    step_info[idx] = {
                        "operator_type": "y_processing" if idx in target_steps else "transform",
                        "operator_class": type(obj).__name__,
                    }

        # Fold (model) artifacts
        for fold_id, artifact_id in fold_artifacts.items():
            if not artifact_id:
                continue
            obj = self.store.load_artifact(artifact_id)
            encoded = self._encode_artifact(obj)
            fold = str(fold_id).removeprefix("fold_")
            artifacts_data[f"step_{model_step_idx}_fold{fold}"] = encoded
            if model_step_idx not in step_info:
                step_info[model_step_idx] = {
                    "operator_type": "model",
                    "operator_class": type(obj).__name__,
                }

        import nirs4all as _nirs4all

        script = self._build_portable_script_template(
            artifacts_data=artifacts_data,
            step_info=step_info,
            fold_weights="{}",
            model_step_index=model_step_idx,
            preprocessing_chain=chain.get("model_class", ""),
            pipeline_uid=chain_id,
            nirs4all_version=getattr(_nirs4all, "__version__", "unknown"),
            created_at=datetime.now(UTC).isoformat(),
            include_metadata=True,
            source_artifact_keys={
                int(idx): {int(source): [artifact_keys[aid] for aid in aids] for source, aids in sources.items()}
                for idx, sources in shared_artifacts.get("_source_map", {}).items()
            },
        )

        with _atomic_output_path(output_path) as staged_path:
            staged_path.write_text(script, encoding="utf-8")
        return output_path

    @staticmethod
    def _encode_artifact(obj: Any) -> str:
        """Serialize an artifact to base64 string."""
        import io as _io

        import joblib

        buf = _io.BytesIO()
        joblib.dump(obj, buf)
        return base64.b64encode(buf.getvalue()).decode("ascii")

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
            format: Bundle format ('n4a' or 'n4a.py')
            include_metadata: Whether to include full metadata in bundle

        Returns:
            Path to the created bundle

        Raises:
            ValueError: If format is not supported
            FileNotFoundError: If source cannot be resolved
        """
        # Normalize format
        if isinstance(format, str):
            format_lower = format.lower()
            if format_lower == "n4a" or format_lower == ".n4a":
                format = BundleFormat.N4A
            elif format_lower in ("n4a.py", ".n4a.py"):
                format = BundleFormat.N4A_PY
            else:
                raise ValueError(f"Unsupported bundle format: {format}")

        # Resolve the prediction source
        resolved = self.resolver.resolve(source, verbose=self.verbose)

        if resolved.raw_input_predictor is not None:
            selected_id = resolved.target_model.get("model_artifact_id")
            if selected_id and selected_id != resolved.raw_input_predictor.root.artifact_id:
                raise ValueError(f"Selected fitted artifact {selected_id!r} does not match the FINAL raw-input closure")
            if format != BundleFormat.N4A:
                raise NotImplementedError("Captured FINAL Python-host dependency closures export as n4a bundles")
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

        # Dispatch to appropriate exporter
        if format == BundleFormat.N4A:
            return self._export_n4a(resolved, output_path, include_metadata)
        elif format == BundleFormat.N4A_PY:
            return self._export_n4a_py(resolved, output_path, include_metadata)
        else:
            raise ValueError(f"Unsupported bundle format: {format}")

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

    def _export_n4a_py(
        self,
        resolved: ResolvedPrediction,
        output_path: str | Path,
        include_metadata: bool
    ) -> Path:
        """Export to .n4a.py portable Python script format.

        Creates a standalone Python script with embedded artifacts that can
        run predictions without nirs4all installed.

        Args:
            resolved: Resolved prediction source
            output_path: Output path for script
            include_metadata: Whether to include metadata comments

        Returns:
            Path to created script
        """
        output_path = Path(output_path)

        # Ensure .n4a.py extension
        if not str(output_path).endswith('.n4a.py'):
            output_path = output_path.with_suffix('.n4a.py') if output_path.suffix == '.py' else Path(str(output_path) + '.n4a.py')

        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Generate script content
        script_content = self._generate_portable_script(resolved, include_metadata)

        # Write script
        with _atomic_output_path(output_path) as staged_path:
            staged_path.write_text(script_content, encoding='utf-8')

        # Make executable on Unix
        try:
            import os
            os.chmod(output_path, 0o755)
        except (OSError, AttributeError):
            pass

        if self.verbose > 0:
            logger.info(f"Portable script created: {output_path}")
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

    def _serialize_artifact(self, artifact: Any) -> bytes:
        """Serialize an artifact to bytes for the base64-embedding ``.n4a.py`` script.

        Args:
            artifact: Artifact object to serialize

        Returns:
            Serialized bytes
        """
        import io

        import joblib

        buffer = io.BytesIO()
        joblib.dump(artifact, buffer)
        return buffer.getvalue()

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

    @staticmethod
    def _require_portable_script_pipeline(steps: list[Any]) -> None:
        """Enforce the documented script-format refusal of branching pipelines."""
        pending = list(steps)
        while pending:
            step = pending.pop()
            if isinstance(step, list):
                pending.extend(step)
            elif isinstance(step, dict) and "branch" in step:
                raise NotImplementedError("Portable .n4a.py scripts do not support branching pipelines; export n4a instead")

    def _generate_portable_script(
        self,
        resolved: ResolvedPrediction,
        include_metadata: bool
    ) -> str:
        """Generate portable Python prediction script.

        Args:
            resolved: Resolved prediction source
            include_metadata: Whether to include metadata comments

        Returns:
            Python script content
        """
        import nirs4all

        self._require_portable_script_pipeline(resolved.minimal_pipeline)

        # Collect artifacts
        artifacts_data = {}
        step_info = {}
        # Track substep counters for multiple artifacts per step
        step_substep_counter = {}

        artifact_keys: dict[str, str] = {}
        steps = {step.step_index: step for step in resolved.trace.steps} if resolved.trace else {}
        step_indices = set(steps)
        if not steps and resolved.artifact_provider is not None:
            step_indices = set(getattr(resolved.artifact_provider, "artifact_map", {}))
        chain_id = resolved.target_model.get("chain_id")
        chain = self.store.get_chain(chain_id) if self.store is not None and chain_id else None
        fold_by_id = {aid: str(fold).removeprefix("fold_") for fold, aid in (chain.get("fold_artifacts") or {}).items()} if chain else {}

        if resolved.artifact_provider:
            for step_index in sorted(step_indices):
                step = steps.get(step_index)
                artifacts = resolved.artifact_provider.get_artifacts_for_step(step_index)

                for artifact_id, artifact_obj in artifacts:
                    artifact_bytes = self._serialize_artifact(artifact_obj)
                    encoded = base64.b64encode(artifact_bytes).decode('ascii')

                    # Parse fold info from artifact_id
                    parts = artifact_id.split(":")
                    fold_part = parts[-1].removeprefix("fold_") if len(parts) >= 2 else "all"
                    if step_index == resolved.model_step_index and artifact_id in fold_by_id:
                        fold_part = fold_by_id[artifact_id]

                    if fold_part != "all":
                        key = f"step_{step_index}_fold{fold_part}"
                    else:
                        # Handle multiple artifacts per step (e.g., feature_augmentation)
                        base_key = f"step_{step_index}"
                        if base_key in artifacts_data:
                            # Multiple artifacts for same step - use substep counter
                            if step_index not in step_substep_counter:
                                step_substep_counter[step_index] = 1
                            else:
                                step_substep_counter[step_index] += 1
                            key = f"step_{step_index}_sub{step_substep_counter[step_index]}"
                        else:
                            key = base_key

                    artifacts_data[key] = encoded
                    artifact_keys[artifact_id] = key

                    if step_index not in step_info:
                        step_info[step_index] = {
                            "operator_type": step.operator_type if step else ("model" if step_index == resolved.model_step_index else "transform"),
                            "operator_class": step.operator_class if step else type(artifact_obj).__name__,
                        }
                        if step is None and 0 < step_index <= len(resolved.minimal_pipeline):
                            config = resolved.minimal_pipeline[step_index - 1]
                            if isinstance(config, dict) and "y_processing" in config:
                                step_info[step_index]["operator_type"] = "y_processing"

        if not artifacts_data:
            raise ValueError("No fitted artifacts available for portable export")
        source_artifact_keys: dict[int, dict[int, list[str]]] = {}
        for (idx, source), artifacts in getattr(resolved.artifact_provider, "source_artifact_map", {}).items():
            source_artifact_keys.setdefault(idx, {})[source] = [artifact_keys[aid] for aid, _ in artifacts]

        # Generate fold weights
        fold_weights_code = ""
        fold_weights_code = repr(resolved.fold_weights) if resolved.fold_weights else "{}"

        # Build script
        script = self._build_portable_script_template(
            artifacts_data=artifacts_data,
            step_info=step_info,
            fold_weights=fold_weights_code,
            model_step_index=resolved.model_step_index,
            preprocessing_chain=resolved.get_preprocessing_chain(),
            pipeline_uid=resolved.pipeline_uid,
            nirs4all_version=getattr(nirs4all, '__version__', 'unknown'),
            created_at=datetime.now(UTC).isoformat(),
            include_metadata=include_metadata,
            source_artifact_keys=source_artifact_keys,
        )

        return script

    def _build_portable_script_template(
        self,
        artifacts_data: dict[str, str],
        step_info: dict[int, dict[str, str]],
        fold_weights: str,
        model_step_index: int | None,
        preprocessing_chain: str,
        pipeline_uid: str,
        nirs4all_version: str,
        created_at: str,
        include_metadata: bool,
        source_artifact_keys: dict[int, dict[int, list[str]]] | None = None,
    ) -> str:
        """Build the portable script from template.

        Args:
            artifacts_data: Mapping of artifact keys to base64 data
            step_info: Mapping of step index to operator info
            fold_weights: Fold weights as Python code
            model_step_index: Index of model step
            preprocessing_chain: Summary of preprocessing
            pipeline_uid: Pipeline UID
            nirs4all_version: nirs4all version used
            created_at: Creation timestamp
            include_metadata: Whether to include metadata
            source_artifact_keys: Per-step source indices and their embedded artifact keys.

        Returns:
            Complete script content
        """
        # Format artifacts as Python dict literal
        artifacts_lines = []
        for key, data in artifacts_data.items():
            # Split long base64 strings for readability
            if len(data) > 100:
                artifacts_lines.append(f'    "{key}": (')
                # Split into lines of ~80 chars
                for i in range(0, len(data), 80):
                    chunk = data[i:i + 80]
                    artifacts_lines.append(f'        "{chunk}"')
                artifacts_lines.append('    ),')
            else:
                artifacts_lines.append(f'    "{key}": "{data}",')

        artifacts_dict_str = "{\n" + "\n".join(artifacts_lines) + "\n}"

        # Format step info
        step_info_lines = []
        for idx, info in sorted(step_info.items()):
            step_info_lines.append(
                f'    {idx}: {{"operator_type": "{info["operator_type"]}", '
                f'"operator_class": "{info["operator_class"]}"}}'
            )
        step_info_str = "{\n" + ",\n".join(step_info_lines) + "\n}"

        # Standalone scripts must use the same label and fold semantics as
        # the installed reader without requiring an import of the SDK.
        from importlib.resources import files

        fitted_folds = files("nirs4all.data").joinpath("fitted_folds.py").read_text(encoding="utf-8")
        script = f'''#!/usr/bin/env python3
"""
Standalone prediction script generated by nirs4all.
Requires only numpy and joblib for execution.

Original pipeline UID: {pipeline_uid}
Preprocessing chain: {preprocessing_chain}
Generated from nirs4all version: {nirs4all_version}
Created: {created_at}
"""

from __future__ import annotations

import base64
import io
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

try:
    import joblib
except ImportError:
    raise ImportError(
        "joblib is required for loading artifacts. "
        "Install with: pip install joblib"
    )

# =============================================================================
# Embedded Artifacts (base64 encoded)
# =============================================================================

ARTIFACTS: Dict[str, str] = {artifacts_dict_str}

STEP_INFO: Dict[int, Dict[str, str]] = {step_info_str}

FOLD_WEIGHTS: Dict[int, float] = {fold_weights}

MODEL_STEP_INDEX: Optional[int] = {model_step_index}
SOURCE_ARTIFACT_KEYS = {source_artifact_keys or {}}

# =============================================================================
# Artifact Loading
# =============================================================================

def load_artifact(key: str) -> Any:
    """Load an artifact from embedded base64 data.

    Args:
        key: Artifact key (e.g., "step_1" or "step_4_fold0")

    Returns:
        Deserialized artifact object
    """
    if key not in ARTIFACTS:
        raise KeyError(f"Artifact not found: {{key}}")

    data = ARTIFACTS[key]

    # Handle multi-line strings
    if isinstance(data, tuple):
        data = "".join(data)

    decoded = base64.b64decode(data)
    buffer = io.BytesIO(decoded)
    return joblib.load(buffer)

def get_step_artifacts(step_index: int) -> List[Tuple[str, Any]]:
    """Get all artifacts for a step.

    Args:
        step_index: Step index to get artifacts for

    Returns:
        List of (key, artifact) tuples
    """
    prefix = f"step_{{step_index}}"
    results = []

    for key in ARTIFACTS:
        # Match step_N, step_N_foldM, or step_N_subM
        if key == prefix or key.startswith(f"{{prefix}}_fold") or key.startswith(f"{{prefix}}_sub"):
            results.append((key, load_artifact(key)))

    return results

def get_fold_artifacts(step_index: int) -> List[Tuple[int, Any]]:
    """Get fold-specific artifacts for a step.

    Args:
        step_index: Step index

    Returns:
        List of (fold_id, artifact) tuples sorted by fold_id
    """
    results = []

    for suffix in ("final", "all"):
        single_key = f"step_{{step_index}}_fold{{suffix}}"
        if single_key in ARTIFACTS:
            return [(0, load_artifact(single_key))]
    for key in ARTIFACTS:
        if key.startswith(f"step_{{step_index}}_fold"):
            fold_id = int(key.split("_fold")[1])
            results.append((fold_id, load_artifact(key)))

    return sorted(results, key=lambda x: x[0])

# =============================================================================
# Prediction Logic
# =============================================================================

{fitted_folds}

def _apply_y_inverse_transform(y_pred: np.ndarray, y_processing_step_idx: Optional[int]) -> np.ndarray:
    """Apply inverse transform to predictions if y_processing was used.

    Args:
        y_pred: Model predictions (possibly in scaled space)
        y_processing_step_idx: Step index of y_processing transformer, or None

    Returns:
        Predictions in original scale (inverse transformed if applicable)
    """
    if y_processing_step_idx is None:
        return y_pred

    # Get the y_processing transformer
    step_artifacts = get_step_artifacts(y_processing_step_idx)

    if not step_artifacts:
        return y_pred

    # Apply inverse_transform from each y_processing artifact
    y_current = y_pred
    for _, transformer in step_artifacts:
        if hasattr(transformer, 'inverse_transform'):
            # Ensure proper shape for inverse_transform
            if y_current.ndim == 1:
                y_current = y_current.reshape(-1, 1)
                y_current = transformer.inverse_transform(y_current)
                y_current = y_current.ravel()
            else:
                y_current = transformer.inverse_transform(y_current)

    return y_current

def predict(X: np.ndarray) -> np.ndarray:
    """
    Run prediction on input data.

    This function applies the preprocessing transformers and model(s)
    embedded in this bundle to produce predictions.

    Args:
        X: Input features as numpy array, shape (n_samples, n_features)

    Returns:
        Predictions as numpy array, shape (n_samples,) or (n_samples, n_outputs)
    """
    # Process through each step
    sources = [np.asarray(source).copy() for source in X] if isinstance(X, (list, tuple)) else None
    if SOURCE_ARTIFACT_KEYS and sources is None:
        raise ValueError("This predictor requires a list of source arrays")
    X_current = X.copy() if sources is None else np.hstack(sources)
    y_processing_step_idx = None  # Track y_processing step for inverse_transform

    # Get sorted step indices
    step_indices = sorted(set(
        int(k.split("_")[1].replace("fold", "").split("_")[0])
        for k in ARTIFACTS.keys()
    ))

    for step_idx in step_indices:
        info = STEP_INFO.get(step_idx, {{}})
        op_type = info.get("operator_type", "")
        op_class = info.get("operator_class", "")

        # Handle y_processing - skip but track for inverse_transform
        if op_type == "y_processing":
            y_processing_step_idx = step_idx
            continue

        source_keys = SOURCE_ARTIFACT_KEYS.get(step_idx)
        if source_keys:
            for source_idx, keys in source_keys.items():
                for key in keys:
                    sources[source_idx] = load_artifact(key).transform(sources[source_idx])
            X_current = np.hstack(sources)
            continue

        # Check if this is the model step
        is_model_step = (
            step_idx == MODEL_STEP_INDEX or
            op_type in ("model", "meta_model") or
            any(
                k.startswith(f"step_{{step_idx}}_fold") or k == f"step_{{step_idx}}"
                for k in ARTIFACTS
                if "model" in ARTIFACTS.get(k, "").lower() or op_type == "model"
            )
        )

        # Get artifacts for this step
        step_artifacts = get_step_artifacts(step_idx)

        if is_model_step:
            # Model step - may have multiple folds
            fold_artifacts = get_fold_artifacts(step_idx)

            if fold_artifacts:
                models = [model for _, model in fold_artifacts]
                if len(models) == 1:
                    return _apply_y_inverse_transform(models[0].predict(X_current), y_processing_step_idx)
                weights = np.asarray([FOLD_WEIGHTS.get(i, 1.0) for i, _ in fold_artifacts]) if FOLD_WEIGHTS else None
                y_pred = combine_fitted_folds(models, [model.predict(X_current) for model in models], weights)
                return _apply_y_inverse_transform(y_pred, y_processing_step_idx)
            else:
                # Single model
                _, model = step_artifacts[0]
                y_pred = model.predict(X_current)
                return _apply_y_inverse_transform(y_pred, y_processing_step_idx)

        elif op_type == "feature_augmentation":
            # Feature augmentation: apply each transformer and concatenate with original
            feature_channels = [X_current]
            for key, transformer in step_artifacts:
                if hasattr(transformer, 'transform'):
                    X_transformed = transformer.transform(X_current)
                    feature_channels.append(X_transformed)
            X_current = np.hstack(feature_channels)

        else:
            # Preprocessing step - transform X
            for key, transformer in step_artifacts:
                if hasattr(transformer, 'transform'):
                    X_current = transformer.transform(X_current)
                elif hasattr(transformer, 'fit_transform'):
                    # Some transformers only have fit_transform
                    X_current = transformer.fit_transform(X_current)

    raise RuntimeError("No model step found in pipeline")

def predict_from_file(
    input_path: str,
    output_path: Optional[str] = None,
    delimiter: str = ",",
    skip_header: bool = True
) -> np.ndarray:
    """
    Load data from CSV file, run prediction, and optionally save results.

    Args:
        input_path: Path to input CSV file
        output_path: Optional path to save predictions
        delimiter: CSV delimiter
        skip_header: Whether to skip header row

    Returns:
        Predictions array
    """
    # Load input data
    skip = 1 if skip_header else 0
    X = np.loadtxt(input_path, delimiter=delimiter, skiprows=skip)

    # Run prediction
    y_pred = predict(X)

    # Save if output path provided
    if output_path:
        np.savetxt(output_path, y_pred, delimiter=delimiter)
        print(f"Predictions saved to: {{output_path}}")

    return y_pred

# =============================================================================
# Main Entry Point
# =============================================================================

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        print()
        print("Usage: python {{}} input.csv [output.csv]".format(sys.argv[0]))
        print()
        print("Arguments:")
        print("  input.csv   Input data file (CSV format)")
        print("  output.csv  Optional output file for predictions")
        sys.exit(1)

    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else None

    try:
        y_pred = predict_from_file(input_file, output_file)
        if output_file is None:
            print("Predictions:")
            print(y_pred)
    except Exception as e:
        print(f"Error: {{e}}", file=sys.stderr)
        sys.exit(1)
'''

        return script
