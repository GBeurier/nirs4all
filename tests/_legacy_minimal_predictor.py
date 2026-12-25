"""Look up fitted artifacts by trace step, branch, substep and fold."""

import contextlib
from typing import Any

from nirs4all.core.logging import get_logger
from nirs4all.pipeline.config.context import ArtifactProvider
from nirs4all.pipeline.storage.artifacts.query_service import (
    ArtifactQueryService,
    ArtifactQuerySpec,
)
from nirs4all.pipeline.storage.artifacts.types import ArtifactRecord, ArtifactType
from nirs4all.pipeline.trace import MinimalPipeline
from nirs4all.pipeline.trace.execution_trace import parse_numeric_fold_key

logger = get_logger(__name__)

class MinimalArtifactProvider(ArtifactProvider):
    """Artifact provider backed by a MinimalPipeline (V3).

    Provides artifacts from the minimal pipeline's artifact map, which
    contains StepArtifacts extracted from the execution trace.

    This provider uses V3 ArtifactRecord metadata (chain_path, branch_path,
    substep_index) instead of parsing V2-style artifact IDs.

    Attributes:
        minimal_pipeline: The source MinimalPipeline
        artifact_loader: ArtifactLoader for loading actual artifact objects
        target_sub_index: Filter artifacts by substep_index
        target_model_name: Filter artifacts by custom_name
    """

    def __init__(
        self,
        minimal_pipeline: MinimalPipeline,
        artifact_loader: Any,  # ArtifactLoader
        target_sub_index: int | None = None,
        target_model_name: str | None = None
    ):
        """Initialize minimal artifact provider.

        Args:
            minimal_pipeline: MinimalPipeline with artifact mappings
            artifact_loader: ArtifactLoader for loading artifact objects
            target_sub_index: Optional substep_index to filter model artifacts.
                              Used when a subpipeline contains multiple models
                              (e.g., [JaxMLPRegressor, nicon]) and we need to
                              load artifacts for a specific one.
            target_model_name: Optional model name to filter artifacts by.
                               Used as fallback when sub_index is not available
                               (e.g., for avg/w_avg predictions).
        """
        self.minimal_pipeline = minimal_pipeline
        self.artifact_loader = artifact_loader
        self.target_sub_index = target_sub_index
        self.target_model_name = target_model_name
        self._cache: dict[str, Any] = {}

    def _get_record(self, artifact_id: str) -> ArtifactRecord | None:
        """Get artifact record from loader.

        Args:
            artifact_id: Artifact ID to look up

        Returns:
            ArtifactRecord or None if not found
        """
        try:
            record: ArtifactRecord | None = self.artifact_loader.get_record(artifact_id)
            return record
        except (KeyError, AttributeError):
            return None

    def _get_branch_from_record(self, artifact_id: str) -> int | None:
        """Get branch index from artifact record.

        Uses ArtifactRecord.branch_path for V3 artifacts.

        Args:
            artifact_id: Artifact ID to look up

        Returns:
            First branch index (0, 1, ...) if artifact is from a branch,
            None if artifact is shared (pre-branch).
        """
        record = self._get_record(artifact_id)
        if record is None:
            return None

        if record.branch_path and len(record.branch_path) > 0:
            return record.branch_path[0]
        return None

    def _get_substep_from_record(self, artifact_id: str) -> int | None:
        """Get substep_index from artifact record.

        Uses ArtifactRecord.substep_index for V3 artifacts.

        Args:
            artifact_id: Artifact ID to look up

        Returns:
            Substep index or None if not present.
        """
        record = self._get_record(artifact_id)
        if record is None:
            return None
        return record.substep_index

    def _derive_operator_name(
        self, obj: Any, artifact_id: str, step_index: int | None = None
    ) -> str:
        """Derive operator name from object class and artifact metadata.

        Reconstructs names like "MinMaxScaler_1" from the object's class
        and the substep_index from the artifact record. For y_processing
        steps, adds "y_" prefix to match the naming convention used
        during training (e.g., "y_MinMaxScaler_1").

        Args:
            obj: The loaded artifact object.
            artifact_id: The artifact ID.
            step_index: Optional step index for checking if y_processing.

        Returns:
            Operator name in format "{ClassName}_{substep_index}" or class name.
            For y_processing steps: "y_{ClassName}_{substep_index}".
        """
        class_name = obj.__class__.__name__

        # Get substep_index from artifact record (V3 approach)
        sub_index = self._get_substep_from_record(artifact_id)

        # Check if this is a y_processing step
        is_y_processing = False
        if step_index is not None and self.minimal_pipeline:
            minimal_step = self.minimal_pipeline.get_step(step_index)
            if minimal_step and minimal_step.operator_type == "y_processing":
                is_y_processing = True

        # Build name with optional y_ prefix
        prefix = "y_" if is_y_processing else ""
        if sub_index is not None:
            return f"{prefix}{class_name}_{sub_index}"
        return f"{prefix}{class_name}"

    def get_artifact(
        self,
        step_index: int,
        fold_id: int | str | None = None
    ) -> Any | None:
        """Get a single artifact for a step.

        Args:
            step_index: 1-based step index
            fold_id: Optional fold ID for fold-specific artifacts

        Returns:
            Artifact object or None if not found
        """
        step_artifacts = self.minimal_pipeline.get_artifacts_for_step(step_index)
        if not step_artifacts:
            return None

        # Try fold-specific artifact first
        if fold_id is not None and step_artifacts.fold_artifact_ids:
            artifact_id = step_artifacts.get_fold_artifact_id(fold_id)
            if artifact_id:
                return self._load_artifact(artifact_id)

        # Try primary artifact
        if step_artifacts.primary_artifact_id:
            return self._load_artifact(step_artifacts.primary_artifact_id)

        # Try first artifact
        if step_artifacts.artifact_ids:
            return self._load_artifact(step_artifacts.artifact_ids[0])

        return None

    def get_artifacts_for_step(
        self,
        step_index: int,
        branch_path: list[int] | None = None,
        branch_id: int | None = None,
        source_index: int | None = None,
        substep_index: int | None = None
    ) -> list[tuple[str, Any]]:
        """Get all artifacts for a step (V3).

        Filters artifacts by branch using the branch_path from ArtifactRecord.
        This is critical for multisource + branching reload, where branch
        substep artifacts are lumped together in the execution trace but can
        be distinguished by their artifact records.

        Returns tuples of (operator_name, artifact_object) where operator_name
        is derived from the object class and substep_index (e.g., "MinMaxScaler_1").
        This allows transformer controllers to look up artifacts by name.

        Args:
            step_index: 1-based step index
            branch_path: Optional branch path filter (e.g., [0] for branch 0)
            branch_id: Optional branch ID filter (used when branch_path not available)
            source_index: Optional source/dataset index filter for multi-source
            substep_index: Optional substep index filter for branch substeps

        Returns:
            List of (operator_name, artifact_object) tuples
        """
        step_artifacts = self.minimal_pipeline.get_artifacts_for_step(step_index)
        if not step_artifacts:
            return []

        spec = ArtifactQuerySpec(
            step_index=step_index,
            branch_path=branch_path,
            branch_id=branch_id,
            source_index=source_index,
            substep_index=substep_index,
        )

        # Debug: log filtering params
        logger.debug(
            f"get_artifacts_for_step({step_index}): target_sub_index={self.target_sub_index}, "
            f"substep_index={substep_index}, model_step_index={self.minimal_pipeline.model_step_index}"
        )

        results = []
        for artifact_id in step_artifacts.artifact_ids:
            # Get artifact record for V3 metadata
            record = self._get_record(artifact_id)

            if record is not None and not spec.matches_record(record):
                continue

            # Filter model artifacts to only load the correct model in subpipelines
            # This is critical when a list like [JaxMLPRegressor, nicon] creates
            # artifacts with different substep_index values
            if record is not None and not ArtifactQueryService.matches_model_target(
                record,
                target_sub_index=self.target_sub_index,
                target_model_name=self.target_model_name,
            ):
                continue

            obj = self._load_artifact(artifact_id)
            if obj is not None:
                # Derive operator name from object class and artifact sub_index
                # This allows transformer controllers to look up by name
                # Pass step_index to check if y_processing (needs y_ prefix)
                operator_name = self._derive_operator_name(obj, artifact_id, step_index)
                # Get substep_index for sorting
                artifact_substep = record.substep_index if record else None
                results.append((operator_name, obj, artifact_substep))

        # Sort by substep_index to ensure artifacts are returned in the same order
        # they were created during training. This is critical for multi-source
        # pipelines with feature_augmentation where transformers are loaded
        # by index position.
        results = ArtifactQueryService.sort_by_substep(results)

        # Remove substep_index from results (keep only operator_name, obj tuples)
        final_results: list[tuple[str, Any]] = [(name, obj) for name, obj, _ in results]

        logger.debug(
            f"get_artifacts_for_step({step_index}, branch_path={branch_path}) "
            f"-> {len(final_results)} artifacts from {len(step_artifacts.artifact_ids)} total"
        )
        return final_results

    def get_fold_artifacts(
        self,
        step_index: int,
        branch_path: list[int] | None = None
    ) -> list[tuple[int, Any]]:
        """Get all fold-specific artifacts for a step.

        Filters by target_sub_index when set (for subpipelines with multiple models).
        When target_sub_index is set, looks through all artifact_ids instead of
        fold_artifact_ids because fold_artifact_ids only stores the last model's
        artifacts when multiple models exist in a subpipeline.

        Args:
            step_index: 1-based step index
            branch_path: Optional branch path filter

        Returns:
            List of (fold_id, artifact_object) tuples, sorted by fold_id
        """
        step_artifacts = self.minimal_pipeline.get_artifacts_for_step(step_index)
        if not step_artifacts:
            return []

        results = []

        # When target_sub_index is set, we need to search through all artifact_ids
        # because fold_artifact_ids gets overwritten when multiple models exist in a subpipeline
        if self.target_sub_index is not None:
            for artifact_id in step_artifacts.artifact_ids:
                record = self._get_record(artifact_id)
                if record is None:
                    continue

                # Check if this is a model artifact with matching substep_index
                is_model_artifact = record.artifact_type in (
                    ArtifactType.MODEL, ArtifactType.META_MODEL
                )
                if not is_model_artifact:
                    continue

                artifact_sub_index = record.substep_index
                if artifact_sub_index is not None and artifact_sub_index != self.target_sub_index:
                    logger.debug(
                        f"Filtering artifact {artifact_id} (substep_index={artifact_sub_index}) "
                        f"- target sub_index is {self.target_sub_index}"
                    )
                    continue

                # Extract fold_id from artifact_id (format: pipeline_uid$hash:fold_id)
                fold_id = None
                if ':' in artifact_id:
                    parts = artifact_id.rsplit(':', 1)
                    if len(parts) == 2:
                        with contextlib.suppress(ValueError):
                            fold_id = int(parts[1])

                if fold_id is None:
                    continue

                obj = self._load_artifact(artifact_id)
                if obj is not None:
                    results.append((fold_id, obj))
        else:
            # Standard case: use fold_artifact_ids
            if not step_artifacts.fold_artifact_ids:
                return []

            for fold_key, artifact_id in step_artifacts.fold_artifact_ids.items():
                numeric_fold_id = parse_numeric_fold_key(fold_key)
                if numeric_fold_id is None:
                    continue
                obj = self._load_artifact(artifact_id)
                if obj is not None:
                    results.append((numeric_fold_id, obj))

        return sorted(results, key=lambda x: x[0])

    def has_artifacts_for_step(self, step_index: int) -> bool:
        """Check if artifacts exist for a step.

        Args:
            step_index: 1-based step index

        Returns:
            True if artifacts are available for this step
        """
        step_artifacts = self.minimal_pipeline.get_artifacts_for_step(step_index)
        return step_artifacts is not None and len(step_artifacts.artifact_ids) > 0

    def get_fold_weights(self) -> dict[int, float]:
        """Get fold weights for CV ensemble averaging.

        Returns:
            Dictionary mapping fold_id to weight
        """
        return dict(self.minimal_pipeline.fold_weights or {})

    def _load_artifact(self, artifact_id: str) -> Any | None:
        """Load an artifact by ID with caching.

        Args:
            artifact_id: Artifact ID to load

        Returns:
            Loaded artifact object or None on error
        """
        if artifact_id in self._cache:
            return self._cache[artifact_id]

        try:
            obj = self.artifact_loader.load_by_id(artifact_id)
            self._cache[artifact_id] = obj
            return obj
        except (KeyError, FileNotFoundError) as e:
            logger.warning(f"Failed to load artifact {artifact_id}: {e}")
            return None
