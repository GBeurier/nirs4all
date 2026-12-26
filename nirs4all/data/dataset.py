"""
Main SpectroDataset orchestrator class.

This module contains the main facade that coordinates all dataset blocks
and provides the primary public API for users.
"""

import contextlib
import copy
import hashlib
import re
import warnings
from collections.abc import Iterable
from typing import Any, Literal

import numpy as np
from sklearn.base import TransformerMixin

from nirs4all.core.logging import get_logger
from nirs4all.core.task_type import TASK_NAMES, TaskType
from nirs4all.data._dataset import FeatureAccessor, MetadataAccessor, TargetAccessor
from nirs4all.data.features import Features
from nirs4all.data.indexer import Indexer
from nirs4all.data.metadata import Metadata
from nirs4all.data.signal_type import (
    SignalType,
    SignalTypeInput,
    detect_signal_type,
    normalize_signal_type,
)
from nirs4all.data.targets import Targets
from nirs4all.data.types import IndexDict, InputData, InputFeatures, Layout, OutputData, ProcessingList, Selector, SourceSelector, get_num_samples

logger = get_logger(__name__)

def _sha256(arrays: Iterable[np.ndarray]) -> str:
    """The SHA-256 of the bytes of these arrays, whatever their layout in memory."""
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.ascontiguousarray(array).data)
    return digest.hexdigest()


class SpectroDataset:
    """
    Main dataset facade for spectroscopy and ML/DL pipelines.

    Coordinates feature, target, and metadata management through
    specialized accessor interfaces. The primary API uses direct methods
    like dataset.x() and dataset.y() for convenience.

    Attributes:
        name (str): Dataset identifier
        features (FeatureAccessor): Feature data accessor (internal use)
        targets (TargetAccessor): Target data accessor (internal use)
        metadata_accessor (MetadataAccessor): Metadata accessor (internal use)
        folds (List[Tuple]): Cross-validation fold splits

    Examples:
        >>> # Create dataset
        >>> dataset = SpectroDataset("my_dataset")
        >>> # Add samples
        >>> dataset.add_samples(X_train, {"partition": "train"})
        >>> dataset.add_targets(y_train)
        >>> # Get data
        >>> X = dataset.x({"partition": "train"})
        >>> y = dataset.y({"partition": "train"})
    """
    def __init__(self, name: str = "Unknown_dataset"):
        """
        Initialize a new SpectroDataset.

        Args:
            name: Dataset identifier (default: "Unknown_dataset")
        """
        self._indexer = Indexer()
        self._folds: list[tuple[list[int], list[int]]] = []
        self.name = name

        # Cached content hash — invalidated on any feature mutation
        self._content_hash_cache: str | None = None

        # Signal type per source (for multi-source support)
        self._signal_types: list[SignalType] = []
        self._signal_type_forced: list[bool] = []

        # Aggregation setting for sample-level prediction aggregation
        self._aggregate_column: str | None = None
        self._aggregate_by_y: bool = False
        self._aggregate_method: str | None = None  # 'mean', 'median', or 'vote' (None = auto)
        self._aggregate_exclude_outliers: bool = False
        self._aggregate_outlier_threshold: float = 0.95

        # Repetition column - identifies sample repetitions (multiple spectra per sample)
        # This is the primary way to specify grouping for splits and score aggregation
        self._repetition: str | None = None
        self._identity_columns: dict[str, str] = {}
        # The names of the sources in the specification that IO loaded. Results and files name a source by its position.
        self.source_ids: list[str] = []

        # Metadata column that holds the ``groups`` passed with in-memory arrays.
        # Group splitters use it. Other splitters need ``group_by``.
        self._groups_column: str | None = None

        # NaN tracking flag — set to True when the dataset may contain NaN
        # (e.g., loaded with na_policy="ignore" or after a transform introduces NaN).
        # Controllers check this flag to decide whether to run the runtime NaN guard.
        self._may_contain_nan: bool = False
        # The bands of each source, if some were removed or their names are uncertain (see ``nirs4all.data.bands``).
        self._removed_bands: list[dict[str, Any]] | None = None

        # Initialize internal blocks
        _features_block = Features()
        _targets_block = Targets()
        _metadata_block = Metadata()

        # Create accessors (internal use, not primary API)
        self._feature_accessor = FeatureAccessor(self._indexer, _features_block)
        self._target_accessor = TargetAccessor(self._indexer, _targets_block)
        self._metadata_accessor = MetadataAccessor(self._indexer, _metadata_block)

        self._features = _features_block
        self._targets = _targets_block
        self._metadata = _metadata_block

    # ========== PRIMARY API: Feature Methods ==========

    def x(self, selector: Selector, layout: Layout = "2d", concat_source: bool = True, include_augmented: bool = True, include_excluded: bool = False) -> OutputData:
        """
        Get feature data with automatic augmented sample aggregation.

        Args:
            selector: Filter criteria (partition, group, branch, etc.)
            layout: Output layout ("2d" or "3d")
            concat_source: If True, concatenate multiple sources along feature axis
            include_augmented: If True, include augmented versions of selected samples.
                             If False, return only base samples (origin=null).
                             Default True.
            include_excluded: If True, include samples marked as excluded.
                            If False (default), exclude samples marked as excluded=True.
                            Use True when transforming ALL features (e.g., preprocessing).

        Returns:
            Feature data array(s)

        Example:
            >>> # Get all train samples (base + augmented)
            >>> X_train = dataset.x({"partition": "train"})
            >>> # Get only base train samples (for splitting)
            >>> X_base = dataset.x({"partition": "train"}, include_augmented=False)
            >>> # Get all features including excluded (for transformations)
            >>> X_all = dataset.x({"partition": "train"}, include_excluded=True)
        """
        return self._feature_accessor.x(selector, layout, concat_source, include_augmented, include_excluded)

    def x_rows(self, sample_ints: list[int], layout: Layout = "2d", concat_source: bool = True) -> OutputData:
        """
        Get feature data for an EXACT set of stored rows, addressed by their own sample int.

        Unlike :meth:`x`, this bypasses the two-phase base-keyed selection: each sample int
        (base OR augmented) addresses its own storage row directly, and rows are returned in
        request order. It serves views whose ids may include
        augmented children, which the base-keyed ``x`` path filters out.

        Args:
            sample_ints: Stored-row sample ints to retrieve, in the desired output order.
            layout: Output layout ("2d" or "3d").
            concat_source: If True, concatenate multiple sources along the feature axis.

        Returns:
            Feature data array(s), one row per requested sample int, in request order.

        Example:
            >>> # Materialize a train view containing base + augmented rows, in a given order
            >>> X = dataset.x_rows([0, 6, 7, 1, 8, 9])
        """
        return self._feature_accessor.x_rows(sample_ints, layout, concat_source)

    # def x_train(self, layout: Layout = "2d", concat_source: bool = True) -> OutputData:
    #     selector = {"partition": "train"}
    #     return self.x(selector, layout, concat_source)

    # def x_test(self, layout: Layout = "2d", concat_source: bool = True) -> OutputData:
    #     selector = {"partition": "test"}
    #     return self.x(selector, layout, concat_source)

    def y(self, selector: Selector, include_augmented: bool = True, include_excluded: bool = False) -> np.ndarray:
        """
        Get target data - automatically maps augmented samples to their origin for y values.

        Args:
            selector: Filter criteria (partition, group, branch, etc.)
            include_augmented: If True, include augmented versions of selected samples.
                             Augmented samples are automatically mapped to their origin's y value.
                             If False, return only base samples.
                             Default True.
            include_excluded: If True, include samples marked as excluded.
                            If False (default), exclude samples marked as excluded=True.
                            Use True when transforming ALL targets (e.g., y_processing).

        Returns:
            Target values array

        Example:
            >>> # Get all train targets (base + augmented, with mapping)
            >>> y_train = dataset.y({"partition": "train"})
            >>> # Get only base train targets (for splitting)
            >>> y_base = dataset.y({"partition": "train"}, include_augmented=False)
            >>> # Get all targets including excluded (for y_processing)
            >>> y_all = dataset.y({"partition": "train"}, include_excluded=True)
        """
        return self._target_accessor.y(selector, include_augmented, include_excluded)

    def add_samples(self,
                    data: InputData,
                    indexes: IndexDict | None = None,
                    headers: list[str] | list[list[str]] | None = None,
                    header_unit: str | list[str] | None = None) -> None:
        """
        Add feature samples to the dataset.

        Args:
            data: Feature data (single or multi-source)
            indexes: Optional index dictionary (partition, group, branch, fold)
            headers: Feature headers (wavelengths, feature names)
            header_unit: Unit type for headers ("cm-1", "nm", "none", "text", "index")
        """
        self._feature_accessor.add_samples(data, indexes, headers, header_unit)
        self._invalidate_content_hash()

    def add_samples_batch(self,
                          data: np.ndarray | list[np.ndarray],
                          indexes_list: list[IndexDict]) -> None:
        """
        Add multiple samples in a single batch operation - O(N) instead of O(N²).

        This method is optimized for bulk insertion of augmented samples. It performs
        only one array concatenation and one indexer append, making it dramatically
        faster than calling add_samples() in a loop.

        Args:
            data: 3D array of shape (n_samples, n_processings, n_features) for single source,
                  or list of 3D arrays for multi-source datasets.
            indexes_list: List of index dictionaries, one per sample.

        Example:
            >>> # Batch add 100 augmented samples
            >>> data = np.random.rand(100, 2, 500)
            >>> indexes = [{"partition": "train", "origin": i, "augmentation": "noise"} for i in range(100)]
            >>> dataset.add_samples_batch(data, indexes)
        """
        self._feature_accessor.add_samples_batch(data, indexes_list)
        self._invalidate_content_hash()

    def add_features(self,
                     features: InputFeatures,
                     processings: ProcessingList,
                     source: int = -1) -> None:
        """Add processed feature versions to existing data."""
        self._feature_accessor.add_features(features, processings, source)
        self._invalidate_content_hash()

    def replace_features(self,
                         source_processings: ProcessingList,
                         features: InputFeatures,
                         processings: ProcessingList,
                         source: int = -1) -> None:
        """Replace existing processed features with new versions."""
        self._feature_accessor.replace_features(source_processings, features, processings, source)
        self._invalidate_content_hash()

    def update_features(self,
                        source_processings: ProcessingList,
                        features: InputFeatures,
                        processings: ProcessingList,
                        source: int = -1) -> None:
        """Update existing processed features."""
        self._feature_accessor.update_features(source_processings, features, processings, source)
        self._invalidate_content_hash()

    def add_merged_features(
        self,
        features: np.ndarray,
        processing_name: str = "merged",
        source: int = 0,
        processing_names: list[str] | None = None
    ) -> None:
        """Add merged features from branch merge operations.

        This method is used by MergeController to store the output of
        branch merging operations. The merged features REPLACE all existing
        processings to become the new feature set for subsequent steps.

        Args:
            features: Feature array to store:
                - 2D array of shape (n_samples, n_features): flattened features
                - 3D array of shape (n_samples, n_processings, n_features):
                  features with preserved preprocessing dimension
            processing_name: Name for the merged processing (default: "merged").
                Used when features is 2D (single processing).
            source: Target source index (default: 0, first source).
            processing_names: Optional list of processing names for 3D features.
                If not provided, generates names like "merged_0", "merged_1", etc.

        Raises:
            ValueError: If features is not 2D or 3D, or sample count doesn't match.

        Example:
            >>> # 2D merged features (flattened)
            >>> merged = np.concatenate([branch0_features, branch1_features], axis=1)
            >>> dataset.add_merged_features(merged, "merged_snv_msc")
            >>>
            >>> # 3D merged features (preserved preprocessing dimension)
            >>> merged_3d = np.stack([snv_features, msc_features], axis=1)
            >>> dataset.add_merged_features(merged_3d, processing_names=["snv", "msc"])
        """
        if features.ndim not in (2, 3):
            raise ValueError(
                f"Merged features must be 2D or 3D array, got {features.ndim}D"
            )

        n_samples = features.shape[0]
        if n_samples != self.num_samples:
            raise ValueError(
                f"Sample count mismatch: got {n_samples} samples, "
                f"expected {self.num_samples}"
            )

        # Determine processing names based on array dimensionality
        if features.ndim == 2:
            processings = [processing_name]
        else:  # 3D array
            n_processings = features.shape[1]
            if processing_names is not None:
                if len(processing_names) != n_processings:
                    raise ValueError(
                        f"processing_names length ({len(processing_names)}) must match "
                        f"number of processings ({n_processings})"
                    )
                processings = processing_names
            else:
                # Generate default processing names
                processings = [f"{processing_name}_{i}" for i in range(n_processings)]

        # Replace ALL existing processings with the merged features
        # This effectively "resets" the feature storage to just the merged output
        self._feature_accessor.reset_features(
            features=features,
            processings=processings,
            source=source
        )
        self._invalidate_content_hash()

    def keep_sources(self, source_indices: int | list[int]) -> None:
        """Keep only specified sources, removing all others.

        Used after merge operations with output_as="features" to consolidate
        to a single source. This is called automatically by MergeController
        when output_as="features" is used.

        Args:
            source_indices: Single source index or list of source indices to keep.

        Raises:
            ValueError: If source indices are invalid.

        Example:
            >>> # After merge with output_as="features", keep only source 0
            >>> dataset.keep_sources(0)
        """
        self._feature_accessor.keep_sources(source_indices)
        self._invalidate_content_hash()

    def with_bands(self, columns: list[list[int]], bands: list[dict[str, Any]] | None) -> "SpectroDataset":
        """Return a copy that keeps these feature columns of each source, in this order.

        Args:
            columns: The columns to keep, for each source.
            bands: The bands that the kept columns hold (see ``nirs4all.data.bands``).
        """
        moved = copy.deepcopy(self)
        for source, order in zip(moved._features.sources, columns, strict=True):
            headers = source.headers
            source._storage.reset_data(source._storage.array[:, :, order])
            if headers is not None:
                source._header_mgr._headers = [headers[column] for column in order]
        moved._removed_bands = bands
        moved._invalidate_content_hash()
        return moved

    def with_sources(self, order: list[int]) -> "SpectroDataset":
        """Return a copy with its sources in this order."""
        moved = copy.deepcopy(self)
        for owner, name in ((moved._features, "sources"), (moved, "source_ids"), (moved, "_signal_types"), (moved, "_signal_type_forced"), (moved, "_removed_bands")):
            values = getattr(owner, name)
            if values and len(values) == len(order):
                setattr(owner, name, [values[index] for index in order])
        moved._invalidate_content_hash()
        return moved

    def get_merged_features(
        self,
        processing_name: str = "merged",
        source: int = 0,
        selector: Selector | None = None
    ) -> np.ndarray:
        """Get merged features by processing name.

        Retrieves features that were added via add_merged_features().
        Since merged features replace all existing processings, this
        returns the features for the single merged processing.

        Args:
            processing_name: Name of the merged processing (default: "merged").
            source: Source index to get features from (default: 0).
            selector: Optional sample filter.

        Returns:
            2D array of merged features (n_samples, n_merged_features).

        Raises:
            ValueError: If the processing name doesn't exist.

        Example:
            >>> X_merged = dataset.get_merged_features("merged_snv_msc")
            >>> print(X_merged.shape)  # (n_samples, n_merged_features)
        """
        # Verify the processing exists
        processings = self.features_processings(source)
        if processing_name not in processings:
            raise ValueError(
                f"Processing '{processing_name}' not found. "
                f"Available: {processings}"
            )

        # Get features with processing filter using selector
        if selector is None:
            selector = {}

        # Use the x() method to get features
        # Since add_merged_features replaces all processings, there's only
        # one processing now, so we can just return all features
        X = self.x(
            selector=selector,
            layout="2d",
            concat_source=True,
            include_augmented=False,
            include_excluded=False
        )

        assert isinstance(X, np.ndarray)  # concat_source=True guarantees single array
        return X

    def augment_samples(self,
                        data: InputData,
                        processings: ProcessingList,
                        augmentation_id: str,
                        selector: Selector | None = None,
                        count: int | list[int] = 1) -> list[int]:
        """Create augmented versions of existing samples."""
        result = self._feature_accessor.augment_samples(data, processings, augmentation_id, selector, count)
        self._invalidate_content_hash()
        return result

    def features_processings(self, src: int) -> list[str]:
        """Get processing names for a source."""
        return self._feature_accessor.processing_names(src)

    def headers(self, src: int) -> list[str] | None:
        """Get feature headers for a source."""
        return self._feature_accessor.headers(src)

    def header_unit(self, src: int = 0) -> str:
        """
        Get the unit type of headers for a data source.

        Args:
            src: Source index

        Returns:
            Unit string: "cm-1", "nm", "none", "text", "index"
        """
        return self._feature_accessor.header_unit(src)

    def header_unit_recorded(self, src: int = 0) -> bool:
        """
        Whether the header unit of a source was declared explicitly.

        ``header_unit`` falls back to ``"cm-1"`` when no unit was supplied;
        consumers that must not invent physical units check this first.

        Args:
            src: Source index

        Returns:
            True when the unit was supplied rather than defaulted.
        """
        return self._feature_accessor.header_unit_recorded(src)

    def float_headers(self, src: int = 0) -> np.ndarray:
        """
        Get headers as float array.

        WARNING: This method assumes headers are numeric and doesn't handle unit conversion.
        Use wavelengths_cm1() or wavelengths_nm() for wavelength data.

        Args:
            src: Source index

        Returns:
            Headers converted to float array

        Raises:
            ValueError: If headers cannot be converted to float
        """
        return self._feature_accessor.float_headers(src)

    def wavelengths_cm1(self, src: int = 0) -> np.ndarray:
        """
        Get wavelengths in cm⁻¹ (wavenumber), converting from nm if needed.

        Args:
            src: Source index

        Returns:
            Wavelengths in cm⁻¹ as float array

        Raises:
            ValueError: If headers cannot be converted to wavelengths
        """
        return self._feature_accessor.wavelengths_cm1(src)

    def wavelengths_nm(self, src: int = 0) -> np.ndarray:
        """
        Get wavelengths in nm, converting from cm⁻¹ if needed.

        Args:
            src: Source index

        Returns:
            Wavelengths in nm as float array

        Raises:
            ValueError: If headers cannot be converted to wavelengths
        """
        return self._feature_accessor.wavelengths_nm(src)

    # ========== Signal Type Management ==========

    def signal_type(self, src: int = 0) -> SignalType:
        """
        Get the signal type for a data source.

        If not set, attempts auto-detection based on value ranges and
        optionally wavelength band analysis.

        Args:
            src: Source index (default: 0)

        Returns:
            SignalType enum value

        Example:
            >>> signal = dataset.signal_type(0)
            >>> if signal == SignalType.REFLECTANCE:
            ...     dataset.convert_to_absorbance(0)
        """
        # Ensure signal type list is initialized for this source
        self._ensure_signal_type_initialized(src)

        # Return cached value if forced or already detected
        if self._signal_type_forced[src] or self._signal_types[src] != SignalType.AUTO:
            return self._signal_types[src]

        # Auto-detect
        detected, confidence, reason = self._detect_signal_type(src)
        if confidence >= 0.5:
            self._signal_types[src] = detected
        else:
            self._signal_types[src] = SignalType.UNKNOWN

        return self._signal_types[src]

    def set_signal_type(
        self,
        signal_type: SignalTypeInput,
        src: int = 0,
        forced: bool = True
    ) -> None:
        """
        Set the signal type for a data source.

        Args:
            signal_type: Signal type (string or SignalType enum)
            src: Source index (default: 0)
            forced: If True, prevents auto-detection from overriding (default: True)

        Example:
            >>> dataset.set_signal_type("absorbance", src=0)
            >>> dataset.set_signal_type(SignalType.REFLECTANCE_PERCENT, src=1)
        """
        self._ensure_signal_type_initialized(src)
        self._signal_types[src] = normalize_signal_type(signal_type)
        self._signal_type_forced[src] = forced

    def detect_signal_type(
        self,
        src: int = 0,
        force_redetect: bool = False
    ) -> tuple[SignalType, float, str]:
        """
        Detect signal type using heuristics.

        Uses value range analysis and optionally wavelength band direction
        to determine the most likely signal type.

        Args:
            src: Source index (default: 0)
            force_redetect: If True, ignores cached/forced values and re-runs detection

        Returns:
            Tuple of (SignalType, confidence, reason_string)

        Example:
            >>> signal_type, confidence, reason = dataset.detect_signal_type()
            >>> print(f"Detected {signal_type.value} ({confidence:.0%}): {reason}")
        """
        if not force_redetect:
            self._ensure_signal_type_initialized(src)
            if self._signal_type_forced[src]:
                return self._signal_types[src], 1.0, "User-specified"

        return self._detect_signal_type(src)

    def _detect_signal_type(self, src: int) -> tuple[SignalType, float, str]:
        """Internal detection logic."""
        if self._feature_accessor.num_samples == 0:
            return SignalType.UNKNOWN, 0.0, "No data available"

        # Get raw features for detection
        spectra = self.x({"partition": "train"}, layout="2d", concat_source=False)
        if isinstance(spectra, list):
            spectra = spectra[src] if src < len(spectra) else spectra[0]

        # Get wavelengths if available
        wavelengths = None
        wavelength_unit = "nm"
        try:
            unit = self.header_unit(src)
            headers = self.headers(src)
            if unit in ("nm", "cm-1") and headers is not None and len(headers) > 0:
                wavelengths = self.wavelengths_nm(src) if unit == "nm" else self.wavelengths_cm1(src)
                wavelength_unit = unit
        except (ValueError, IndexError, TypeError):
            pass

        return detect_signal_type(spectra, wavelengths, wavelength_unit)

    def _ensure_signal_type_initialized(self, src: int) -> None:
        """Ensure signal type lists are large enough for the given source."""
        while len(self._signal_types) <= src:
            self._signal_types.append(SignalType.AUTO)
        while len(self._signal_type_forced) <= src:
            self._signal_type_forced.append(False)

    @property
    def signal_types(self) -> list[SignalType]:
        """
        Get signal types for all sources.

        Returns:
            List of SignalType values, one per source
        """
        # Ensure all sources are initialized
        for src in range(self._feature_accessor.num_sources):
            self._ensure_signal_type_initialized(src)
        return self._signal_types[:self._feature_accessor.num_sources]

    # ========== NaN Tracking ==========

    @property
    def has_nan(self) -> bool:
        """Check whether any source X array or the target y array contains NaN.

        Iterates over all feature sources and all processings within each source,
        then checks the target array. Returns ``True`` as soon as any NaN is found.

        Returns:
            True if any X or y data contains NaN, False otherwise.

        Example:
            >>> if dataset.has_nan:
            ...     print("Dataset contains NaN values")
        """
        # Check feature arrays across all sources
        for source in self._features.sources:
            arr = source._storage.array  # 3D: (samples, processings, features)
            if arr.size > 0 and np.isnan(arr).any():
                return True

        # Check target arrays
        for _processing_name, y_arr in self._targets._data.items():
            if y_arr is not None and y_arr.size > 0:
                try:
                    if np.isnan(y_arr).any():
                        return True
                except (TypeError, ValueError):
                    # Non-numeric target arrays (e.g., string labels) cannot contain NaN
                    pass

        return False

    @property
    def nan_summary(self) -> dict[str, Any]:
        """Return per-source NaN statistics for features and targets.

        Provides a detailed breakdown of NaN presence across all feature sources
        and the target array. Useful for diagnostics before deciding on a NaN
        handling strategy.

        Returns:
            Dict with keys:
                - ``sources``: list of per-source dicts, each containing:
                    - ``source``: source index
                    - ``nan_cells``: total number of NaN cells in the source
                    - ``nan_samples``: number of samples with at least one NaN
                    - ``nan_features``: number of features with at least one NaN
                    - ``total_samples``: total number of samples
                    - ``total_features``: total number of features
                - ``y_nan``: number of NaN values in the primary target array
                - ``has_nan``: overall boolean (True if any NaN exists)

        Example:
            >>> summary = dataset.nan_summary
            >>> for src in summary["sources"]:
            ...     if src["nan_cells"] > 0:
            ...         print(f"Source {src['source']}: {src['nan_cells']} NaN cells")
        """
        sources_info: list[dict[str, Any]] = []
        any_nan = False

        for src_idx, source in enumerate(self._features.sources):
            arr = source._storage.array  # 3D: (samples, processings, features)
            n_samples = arr.shape[0]
            n_features = arr.shape[2] if arr.ndim == 3 else (arr.shape[1] if arr.ndim == 2 else 0)

            if arr.size == 0:
                sources_info.append({
                    "source": src_idx,
                    "nan_cells": 0,
                    "nan_samples": 0,
                    "nan_features": 0,
                    "total_samples": n_samples,
                    "total_features": n_features,
                })
                continue

            nan_mask = np.isnan(arr)
            nan_cells = int(nan_mask.sum())

            # A sample has NaN if any cell across all processings and features is NaN
            nan_samples = int(nan_mask.any(axis=(1, 2)).sum()) if arr.ndim == 3 else int(nan_mask.any(axis=1).sum())

            # A feature has NaN if any cell across all samples and processings is NaN
            nan_features = int(nan_mask.any(axis=(0, 1)).sum()) if arr.ndim == 3 else int(nan_mask.any(axis=0).sum())

            if nan_cells > 0:
                any_nan = True

            sources_info.append({
                "source": src_idx,
                "nan_cells": nan_cells,
                "nan_samples": nan_samples,
                "nan_features": nan_features,
                "total_samples": n_samples,
                "total_features": n_features,
            })

        # Check targets
        y_nan = 0
        y_arr = self._targets._data.get("numeric")
        if y_arr is not None and y_arr.size > 0:
            try:
                y_nan = int(np.isnan(y_arr).sum())
                if y_nan > 0:
                    any_nan = True
            except (TypeError, ValueError):
                pass

        return {
            "sources": sources_info,
            "y_nan": y_nan,
            "has_nan": any_nan,
        }

    # ========== Aggregation Settings ==========

    @property
    def identity_columns(self) -> dict[str, str]:
        """Return the declared IO identity roles and their resolved metadata columns."""
        return self._identity_columns.copy()

    def set_identity_columns(
        self, *, sample_id: str | None = None, observation_id: str | None = None,
        group_id: str | None = None, repetition_id: str | None = None,
    ) -> None:
        """Bind identity roles to existing metadata columns after materialization."""
        roles = {"sample_id": sample_id, "observation_id": observation_id, "group_id": group_id, "repetition_id": repetition_id}
        columns = {role: column for role, column in roles.items() if column is not None}
        for role, column in columns.items():
            if not isinstance(column, str) or not column or column not in self.metadata_columns:
                raise ValueError(f"Unknown metadata column {column!r} for identity role {role}")
        self._identity_columns = columns

    @property
    def groups_column(self) -> str | None:
        """The metadata column of the groups that every fold keeps whole: the ``groups`` given with arrays, or the ``group_id`` of an IO specification."""
        return self._groups_column or self._identity_columns.get("group_id")

    @property
    def specimen_column(self) -> str | None:
        """The declared ``sample_id`` column when it names specimens, which can have several scans, and not rows.

        Names that are unique in each partition name rows: numbers can restart in the test file.
        """
        column = self._identity_columns.get("sample_id")
        if column is None or column == self._identity_columns.get("observation_id"):
            return None
        if "observation_id" in self._identity_columns:
            return column
        for partition in self._indexer.uniques("partition"):
            names = self.metadata_column(column, {"partition": partition}, include_augmented=False).tolist()
            if len(set(names)) < len(names):
                return column
        return None

    @property
    def repetition(self) -> str | None:
        """
        Get the column name identifying sample repetitions.

        Repetition is a fundamental NIRS concept: multiple spectral measurements
        of the same physical sample. This column is used for:
        - Automatic grouping in cross-validation splits (prevent data leakage)
        - Score aggregation (combine predictions per physical sample)

        Returns:
            Column name (metadata column), or None if not set.

        Example:
            >>> dataset.repetition
            'Sample_ID'  # Splits will automatically group by this column
        """
        if self._repetition is not None:
            return self._repetition
        # A scan label (repetition_id) identifies a measurement within a specimen.
        # Only the specimen key may bind multiple observation rows together.
        return self.specimen_column

    def set_repetition(self, column: str | None) -> None:
        """
        Set the column name identifying sample repetitions.

        When set, cross-validation splits will automatically group by this column
        to prevent data leakage (same physical sample in train and validation).

        Args:
            column: Metadata column name identifying repetitions (e.g., 'Sample_ID'),
                   or None to disable repetition grouping.

        Example:
            >>> dataset.set_repetition('Sample_ID')
        """
        if column is not None and column not in self.metadata_columns and self._metadata.num_rows > 0:
            from nirs4all.core.logging import get_logger
            logger = get_logger(__name__)
            logger.warning(
                    f"Repetition column '{column}' not found in metadata. "
                    f"Available columns: {self.metadata_columns}"
                )
        self._repetition = column

    @property
    def repetition_groups(self) -> dict[Any, list[int]]:
        """
        Get sample groups by repetition column.

        Returns a mapping from each unique repetition value (sample ID) to
        the list of row indices that share that value (repetitions).

        Returns:
            Dict mapping group keys (sample IDs) to lists of row indices.
            Empty dict if no repetition column is set.

        Example:
            >>> dataset.set_repetition('Sample_ID')
            >>> groups = dataset.repetition_groups
            >>> # {'sample_001': [0, 1, 2, 3], 'sample_002': [4, 5, 6, 7], ...}
        """
        if not self._repetition:
            return {}
        return self._get_sample_groups(self._repetition)

    @property
    def repetition_stats(self) -> dict[str, Any]:
        """
        Get statistics about repetition counts.

        Provides summary statistics about how many repetitions (spectral
        measurements) exist per unique sample.

        Returns:
            Dict with keys:
                - n_groups: Number of unique samples
                - min: Minimum repetitions per sample
                - max: Maximum repetitions per sample
                - mean: Average repetitions per sample
                - std: Standard deviation of repetition counts
                - is_variable: True if samples have different numbers of repetitions
            Empty dict with zeros if no repetition column is set.

        Example:
            >>> stats = dataset.repetition_stats
            >>> print(f"{stats['n_groups']} samples with {stats['mean']:.1f} reps each")
            >>> if stats['is_variable']:
            ...     print(f"Warning: variable counts ({stats['min']}-{stats['max']})")
        """
        if not self._repetition:
            return {
                "n_groups": 0,
                "min": 0,
                "max": 0,
                "mean": 0.0,
                "std": 0.0,
                "is_variable": False
            }

        groups = self.repetition_groups
        if not groups:
            return {
                "n_groups": 0,
                "min": 0,
                "max": 0,
                "mean": 0.0,
                "std": 0.0,
                "is_variable": False
            }

        counts = [len(v) for v in groups.values()]
        return {
            "n_groups": len(groups),
            "min": min(counts),
            "max": max(counts),
            "mean": float(np.mean(counts)),
            "std": float(np.std(counts)),
            "is_variable": len(set(counts)) > 1
        }

    @property
    def aggregate(self) -> str | None:
        """
        Get the aggregation setting for sample-level prediction aggregation.

        Returns:
            - None: No aggregation
            - 'y': Aggregate by target values (y_true)
            - str: Aggregate by specified metadata column name

        Example:
            >>> dataset.aggregate
            'sample_id'  # Predictions will be aggregated by sample_id column
        """
        if self._aggregate_by_y:
            return 'y'
        return self._aggregate_column

    def set_aggregate(self, value: str | bool | None) -> None:
        """
        Set the aggregation behavior for sample-level prediction aggregation.

        When set, predictions from multiple spectra of the same biological sample
        (as identified by the aggregation key) will be aggregated automatically
        during scoring and reporting.

        Args:
            value: Aggregation setting
                - None: No aggregation (default behavior)
                - True: Aggregate by y_true values (target grouping)
                - str: Aggregate by specified metadata column (e.g., 'sample_id', 'ID')

        Example:
            >>> dataset.set_aggregate('sample_id')  # Aggregate by sample_id metadata column
            >>> dataset.set_aggregate(True)  # Aggregate by y values
            >>> dataset.set_aggregate(None)  # Disable aggregation
        """
        if value is True:
            self._aggregate_by_y = True
            self._aggregate_column = None
        elif isinstance(value, str):
            self._aggregate_by_y = False
            self._aggregate_column = value
        else:
            self._aggregate_by_y = False
            self._aggregate_column = None

    @property
    def aggregate_method(self) -> str | None:
        """
        Get the aggregation method for sample-level prediction aggregation.

        Returns:
            str: Aggregation method ('mean', 'median', or 'vote')

        Example:
            >>> dataset.aggregate_method
            'mean'  # Predictions will be averaged within groups
        """
        return self._aggregate_method

    def set_aggregate_method(self, value: str | None) -> None:
        """
        Set the aggregation method for sample-level prediction aggregation.

        Args:
            value: Aggregation method
                - None: Use default method (mean for regression, vote for classification)
                - 'mean': Average predictions within each group
                - 'median': Median prediction within each group
                - 'vote': Majority voting for classification

        Example:
            >>> dataset.set_aggregate_method('median')
        """
        if value is not None:
            valid_methods = ('mean', 'median', 'vote')
            if value not in valid_methods:
                raise ValueError(f"Invalid aggregation method: {value}. Must be one of {valid_methods}")
        self._aggregate_method = value

    @property
    def aggregate_exclude_outliers(self) -> bool:
        """
        Get whether outliers are left out before the aggregation.

        Returns:
            bool: True if outliers should be excluded before aggregation
        """
        return self._aggregate_exclude_outliers

    def set_aggregate_exclude_outliers(self, value: bool, threshold: float = 0.95) -> None:
        """
        Enable or disable the exclusion of outliers before the aggregation.

        In each sample with more than two scans, leaves out the predictions with a
        modified z-score (median and MAD) above 3.5. Not for classes.

        Args:
            value: True to enable outlier exclusion, False to disable
            threshold: Level from 0 to 1. The scores per sample always use 0.95, the limit 3.5.

        Example:
            >>> dataset.set_aggregate_exclude_outliers(True, threshold=0.95)
        """
        self._aggregate_exclude_outliers = value
        self._aggregate_outlier_threshold = threshold

    @property
    def aggregate_outlier_threshold(self) -> float:
        """
        Get the stored threshold of the outlier exclusion.

        Returns:
            float: Level from 0 to 1. The scores per sample always use 0.95, the limit 3.5.
        """
        return self._aggregate_outlier_threshold

    # ========== Repetition Transformation Methods ==========

    def _get_sample_groups(self, column: str) -> dict[Any, list[int]]:
        """Get sample groups by a metadata column or target values.

        Groups samples by the unique values in the specified column, returning
        a mapping from each unique value to the list of row indices that share
        that value.

        Args:
            column: Column name to group by. Special values:
                - "y": Group by target values (y_true)
                - Any other string: Metadata column name

        Returns:
            Dict mapping group keys (sample IDs) to lists of row indices.

        Raises:
            ValueError: If column is "y" but no targets exist, or if column
                not found in metadata.

        Example:
            >>> groups = dataset._get_sample_groups("Sample_ID")
            >>> # {'sample_001': [0, 1, 2, 3], 'sample_002': [4, 5, 6, 7], ...}
        """
        from collections import defaultdict

        if column.lower() == "y":
            # Group by target values
            if self._targets.num_samples == 0:
                raise ValueError(
                    "Cannot group by 'y': no target values available. "
                    "Add targets first using add_targets(). [Error: REP-E003]"
                )
            y = self._targets.get_targets("numeric")
            if y is None or len(y) == 0:
                raise ValueError(
                    "Cannot group by 'y': no target values available. "
                    "Add targets first using add_targets(). [Error: REP-E003]"
                )
            values = y
        else:
            if column not in self.metadata_columns:
                raise ValueError(
                    f"Column '{column}' not found in metadata. "
                    f"Available columns: {self.metadata_columns}. [Error: REP-E001]"
                )
            values = self.metadata_column(column)

        groups: dict[Any, list[int]] = defaultdict(list)
        for index, value in enumerate(values):
            key = tuple(value) if hasattr(value, "__iter__") and not isinstance(value, str) else value
            groups[key].append(index)
        return dict(groups)

    def features_sources(self) -> int:
        """Get number of feature sources."""
        return self._feature_accessor.num_sources

    def is_multi_source(self) -> bool:
        """Check if dataset has multiple feature sources."""
        return self._feature_accessor.is_multi_source

    # ========== Content Hashing ==========

    def _invalidate_content_hash(self) -> None:
        """Invalidate the cached content hash after a feature mutation."""
        self._content_hash_cache = None

    def content_hash(self, source_index: int | None = None) -> str:
        """Compute a deterministic content hash of the feature data.

        The hash covers the raw array bytes of the requested source(s).
        Results are cached per-instance and automatically invalidated
        whenever features are mutated.

        Args:
            source_index: If given, hash only that source's features.
                If ``None`` (default), hash all sources concatenated.

        Returns:
            64-character SHA-256 hex digest, identical in every environment.
        """
        if source_index is not None:
            return _sha256([self._features.sources[source_index]._storage.array])
        if self._content_hash_cache is None:
            self._content_hash_cache = _sha256(source._storage.array for source in self._features.sources)
        return self._content_hash_cache

    # ========== PRIMARY API: Target Methods ==========

    def add_targets(self, y: np.ndarray) -> None:
        """Add target samples to the dataset."""
        before = self._targets.num_samples
        self._target_accessor.add_targets(y)
        self._warn_about_earlier_samples("targets", before, self._targets.num_samples)

    def add_processed_targets(self,
                              processing_name: str,
                              targets: np.ndarray,
                              ancestor_processing: str = "numeric",
                              transformer: TransformerMixin | None = None) -> None:
        """Add processed target version (e.g., scaled, encoded)."""
        self._target_accessor.add_processed_targets(processing_name, targets, ancestor_processing, transformer)

    @property
    def task_type(self) -> TaskType | None:
        """Get the detected task type."""
        return self._target_accessor.task_type

    def set_task_type(self, task_type: str | TaskType, forced: bool = True) -> None:
        """Set the task type explicitly.

        Args:
            task_type: Task type as a string or TaskType enum. Accepted strings (see
                ``TASK_NAMES``): 'regression'/'reg', 'binary'/'binary_classification',
                'multiclass'/'multiclass_classification', and the generic
                'classification'/'clf' (binary vs multiclass is resolved from the targets).
            forced: If True, prevents auto-detection from overriding this value
                   in subsequent y_processing steps (e.g., after MinMaxScaler). Default True.

        Raises:
            ValueError: If ``task_type`` is a string that is not a recognized alias.
        """
        if isinstance(task_type, str):
            resolved = TASK_NAMES.get(task_type.lower())
            if resolved is None:
                raise ValueError(
                    f"Unknown task_type {task_type!r}. Valid values: 'regression', "
                    f"'binary_classification', 'multiclass_classification', 'classification', "
                    f"'binary', 'multiclass' (or a TaskType enum)."
                )
            if resolved == "_any_classification":
                # 'classification' is ambiguous: keep the subtype already detected from the
                # targets, falling back to multiclass when targets look continuous.
                detected = self._targets.task_type
                task_type = detected if detected is not None and detected.is_classification else TaskType.MULTICLASS_CLASSIFICATION
            else:
                task_type = TaskType(resolved)
        self._targets.set_task_type(task_type, forced)

    @property
    def num_classes(self) -> int:
        """Get the number of unique classes for classification tasks."""
        return self._target_accessor.num_classes

    @property
    def is_regression(self) -> bool:
        """Check if dataset is for regression task."""
        task_type = self._target_accessor.task_type
        return task_type == TaskType.REGRESSION if task_type else False

    @property
    def is_classification(self) -> bool:
        """Check if dataset is for classification task."""
        task_type = self._target_accessor.task_type
        return task_type.is_classification if task_type else False

    # ========== PRIMARY API: Metadata Methods ==========

    def add_metadata(self,
                     data: np.ndarray | Any,
                     headers: list[str] | None = None) -> None:
        """
        Add metadata rows (aligns with add_samples call order).

        Args:
            data: Metadata as 2D array (n_samples, n_cols) or DataFrame
            headers: Column names (required if data is ndarray)
        """
        before = self._metadata.num_rows
        self._metadata_accessor.add_metadata(data, headers)
        self._warn_about_earlier_samples("metadata", before, self._metadata.num_rows)

    def _partition_samples(self) -> dict[str, np.ndarray]:
        return {name: self._indexer.x_indices({"partition": name}, include_augmented=False, include_excluded=True) for name in self._indexer.uniques("partition")}

    def _warn_about_earlier_samples(self, name: str, before: int, rows: int) -> None:
        """Say where rows go when samples of an earlier partition had none left to them."""
        partitions = {part: ids for part, ids in self._partition_samples().items() if len(ids)}
        paired = [part for part, ids in partitions.items() if before and (ids == before).any()]
        last = max(partitions, key=lambda part: partitions[part].max()) if paired else ""
        if paired and paired[0] != last and rows <= partitions[last].min():
            warnings.warn(f"The {rows - before} rows of {name} belong to the partition {paired[0]!r}, which had samples without {name}, and not to {last!r}, the last samples added. Add the rows of each partition in the order of the samples.", stacklevel=3)

    def check_row_counts(self) -> None:
        """Refuse targets or metadata that cannot be paired with the samples. A partition can have none at all."""
        partitions = sorted((ids for ids in self._partition_samples().values() if len(ids)), key=min)
        for name, rows in (("targets", self._targets.num_samples), ("metadata", self._metadata.num_rows)):
            if rows > sum(map(len, partitions)) or any((ids < rows).any() and (ids >= rows).any() for ids in partitions):
                sizes = " + ".join(str(len(ids)) for ids in partitions)
                raise ValueError(f"The {name} have {rows} rows for {sizes} samples. Row i of the {name} belongs to sample i: add one row for each sample, in the same order.")

    def metadata(self,
                 selector: Selector | None = None,
                 columns: list[str] | None = None,
                 include_augmented: bool = True):
        """
        Get metadata as DataFrame.

        Args:
            selector: Filter selector (e.g., {"partition": "train"})
            columns: Specific columns to return (None = all)
            include_augmented: If True, include augmented versions of selected samples.
                             Default True.

        Returns:
            Polars DataFrame with metadata
        """
        return self._metadata_accessor.get(selector, columns, include_augmented)

    def metadata_column(self,
                        column: str,
                        selector: Selector | None = None,
                        include_augmented: bool = True) -> np.ndarray:
        """
        Get single metadata column as array.

        Args:
            column: Column name
            selector: Filter selector (e.g., {"partition": "train"})
            include_augmented: If True, include augmented versions of selected samples.
                             Default True.

        Returns:
            Numpy array of column values
        """
        return self._metadata_accessor.column(column, selector, include_augmented)

    def metadata_numeric(self,
                         column: str,
                         selector: Selector | None = None,
                         method: Literal["label", "onehot"] = "label",
                         include_augmented: bool = True) -> tuple[np.ndarray, dict]:
        """
        Get numeric encoding of metadata column.

        Args:
            column: Column name
            selector: Filter selector (e.g., {"partition": "train"})
            method: "label" for label encoding or "onehot" for one-hot encoding
            include_augmented: If True, include augmented versions of selected samples.
                             Default True.

        Returns:
            Tuple of (numeric_array, encoding_info)
        """
        return self._metadata_accessor.to_numeric(column, selector, method, include_augmented)

    def update_metadata(self,
                        column: str,
                        values: list | np.ndarray,
                        selector: Selector | None = None,
                        include_augmented: bool = True) -> None:
        """
        Update metadata values for selected samples.

        Args:
            column: Column name
            values: New values
            selector: Filter selector (None = all samples)
            include_augmented: If True, include augmented versions of selected samples.
                             Default True.
        """
        self._metadata_accessor.update_metadata(column, values, selector, include_augmented)

    def add_metadata_column(self,
                            column: str,
                            values: list | np.ndarray) -> None:
        """
        Add new metadata column.

        Args:
            column: Column name
            values: Column values (must match number of samples)
        """
        self._metadata_accessor.add_column(column, values)

    @property
    def metadata_columns(self) -> list[str]:
        """Get list of metadata column names."""
        return self._metadata_accessor.columns

    # ========== Cross-Validation Folds ==========

    # ========== Cross-Validation Folds ==========

    @property
    def folds(self) -> list[tuple[list[int], list[int]]]:
        """Get cross-validation folds."""
        return self._folds

    def set_folds(self, folds_iterable) -> None:
        """Set cross-validation folds from an iterable of (train_idx, val_idx) tuples."""
        self._folds = list(folds_iterable)

    # ========== Index and Size Properties ==========

    def index_column(self, col: str, filter: dict[str, Any] | None = None) -> list[int]:
        """Get values from index column."""
        if filter is None:
            filter = {}
        return self._indexer.get_column_values(col, filter)

    @property
    def num_features(self) -> list[int] | int:
        """Get number of features per source."""
        return self._feature_accessor.num_features

    @property
    def num_samples(self) -> int:
        """Get total number of samples."""
        return self._feature_accessor.num_samples

    @property
    def n_sources(self) -> int:
        """Get number of feature sources."""
        return self._feature_accessor.num_sources

    def describe(self) -> dict[str, Any]:
        """One-call structural summary for UIs, catalogs and APIs.

        Returns plain JSON-friendly values (enum values as strings) so callers
        do not need to poke individual accessors and normalize enums
        themselves.

        Returns:
            Dict with ``num_samples``, ``num_features``, ``n_sources``,
            ``task_type`` (string value or ``None``), ``signal_types``
            (string values), ``metadata_columns``, ``num_targets`` and
            ``has_targets``.
        """
        task = self.task_type
        num_targets = self._target_accessor._block.num_targets
        return {
            "num_samples": self.num_samples,
            "num_features": self.num_features,
            "n_sources": self.n_sources,
            "task_type": (str(task.value) if task is not None else None),
            "signal_types": [str(st.value) for st in (self.signal_types or [])],
            "metadata_columns": list(self.metadata_columns or []),
            "num_targets": num_targets,
            "has_targets": num_targets > 0,
        }

    # ========== Tag Operations ==========

    def add_tag(self, name: str, dtype: str = "bool") -> None:
        """
        Add a new tag column to the dataset.

        Tags are dynamic columns stored in the indexer that can be used for
        sample classification, filtering, and branching (e.g., outlier flags,
        cluster IDs, quality scores).

        Args:
            name: Name for the tag column. Must not conflict with core columns
                  (sample, partition, group, etc.)
            dtype: Data type for the tag. Supported: "bool", "str", "int", "float"

        Raises:
            ValueError: If name conflicts with existing columns or dtype is invalid.

        Example:
            >>> dataset.add_tag("is_outlier", "bool")
            >>> dataset.add_tag("cluster_id", "int")
            >>> dataset.add_tag("quality_score", "float")
        """
        self._indexer._store.add_tag_column(name, dtype)

    def set_tag(
        self,
        name: str,
        indices: list[int] | np.ndarray,
        values: Any | list[Any]
    ) -> None:
        """
        Set tag values for specific sample indices.

        Args:
            name: Name of the tag column.
            indices: Sample indices to update.
            values: Value(s) to set. Single value is applied to all indices,
                   list must match length of indices.

        Raises:
            ValueError: If tag doesn't exist or values length mismatch.

        Example:
            >>> # Mark samples as outliers
            >>> dataset.set_tag("is_outlier", [0, 1, 2], True)
            >>> # Assign cluster IDs
            >>> dataset.set_tag("cluster_id", [0, 1, 2], [1, 1, 2])
        """
        indices_list = indices.tolist() if isinstance(indices, np.ndarray) else list(indices)
        self._indexer._store.set_tags(indices_list, name, values)

    def get_tag(
        self,
        name: str,
        selector: Selector | None = None
    ) -> np.ndarray:
        """
        Get tag values for samples, optionally filtered by selector.

        Args:
            name: Name of the tag column.
            selector: Optional filter criteria (partition, group, etc.)

        Returns:
            np.ndarray: Array of tag values for matching samples.

        Raises:
            ValueError: If tag doesn't exist.

        Example:
            >>> # Get all outlier flags
            >>> outliers = dataset.get_tag("is_outlier")
            >>> # Get outlier flags for train partition only
            >>> train_outliers = dataset.get_tag("is_outlier", {"partition": "train"})
        """
        condition = None
        if selector:
            condition = self._indexer._query_builder.build(dict(selector), exclude_columns=["processings"])

        values = self._indexer._store.get_tags(name, condition)
        return np.array(values)

    @property
    def tags(self) -> list[str]:
        """
        Get list of all tag column names.

        Returns:
            List of tag column names.

        Example:
            >>> print(dataset.tags)  # ['is_outlier', 'cluster_id']
        """
        return self._indexer._store.get_tag_column_names()

    def tag_info(self) -> dict[str, dict[str, Any]]:
        """
        Get metadata about all tag columns.

        Returns:
            Dict mapping tag name to info dict containing:
            - dtype: Data type of the tag
            - non_null_count: Number of non-null values
            - unique_values: List of unique values (for small cardinality)

        Example:
            >>> info = dataset.tag_info()
            >>> print(info["is_outlier"])
            >>> # {'dtype': 'bool', 'non_null_count': 50, 'unique_values': [True, False]}
        """
        result = {}
        for tag_name in self._indexer._store.get_tag_column_names():
            dtype = self._indexer._store.get_tag_dtype(tag_name)
            values = self._indexer._store.get_tags(tag_name)

            # Count non-null values
            non_null_count = sum(1 for v in values if v is not None)

            # Get unique values (limit to prevent memory issues)
            unique_vals = list({v for v in values if v is not None})
            if len(unique_vals) > 100:
                unique_vals = unique_vals[:100]  # Truncate for large cardinality

            result[tag_name] = {
                "dtype": str(dtype),
                "non_null_count": non_null_count,
                "total_count": len(values),
                "unique_values": unique_vals,
            }

        return result

    def remove_tag(self, name: str) -> None:
        """
        Remove a tag column from the dataset.

        Args:
            name: Name of the tag column to remove.

        Raises:
            ValueError: If tag doesn't exist.

        Example:
            >>> dataset.remove_tag("is_outlier")
        """
        self._indexer._store.remove_tag_column(name)

    def has_tag(self, name: str) -> bool:
        """
        Check if a tag column exists.

        Args:
            name: Name of the tag column.

        Returns:
            True if tag exists.
        """
        return self._indexer._store.has_tag_column(name)

    # ========== String Representations ==========

    def __str__(self):
        """Return readable dataset summary."""
        txt = f"[Dataset] {self.name}"
        if self._target_accessor.task_type:
            txt += f" ({self._target_accessor.task_type})"
        txt += "\n" + str(self._features)
        txt += "\n" + str(self._targets)
        txt += "\n" + str(self._indexer)
        if self._metadata.num_rows > 0:
            txt += f"\n{str(self._metadata)}"
        if self._folds:
            txt += f"\nFolds: {[(len(train), len(val)) for train, val in self._folds]}"
        return txt

    def print_summary(self) -> None:
        """
        Print a comprehensive summary of the dataset.

        Shows counts, dimensions, number of sources, target versions, etc.
        """
        logger.info("=== SpectroDataset Summary ===")

        # Task type
        task_type = self._target_accessor.task_type
        if task_type:
            logger.info(f"Task Type: {task_type}")
        else:
            logger.info("Task Type: Not detected (no targets added yet)")

        # Features summary
        if self._features.sources:
            total_samples = self._feature_accessor.num_samples
            n_sources = self._feature_accessor.num_sources
            logger.info(f"Features: {total_samples} samples, {n_sources} source(s)")
            logger.info(f"Features: {self._feature_accessor.num_features}, processings: {self._features.num_processings}")
            logger.info(f"Processing IDs: {self._features.preprocessing_str}")

            # Signal types per source
            signal_types_str = []
            for src in range(n_sources):
                sig_type = self.signal_type(src)
                forced_marker = "*" if self._signal_type_forced[src] else ""
                signal_types_str.append(f"{sig_type.value}{forced_marker}")
            logger.info(f"Signal types: [{', '.join(signal_types_str)}] (* = user-specified)")
        else:
            logger.info("Features: No data")

        # Metadata summary
        if self._metadata.num_rows > 0:
            logger.info(f"Metadata: {self._metadata.num_rows} rows, {len(self._metadata.columns)} columns")
            logger.info(f"Columns: {self._metadata.columns}")
        else:
            logger.info("Metadata: None")
