"""
Schema definitions for dataset configuration.

This module defines Pydantic models for validating and normalizing dataset configurations.
It supports both the legacy format (train_x, test_x, etc.) and the planned new format
(files, sources, variations).

The models provide:
- Type validation and coercion
- Default value handling
- Clear documentation via Field descriptions
- Serialization/deserialization
"""

import re
from enum import Enum, StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal, TypeAlias, cast

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic.functional_validators import BeforeValidator

# =============================================================================
# Custom type handling for numpy arrays
# =============================================================================

def _validate_path_or_array(v: Any) -> Any:
    """Validate path or array, passing through as-is for numpy arrays."""
    # Pass through numpy arrays without validation
    if isinstance(v, np.ndarray):
        return v
    # Pass through lists (might be paths or arrays)
    if isinstance(v, list):
        return v
    # Pass through strings and Path objects
    if isinstance(v, (str, Path)):
        return v
    return v

# Type alias for path or array with custom validator
PathOrArrayType = Annotated[Any, BeforeValidator(_validate_path_or_array)]

# =============================================================================
# Enums for configuration options
# =============================================================================

class TaskType(StrEnum):
    """Task type for the dataset."""

    AUTO = "auto"
    REGRESSION = "regression"
    BINARY_CLASSIFICATION = "binary_classification"
    MULTICLASS_CLASSIFICATION = "multiclass_classification"

class HeaderUnit(StrEnum):
    """Unit type for spectral headers."""

    WAVENUMBER = "cm-1"
    WAVELENGTH = "nm"
    NONE = "none"
    TEXT = "text"
    INDEX = "index"

class SignalTypeEnum(StrEnum):
    """Signal type for spectral data."""

    AUTO = "auto"
    ABSORBANCE = "absorbance"
    REFLECTANCE = "reflectance"
    REFLECTANCE_PERCENT = "reflectance%"
    TRANSMITTANCE = "transmittance"
    TRANSMITTANCE_PERCENT = "transmittance%"
    LOG_1_R = "log(1/R)"
    KUBELKA_MUNK = "kubelka-munk"

class PartitionType(StrEnum):
    """Partition assignment type."""

    TRAIN = "train"
    TEST = "test"
    PREDICT = "predict"


def infer_partition_from_path(path: str, fallback: str | None = "train") -> str | None:
    """Infer a partition from filename tokens, never from parent directories.

    Explicit declarations take precedence at callers. Conflicting filename
    tokens require an explicit partition rather than silently choosing train.
    """
    tokens = set(re.split(r"[^a-z0-9]+", Path(path).name.lower().split(".", 1)[0]))
    patterns = {
        "train": {"train", "cal", "calibration", "trn", "fit", "xcal", "xtrain", "ycal", "ytrain", "mcal", "mtrain", "calx", "trainx", "caly", "trainy"},
        "test": {"test", "val", "validation", "tst", "holdout", "xtest", "xval", "ytest", "yval", "mtest", "mval", "testx", "valx", "testy", "valy"},
        "predict": {"predict", "unknown", "new", "inference"},
    }
    matches = [partition for partition, names in patterns.items() if tokens & names]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous partition in filename '{path}': {matches}. Specify partition explicitly.")
    return matches[0] if matches else fallback

class NAPolicy(StrEnum):
    """Policy for handling NA/missing values during data loading and pipeline execution."""

    AUTO = "auto"                    # Default → abort (fail-safe)
    ABORT = "abort"                  # Raise error on any NaN
    REMOVE_SAMPLE = "remove_sample"  # Drop rows containing NaN
    REMOVE_FEATURE = "remove_feature"  # Drop columns containing NaN
    REPLACE = "replace"              # Replace NaN (configurable method)
    IGNORE = "ignore"                # Keep NaN as-is for downstream handling

class NAFillMethod(StrEnum):
    """Method for filling NA values when using REPLACE policy."""

    VALUE = "value"              # Fill with a constant
    FORWARD_FILL = "forward_fill"  # Forward-fill (spectral interpolation)
    BACKWARD_FILL = "backward_fill"  # Backward-fill

class NAFillConfig(BaseModel):
    """Configuration for NA replacement when na_policy='replace'.

    Only row-local fills are supported. Statistics computed across samples
    (mean, median) are refused: a fitted imputer must respect the train/test
    partitions and cross-validation folds, which loading cannot do.
    """

    method: NAFillMethod = NAFillMethod.VALUE
    fill_value: float = 0.0
    per_column: bool = True

    @field_validator("method", mode="before")
    @classmethod
    def _refuse_fit_scoped_method(cls, value: Any) -> Any:
        """Refuse mean/median fills, which need fit-scoped imputation."""
        if isinstance(value, str) and value.strip().lower() in {"mean", "median"}:
            raise ValueError(
                f"na_fill_config.method '{value}' is refused: nirs4all does not compute fill statistics "
                "across samples while loading data, because it cannot respect the train/test partitions "
                "and cross-validation folds that a fitted imputer requires. Keep missing values "
                "(na_policy 'ignore') for a fit-scoped pipeline step, or use a row-local option: "
                "na_fill_config.method 'value', 'forward_fill' or 'backward_fill', or na_policy 'remove_sample'."
            )
        return value

class CategoricalMode(StrEnum):
    """Mode for handling categorical columns in Y data."""

    AUTO = "auto"
    PRESERVE = "preserve"
    NONE = "none"

class AggregateMethod(StrEnum):
    """Method for aggregating predictions."""

    MEAN = "mean"
    MEDIAN = "median"
    VOTE = "vote"

class VariationMode(StrEnum):
    """Mode for handling feature variations.

    Feature variations represent different "views" of the same samples,
    such as pre-computed preprocessing variants or different variables
    from time series data.
    """

    SEPARATE = "separate"   # Each variation runs as independent pipeline
    CONCAT = "concat"       # Horizontal concatenation of all variations
    SELECT = "select"       # Use only specified variations
    COMPARE = "compare"     # Run each variation and rank by performance

# =============================================================================
# Type aliases
# =============================================================================

# Path can be a string path or a numpy array (for in-memory data)
# Use Any to avoid Pydantic schema generation issues with numpy.ndarray
PathOrArray = Any  # Union[str, Path, np.ndarray, List[Union[str, Path]]]

# Column selection can be indices, names, regex, etc.
ColumnSelection: TypeAlias = (
    list[int]           # List of column indices
    | list[str]           # List of column names
    | str                 # Range string like "2:-1" or regex pattern
    | dict[str, Any]      # Complex selection like {"regex": "^feature_.*"}
)

# =============================================================================
# Loading parameters schema
# =============================================================================

class LoadingParams(BaseModel):
    """Parameters for loading data files.

    These parameters control how CSV and other files are parsed.
    Parameters can be specified at global, partition, or file level,
    with more specific levels overriding general ones.

    Literal metadata tokens such as 'NA', 'None', and 'null' can be retained
    with ``keep_default_na=False, na_values=[]``. To designate only an explicit
    missing-value marker, use ``keep_default_na=False, na_values=['missing']``.
    These controls affect parsing; na_policy controls subsequent handling.
    """

    model_config = ConfigDict(extra="allow")  # Allow extra fields for forward compatibility

    delimiter: str | None = Field(
        default=None,
        description="Field delimiter for CSV files. Default: ';' if not specified."
    )

    decimal_separator: str | None = Field(
        default=None,
        description="Decimal separator for numeric values. Default: '.'"
    )

    has_header: bool | None = Field(
        default=None,
        description="Whether the first row is a header. Default: True"
    )

    header_unit: HeaderUnit | str | None = Field(
        default=None,
        description="Unit type for headers: 'cm-1', 'nm', 'none', 'text', 'index'. Default: 'cm-1'"
    )

    signal_type: SignalTypeEnum | str | None = Field(
        default=None,
        description="Signal type: 'absorbance', 'reflectance', etc. Default: auto-detect"
    )

    encoding: str | None = Field(
        default=None,
        description="File encoding. Default: 'utf-8'"
    )

    keep_default_na: bool | None = Field(default=None, description="Whether pandas default NA tokens denote missing values.")
    na_values: Any | None = Field(default=None, description="Explicit NA token(s); use [] with keep_default_na=False to preserve literal categories.")
    na_filter: bool | None = Field(default=None, description="Whether to detect missing tokens during parsing.")

    na_policy: NAPolicy | str | None = Field(
        default=None,
        description="How to handle NA values: 'auto', 'abort', 'remove_sample', 'remove_feature', 'replace', 'ignore'"
    )

    na_fill_config: NAFillConfig | None = Field(
        default=None,
        description="Configuration for NA replacement when na_policy='replace'"
    )

    categorical_mode: CategoricalMode | str | None = Field(
        default=None,
        description="How to handle categorical columns: 'auto', 'preserve', 'none'. Default: 'auto'"
    )

    @field_validator("header_unit", mode="before")
    @classmethod
    def normalize_header_unit(cls, v: Any) -> HeaderUnit | str | None:
        """Normalize header_unit to enum if possible."""
        if v is None:
            return None
        if isinstance(v, HeaderUnit):
            return v
        if isinstance(v, str):
            try:
                return HeaderUnit(v.lower())
            except ValueError:
                return v  # Keep as string for validation error
        return cast(HeaderUnit | str | None, v)

    @field_validator("signal_type", mode="before")
    @classmethod
    def normalize_signal_type(cls, v: Any) -> SignalTypeEnum | str | None:
        """Normalize signal_type to enum if possible."""
        if v is None:
            return None
        if isinstance(v, SignalTypeEnum):
            return v
        if isinstance(v, str):
            try:
                return SignalTypeEnum(v.lower())
            except ValueError:
                return v  # Keep as string for validation error
        return cast(SignalTypeEnum | str | None, v)

    def merge_with(self, other: "LoadingParams | None") -> "LoadingParams":
        """Merge with another LoadingParams, self taking precedence.

        Args:
            other: Another LoadingParams to merge with (lower priority).

        Returns:
            New LoadingParams with merged values.
        """
        if other is None:
            return self

        # Start with other's values, then override with self's non-None values
        merged_data = other.model_dump(exclude_none=True)
        self_data = self.model_dump(exclude_none=True)
        merged_data.update(self_data)

        return LoadingParams(**merged_data)

# =============================================================================
# Column configuration schema (for future files syntax)
# =============================================================================

class ColumnConfig(BaseModel):
    """Configuration for column selection and role assignment.

    This is a stub for future implementation of the files syntax.
    Currently, column selection is handled by the loader directly.
    """

    model_config = ConfigDict(extra="forbid")

    features: ColumnSelection | None = Field(
        default=None,
        description="Columns to use as features (X)."
    )

    targets: ColumnSelection | None = Field(
        default=None,
        description="Columns to use as targets (Y)."
    )

    metadata: ColumnSelection | None = Field(
        default=None,
        description="Columns to use as metadata."
    )

# =============================================================================
# Partition configuration schema
# =============================================================================

class PartitionConfig(BaseModel):
    """Configuration for partition assignment.

    Supports multiple partition methods:
    - Static: Assign entire file to a partition (use `type`)
    - Column-based: Partition based on column values (use `column`)
    - Percentage-based: Split by percentage (use `train`, `test` with percentages)
    - Index-based: Explicit index lists (use `train`, `test` with lists)
    - Index file: Load indices from external files (use `train_file`, `test_file`)

    Examples:
        # Static partition (entire file)
        partition:
          type: train

        # Column-based partition
        partition:
          column: "split"
          train_values: ["train", "training"]
          test_values: ["test", "validation"]

        # Percentage-based partition
        partition:
          train: "80%"
          test: "80%:100%"
          shuffle: true
          random_state: 42

        # Index-based partition
        partition:
          train: [0, 1, 2, 3, 4]
          test: [5, 6, 7, 8, 9]

        # Index file partition
        partition:
          train_file: "train_indices.txt"
          test_file: "test_indices.txt"
    """

    model_config = ConfigDict(extra="allow")

    # --- Static partition ---
    type: PartitionType | None = Field(
        default=None,
        description="Static partition type: 'train', 'test', or 'predict'. "
                    "Assigns entire file to this partition."
    )

    # --- Column-based partition ---
    column: str | None = Field(
        default=None,
        description="Column name containing partition labels."
    )

    train_values: list[str] | None = Field(
        default=None,
        description="Values in partition column that indicate training data."
    )

    test_values: list[str] | None = Field(
        default=None,
        description="Values in partition column that indicate test data."
    )

    predict_values: list[str] | None = Field(
        default=None,
        description="Values in partition column that indicate predict-only data."
    )

    unknown_policy: Literal["error", "ignore", "train"] | None = Field(
        default=None,
        description="How to handle unknown values in partition column. "
                    "'error': raise exception, 'ignore': skip rows, 'train': include in training."
    )

    # --- Percentage-based partition ---
    train: str | list[int] | None = Field(
        default=None,
        description="Training partition: percentage string ('80%', '0:80%') or list of indices."
    )

    test: str | list[int] | None = Field(
        default=None,
        description="Test partition: percentage string ('20%', '80%:100%') or list of indices."
    )

    predict: str | list[int] | None = Field(
        default=None,
        description="Predict partition: percentage string or list of indices."
    )

    shuffle: bool | None = Field(
        default=None,
        description="Whether to shuffle data before percentage-based splitting."
    )

    random_state: int | None = Field(
        default=None,
        description="Random state for shuffle and sampling operations."
    )

    stratify: str | None = Field(
        default=None,
        description="Column name for stratified splitting (maintains class proportions)."
    )

    # --- Index file partition ---
    train_file: str | None = Field(
        default=None,
        description="Path to file containing training indices."
    )

    test_file: str | None = Field(
        default=None,
        description="Path to file containing test indices."
    )

    predict_file: str | None = Field(
        default=None,
        description="Path to file containing predict indices."
    )

    @model_validator(mode="after")
    def validate_partition_method(self) -> "PartitionConfig":
        """Validate that partition specification is consistent."""
        methods_used = []

        # Check static partition
        if self.type is not None:
            methods_used.append("static (type)")

        # Check column-based partition
        if self.column is not None:
            methods_used.append("column-based")

        # Check percentage/index partition
        has_percentage_or_index = (
            self.train is not None or
            self.test is not None or
            self.predict is not None
        )
        if has_percentage_or_index:
            methods_used.append("percentage/index")

        # Check file-based partition
        has_file = (
            self.train_file is not None or
            self.test_file is not None or
            self.predict_file is not None
        )
        if has_file:
            methods_used.append("file-based")

        # Allow combining methods in some cases
        # For now, just validate that we have at least one method if any fields are set
        return self

# =============================================================================
# Fold configuration schema
# =============================================================================

class FoldDefinition(BaseModel):
    """Definition of a single cross-validation fold.

    Specifies which sample indices belong to training and validation sets.
    """

    model_config = ConfigDict(extra="forbid")

    train: list[int] = Field(
        description="Sample indices for training in this fold."
    )

    val: list[int] = Field(
        default_factory=list,
        description="Sample indices for validation in this fold. "
                    "Also accepts 'test' as an alias."
    )

class FoldConfig(BaseModel):
    """Configuration for cross-validation fold definitions.

    Supports multiple ways to specify folds:
    - Inline: List of FoldDefinition objects
    - File: Path to a fold file (CSV, JSON, YAML)
    - Column: Column name in metadata containing fold assignments

    Examples:
        # Inline fold definitions
        folds:
          - train: [0, 1, 2, 3, 4]
            val: [5, 6, 7, 8, 9]
          - train: [5, 6, 7, 8, 9]
            val: [0, 1, 2, 3, 4]

        # File reference
        folds:
          file: "path/to/folds.csv"
          format: auto

        # Column in metadata
        folds:
          column: "cv_fold"
    """

    model_config = ConfigDict(extra="forbid")

    # --- Inline fold definitions ---
    folds: list[FoldDefinition] | None = Field(
        default=None,
        description="List of inline fold definitions."
    )

    # --- File reference ---
    file: str | None = Field(
        default=None,
        description="Path to fold file (CSV, JSON, YAML, TXT)."
    )

    format: Literal["auto", "csv", "json", "yaml", "txt"] | None = Field(
        default="auto",
        description="Format of fold file. 'auto' detects from extension."
    )

    # --- Column reference ---
    column: str | None = Field(
        default=None,
        description="Column name in metadata containing fold assignments. "
                    "Each unique value becomes a validation fold."
    )

    @model_validator(mode="after")
    def validate_fold_source(self) -> "FoldConfig":
        """Validate that exactly one fold source is specified."""
        sources = []

        if self.folds is not None:
            sources.append("inline (folds)")
        if self.file is not None:
            sources.append("file")
        if self.column is not None:
            sources.append("column")

        if len(sources) > 1:
            raise ValueError(
                f"Multiple fold sources specified: {sources}. "
                "Use only one of: inline folds, file, or column."
            )

        return self

    def to_fold_list(self) -> list[tuple[list[int], list[int]]] | None:
        """Convert inline fold definitions to fold list.

        Returns:
            List of (train_indices, val_indices) tuples, or None if not inline.
        """
        if self.folds is None:
            return None

        return [(f.train, f.val) for f in self.folds]

# =============================================================================
# File configuration schema (for future files syntax)
# =============================================================================

class FileConfig(BaseModel):
    """Configuration for a single data file.

    This is a stub for future implementation of the files syntax.
    It describes how to load and interpret a single data file.
    """

    model_config = ConfigDict(extra="forbid")

    path: str = Field(
        description="Path to the data file."
    )

    partition: PartitionType | None = Field(
        default=None,
        description="Which partition this file belongs to."
    )

    columns: ColumnConfig | None = Field(
        default=None,
        description="Column selection and role assignment."
    )

    params: LoadingParams | None = Field(
        default=None,
        description="Loading parameters specific to this file."
    )

    link_by: str | None = Field(
        default=None,
        description="Column to use for linking with other files."
    )

# =============================================================================
# Source configuration schema (for multi-source datasets)
# =============================================================================

class SourceFileConfig(BaseModel):
    """Configuration for a single file within a source.

    Similar to FileConfig but simplified for source context.
    """

    model_config = ConfigDict(extra="forbid")

    path: str = Field(
        description="Path to the data file."
    )

    partition: PartitionType | None = Field(
        default=None,
        description="Which partition this file belongs to."
    )

    columns: ColumnConfig | None = Field(
        default=None,
        description="Column selection and role assignment."
    )

    params: LoadingParams | None = Field(
        default=None,
        description="Loading parameters specific to this file."
    )

class SourceConfig(BaseModel):
    """Configuration for a single feature source in multi-source datasets.

    A source represents a distinct feature set, typically from different
    instruments, sensors, or measurement types. Each source has its own
    files, loading parameters, and signal type.

    Examples:
        # NIR spectrometer source
        sources:
          - name: "NIR"
            files:
              - path: data/NIR_train.csv
                partition: train
              - path: data/NIR_test.csv
                partition: test
            params:
              header_unit: nm
              signal_type: absorbance

        # Multi-source with shared targets
        sources:
          - name: "NIR"
            files: [...]
          - name: "MIR"
            files: [...]
        targets:
          path: data/targets.csv
          link_by: sample_id
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(
        description="Unique identifier for this source (e.g., 'NIR', 'MIR', 'sensor1')."
    )

    files: list[str | SourceFileConfig | dict[str, Any]] | None = Field(
        default=None,
        description="List of files for this source. Can be paths or file configs."
    )

    # Convenience: direct paths for train/test instead of files list
    train_x: str | None = Field(
        default=None,
        description="Direct path to training features for this source."
    )

    test_x: str | None = Field(
        default=None,
        description="Direct path to test features for this source."
    )

    params: LoadingParams | None = Field(
        default=None,
        description="Loading parameters for all files in this source."
    )

    link_by: str | None = Field(
        default=None,
        description="Column to use for linking samples across sources."
    )

    @model_validator(mode="after")
    def validate_source_files(self) -> "SourceConfig":
        """Validate that source has at least one data source."""
        has_files = self.files is not None and len(self.files) > 0
        has_direct = self.train_x is not None or self.test_x is not None

        if not has_files and not has_direct:
            raise ValueError(
                f"Source '{self.name}' must have either 'files' or 'train_x'/'test_x' specified."
            )

        if has_files and has_direct:
            raise ValueError(
                f"Source '{self.name}' cannot have both 'files' and 'train_x'/'test_x'. "
                f"Use one format or the other."
            )

        return self

    def get_train_paths(self) -> list[str]:
        """Get all training file paths for this source.

        Returns:
            List of paths to training files.
        """
        if self.train_x:
            return [self.train_x]

        paths = []
        if self.files:
            for f in self.files:
                if isinstance(f, str):
                    # Infer partition from path
                    partition = infer_partition_from_path(f)
                    if partition == 'train':
                        paths.append(f)
                elif isinstance(f, (SourceFileConfig, dict)):
                    file_dict = f if isinstance(f, dict) else f.model_dump()
                    partition = file_dict.get('partition')
                    if partition == PartitionType.TRAIN or partition == 'train':
                        paths.append(file_dict['path'])
                    elif partition is None:
                        # Infer from path
                        partition = infer_partition_from_path(file_dict['path'])
                        if partition == 'train':
                            paths.append(file_dict['path'])
        return paths

    def get_test_paths(self) -> list[str]:
        """Get all test file paths for this source.

        Returns:
            List of paths to test files.
        """
        if self.test_x:
            return [self.test_x]

        paths = []
        if self.files:
            for f in self.files:
                if isinstance(f, str):
                    # Infer partition from path
                    partition = infer_partition_from_path(f)
                    if partition == 'test':
                        paths.append(f)
                elif isinstance(f, (SourceFileConfig, dict)):
                    file_dict = f if isinstance(f, dict) else f.model_dump()
                    partition = file_dict.get('partition')
                    if partition == PartitionType.TEST or partition == 'test':
                        paths.append(file_dict['path'])
                    elif partition is None:
                        # Infer from path
                        partition = infer_partition_from_path(file_dict['path'])
                        if partition == 'test':
                            paths.append(file_dict['path'])
        return paths

class SharedTargetsConfig(BaseModel):
    """Configuration for shared targets in multi-source datasets.

    When using multiple sources, targets can be shared across all sources.
    This configuration specifies how to load and link targets.

    Examples:
        # Simple shared targets
        targets:
          path: data/targets.csv
          link_by: sample_id

        # With column selection
        targets:
          path: data/all_data.csv
          columns: [0]  # First column is target
          link_by: sample_id
    """

    model_config = ConfigDict(extra="forbid")

    path: str = Field(
        description="Path to the targets file."
    )

    columns: ColumnSelection | None = Field(
        default=None,
        description="Column selection for targets (if file has multiple columns)."
    )

    link_by: str | None = Field(
        default=None,
        description="Column to use for linking targets to feature sources."
    )

    params: LoadingParams | None = Field(
        default=None,
        description="Loading parameters for the targets file."
    )

    partition: PartitionType | None = Field(
        default=None,
        description="If specified, this targets file is for a specific partition only."
    )

class SharedMetadataConfig(BaseModel):
    """Configuration for shared metadata in multi-source datasets.

    When using multiple sources, metadata can be shared across all sources.
    This configuration specifies how to load and link metadata.

    Examples:
        # Simple shared metadata
        metadata:
          path: data/metadata.csv
          link_by: sample_id
    """

    model_config = ConfigDict(extra="forbid")

    path: str = Field(
        description="Path to the metadata file."
    )

    columns: ColumnSelection | None = Field(
        default=None,
        description="Column selection for metadata (if file has multiple columns)."
    )

    link_by: str | None = Field(
        default=None,
        description="Column to use for linking metadata to feature sources."
    )

    params: LoadingParams | None = Field(
        default=None,
        description="Loading parameters for the metadata file."
    )

    partition: PartitionType | None = Field(
        default=None,
        description="If specified, this metadata file is for a specific partition only."
    )

# =============================================================================
# Variation configuration schema (for feature variations / preprocessed data)
# =============================================================================

class PreprocessingApplied(BaseModel):
    """Metadata about preprocessing that was applied offline.

    This is informational only - helps track provenance of preprocessed data.

    Example:
        preprocessing_applied:
          - type: "SNV"
            description: "Standard Normal Variate"
            software: "OPUS 8.0"
          - type: "SG_smooth"
            params:
              window: 15
              polyorder: 2
    """

    model_config = ConfigDict(extra="allow")

    type: str = Field(
        description="Type of preprocessing (e.g., 'SNV', 'MSC', 'SG_derivative')."
    )

    description: str | None = Field(
        default=None,
        description="Human-readable description of the preprocessing."
    )

    software: str | None = Field(
        default=None,
        description="Software used to apply the preprocessing."
    )

    params: dict[str, Any] | None = Field(
        default=None,
        description="Parameters used for the preprocessing."
    )

class VariationFileConfig(BaseModel):
    """Configuration for a single file within a variation.

    Similar to SourceFileConfig but for variation context.
    """

    model_config = ConfigDict(extra="forbid")

    path: str = Field(
        description="Path to the data file."
    )

    partition: PartitionType | None = Field(
        default=None,
        description="Which partition this file belongs to."
    )

    columns: ColumnConfig | None = Field(
        default=None,
        description="Column selection and role assignment."
    )

    params: LoadingParams | None = Field(
        default=None,
        description="Loading parameters specific to this file."
    )

    header: dict[str, Any] | None = Field(
        default=None,
        description="Header configuration (unit, signal_type, etc.)."
    )

class VariationConfig(BaseModel):
    """Configuration for a single feature variation.

    A variation represents a different "view" of the same samples, such as:
    - Pre-computed preprocessing (SNV, MSC, derivatives)
    - Different variables from time series data
    - Different feature representations

    All variations must have the same number of samples (rows).

    Examples:
        # Simple variation
        variations:
          - name: "raw"
            files:
              - path: data/spectra_raw.csv
                partition: train

        # Variation with preprocessing provenance
        variations:
          - name: "snv"
            description: "SNV preprocessed spectra"
            preprocessing_applied:
              - type: "SNV"
                software: "OPUS 8.0"
            files:
              - path: data/spectra_snv.csv
                partition: train

        # Using direct paths
        variations:
          - name: "raw"
            train_x: data/X_raw_train.csv
            test_x: data/X_raw_test.csv
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(
        description="Unique identifier for this variation (e.g., 'raw', 'snv', 'derivative')."
    )

    description: str | None = Field(
        default=None,
        description="Human-readable description of this variation."
    )

    files: list[str | VariationFileConfig | dict[str, Any]] | None = Field(
        default=None,
        description="List of files for this variation. Can be paths or file configs."
    )

    # Convenience: direct paths for train/test instead of files list
    train_x: str | None = Field(
        default=None,
        description="Direct path to training features for this variation."
    )

    test_x: str | None = Field(
        default=None,
        description="Direct path to test features for this variation."
    )

    params: LoadingParams | None = Field(
        default=None,
        description="Loading parameters for all files in this variation."
    )

    preprocessing_applied: list[PreprocessingApplied] | None = Field(
        default=None,
        description="Provenance information about preprocessing applied offline."
    )

    @model_validator(mode="after")
    def validate_variation_files(self) -> "VariationConfig":
        """Validate that variation has at least one data source."""
        has_files = self.files is not None and len(self.files) > 0
        has_direct = self.train_x is not None or self.test_x is not None

        if not has_files and not has_direct:
            raise ValueError(
                f"Variation '{self.name}' must have either 'files' or 'train_x'/'test_x' specified."
            )

        if has_files and has_direct:
            raise ValueError(
                f"Variation '{self.name}' cannot have both 'files' and 'train_x'/'test_x'. "
                f"Use one format or the other."
            )

        return self

    def get_train_paths(self) -> list[str]:
        """Get all training file paths for this variation.

        Returns:
            List of paths to training files.
        """
        if self.train_x:
            return [self.train_x]

        paths = []
        if self.files:
            for f in self.files:
                if isinstance(f, str):
                    # Infer partition from path
                    partition = infer_partition_from_path(f)
                    if partition == 'train':
                        paths.append(f)
                elif isinstance(f, (VariationFileConfig, dict)):
                    file_dict = f if isinstance(f, dict) else f.model_dump()
                    partition = file_dict.get('partition')
                    if partition == PartitionType.TRAIN or partition == 'train':
                        paths.append(file_dict['path'])
                    elif partition is None:
                        # Infer from path
                        partition = infer_partition_from_path(file_dict['path'])
                        if partition == 'train':
                            paths.append(file_dict['path'])
        return paths

    def get_test_paths(self) -> list[str]:
        """Get all test file paths for this variation.

        Returns:
            List of paths to test files.
        """
        if self.test_x:
            return [self.test_x]

        paths = []
        if self.files:
            for f in self.files:
                if isinstance(f, str):
                    # Infer partition from path
                    partition = infer_partition_from_path(f)
                    if partition == 'test':
                        paths.append(f)
                elif isinstance(f, (VariationFileConfig, dict)):
                    file_dict = f if isinstance(f, dict) else f.model_dump()
                    partition = file_dict.get('partition')
                    if partition == PartitionType.TEST or partition == 'test':
                        paths.append(file_dict['path'])
                    elif partition is None:
                        # Infer from path
                        partition = infer_partition_from_path(file_dict['path'])
                        if partition == 'test':
                            paths.append(file_dict['path'])
        return paths

# =============================================================================
# Main dataset configuration schema
# =============================================================================

class DatasetConfigSchema(BaseModel):
    """Complete dataset configuration schema.

    This model represents the normalized, validated form of a dataset configuration.
    It supports both the legacy format (train_x, test_x, etc.) and is designed
    to be extensible for the new files syntax.

    All input configurations are normalized to this schema before processing.
    """

    model_config = ConfigDict(
        extra="allow",  # Allow extra fields for forward compatibility
        validate_assignment=True,
        arbitrary_types_allowed=True,  # Allow numpy arrays
    )

    # --- Dataset identification ---
    name: str | None = Field(
        default=None,
        description="Dataset name. Derived from file/folder path if not specified."
    )

    description: str | None = Field(
        default=None,
        description="Optional description of the dataset."
    )

    # --- Task configuration ---
    task_type: TaskType | None = Field(
        default=None,
        description="Task type: 'regression', 'binary_classification', 'multiclass_classification', 'auto'"
    )

    # --- Legacy format paths ---
    # Using Any type to support numpy arrays without schema generation issues
    train_x: Any | None = Field(
        default=None,
        description="Training features: path(s) to CSV file(s) or numpy array."
    )

    train_y: Any | None = Field(
        default=None,
        description="Training targets: path to CSV file, column indices, or numpy array."
    )

    train_group: Any | None = Field(
        default=None,
        description="Training metadata: path to CSV file or DataFrame."
    )

    val_x: Any | None = Field(
        default=None,
        description="Validation features: path(s) to CSV file(s) or numpy array."
    )

    val_y: Any | None = Field(
        default=None,
        description="Validation targets: path to CSV file, column indices, or numpy array."
    )

    val_group: Any | None = Field(
        default=None,
        description="Validation metadata: path to CSV file or DataFrame."
    )

    test_x: Any | None = Field(
        default=None,
        description="Test features: path(s) to CSV file(s) or numpy array."
    )

    test_y: Any | None = Field(
        default=None,
        description="Test targets: path to CSV file, column indices, or numpy array."
    )

    test_group: Any | None = Field(
        default=None,
        description="Test metadata: path to CSV file or DataFrame."
    )

    # --- Legacy format filters (for column selection from X) ---
    train_x_filter: list[int] | None = Field(
        default=None,
        description="Column indices to select from train_x."
    )

    train_y_filter: list[int] | None = Field(
        default=None,
        description="Column indices to select from train_y (or from train_x if train_y is None)."
    )

    train_group_filter: list[int] | None = Field(
        default=None,
        description="Column indices to select from train_group."
    )

    val_x_filter: list[int] | None = Field(
        default=None,
        description="Column indices to select from val_x."
    )

    val_y_filter: list[int] | None = Field(
        default=None,
        description="Column indices to select from val_y (or from val_x if val_y is None)."
    )

    val_group_filter: list[int] | None = Field(
        default=None,
        description="Column indices to select from val_group."
    )

    test_x_filter: list[int] | None = Field(
        default=None,
        description="Column indices to select from test_x."
    )

    test_y_filter: list[int] | None = Field(
        default=None,
        description="Column indices to select from test_y (or from test_x if test_y is None)."
    )

    test_group_filter: list[int] | None = Field(
        default=None,
        description="Column indices to select from test_group."
    )

    # --- Loading parameters (legacy format) ---
    global_params: LoadingParams | None = Field(
        default=None,
        description="Global loading parameters applied to all files."
    )

    train_params: LoadingParams | None = Field(
        default=None,
        description="Parameters applied to all training files."
    )

    val_params: LoadingParams | None = Field(
        default=None,
        description="Parameters applied to all validation files."
    )

    test_params: LoadingParams | None = Field(
        default=None,
        description="Parameters applied to all test files."
    )

    train_x_params: LoadingParams | list[LoadingParams] | None = Field(
        default=None,
        description="Parameters for loading train_x."
    )

    train_y_params: LoadingParams | None = Field(
        default=None,
        description="Parameters for loading train_y."
    )

    train_group_params: LoadingParams | None = Field(
        default=None,
        description="Parameters for loading train_group."
    )

    val_x_params: LoadingParams | list[LoadingParams] | None = Field(
        default=None,
        description="Parameters for loading val_x."
    )

    val_y_params: LoadingParams | None = Field(
        default=None,
        description="Parameters for loading val_y."
    )

    val_group_params: LoadingParams | None = Field(
        default=None,
        description="Parameters for loading val_group."
    )

    test_x_params: LoadingParams | list[LoadingParams] | None = Field(
        default=None,
        description="Parameters for loading test_x."
    )

    test_y_params: LoadingParams | None = Field(
        default=None,
        description="Parameters for loading test_y."
    )

    test_group_params: LoadingParams | None = Field(
        default=None,
        description="Parameters for loading test_group."
    )

    # --- Aggregation settings ---
    aggregate: str | bool | None = Field(
        default=None,
        description="Aggregation column name, True for y-based aggregation, or None."
    )

    aggregate_method: AggregateMethod | None = Field(
        default=None,
        description="Aggregation method: 'mean', 'median', or 'vote'."
    )

    aggregate_exclude_outliers: bool | None = Field(
        default=None,
        description="Whether to exclude outliers before aggregation."
    )

    # --- Experimental relational pipeline (roadmap N0-N2) ---
    # These are additive fields for source-aware heterogeneous repetitions. They
    # keep legacy outputs untouched while carrying the declared join contract to
    # the loader guardrails and the future relation materialisation path.
    experimental_relation_pipeline: bool | None = Field(
        default=None,
        description="Experimental opt-in flag for the source-aware relation pipeline; legacy loading remains unchanged unless relation helpers are invoked explicitly."
    )

    repetition_spec: dict[str, Any] | None = Field(
        default=None,
        description="Experimental source-aware repetition specification parsed by relation helpers for key-based multisource joins."
    )

    relations: dict[str, Any] | None = Field(
        default=None,
        description="Experimental relational identity declaration (sample/source/observation) consumed by the relation materialisation helpers."
    )

    representations: list[dict[str, Any]] | dict[str, Any] | None = Field(
        default=None,
        description="Experimental representation plan declaration for rep_fusion materialisation."
    )

    reducers: list[dict[str, Any]] | dict[str, Any] | None = Field(
        default=None,
        description="Experimental ReductionPlan declarations for scoring, refit, persistence and final output."
    )

    fit_influence: dict[str, Any] | None = Field(
        default=None,
        description="Experimental FitInfluencePolicy declaration for derived rows and cartesian representations."
    )

    meta_features: dict[str, Any] | None = Field(
        default=None,
        description="Experimental MetaFeaturePlan declaration for prediction-plane stacking/late fusion."
    )

    refit_slots: list[dict[str, Any]] | dict[str, Any] | None = Field(
        default=None,
        description="Experimental RefitSlotPlan declaration for scope-aware refit selection."
    )

    # --- New format (stubs for future implementation) ---
    files: list[FileConfig] | None = Field(
        default=None,
        description="List of file configurations (new format)."
    )

    sources: list[SourceConfig] | None = Field(
        default=None,
        description="Multi-source configuration for sensor fusion / multi-instrument data."
    )

    shared_targets: SharedTargetsConfig | list[SharedTargetsConfig] | None = Field(
        default=None,
        description="Shared targets configuration for multi-source datasets."
    )

    shared_metadata: SharedMetadataConfig | list[SharedMetadataConfig] | None = Field(
        default=None,
        description="Shared metadata configuration for multi-source datasets."
    )

    variations: list[VariationConfig] | None = Field(
        default=None,
        description="Feature variations configuration for preprocessed data or multi-variable datasets."
    )

    variation_mode: VariationMode | None = Field(
        default=None,
        description="How to handle feature variations: 'separate', 'concat', 'select', 'compare'."
    )

    variation_select: list[str] | None = Field(
        default=None,
        description="When variation_mode='select', list of variation names to use."
    )

    variation_prefix: bool | None = Field(
        default=None,
        description="When variation_mode='concat', whether to prefix column names with variation names."
    )

    # --- Fold configuration ---
    folds: FoldConfig | list[dict[str, Any]] | str | None = Field(
        default=None,
        description="Cross-validation fold configuration. Can be: "
                    "FoldConfig object, list of fold dicts, or path to fold file."
    )

    # --- Validators ---

    @field_validator("task_type", mode="before")
    @classmethod
    def normalize_task_type(cls, v: Any) -> TaskType | None:
        """Normalize task_type to enum."""
        if v is None:
            return None
        if isinstance(v, TaskType):
            return v
        if isinstance(v, str):
            try:
                return TaskType(v.lower())
            except ValueError:
                raise ValueError(
                    f"Invalid task_type: '{v}'. "
                    f"Valid values: {[t.value for t in TaskType]}"
                ) from None
        return cast(TaskType | None, v)

    @field_validator("aggregate_method", mode="before")
    @classmethod
    def normalize_aggregate_method(cls, v: Any) -> AggregateMethod | None:
        """Normalize aggregate_method to enum."""
        if v is None:
            return None
        if isinstance(v, AggregateMethod):
            return v
        if isinstance(v, str):
            try:
                return AggregateMethod(v.lower())
            except ValueError:
                raise ValueError(
                    f"Invalid aggregate_method: '{v}'. "
                    f"Valid values: {[m.value for m in AggregateMethod]}"
                ) from None
        return cast(AggregateMethod | None, v)

    @field_validator(
        "global_params", "train_params", "val_params", "test_params",
        "train_x_params", "train_y_params", "train_group_params",
        "val_x_params", "val_y_params", "val_group_params",
        "test_x_params", "test_y_params", "test_group_params",
        mode="before"
    )
    @classmethod
    def parse_loading_params(cls, v: Any) -> LoadingParams | None:
        """Parse dict to LoadingParams if needed."""
        if v is None:
            return None
        if isinstance(v, LoadingParams):
            return v
        if isinstance(v, dict):
            return LoadingParams(**v)
        return cast(LoadingParams | None, v)

    @field_validator("sources", mode="before")
    @classmethod
    def parse_sources(cls, v: Any) -> list[SourceConfig] | None:
        """Parse sources list to SourceConfig objects."""
        if v is None:
            return None
        if not isinstance(v, list):
            return cast(list[SourceConfig] | None, v)

        parsed = []
        for item in v:
            if isinstance(item, SourceConfig):
                parsed.append(item)
            elif isinstance(item, dict):
                parsed.append(SourceConfig(**item))
            else:
                raise ValueError(f"Invalid source config type: {type(item)}")
        return parsed

    @field_validator("shared_targets", mode="before")
    @classmethod
    def parse_shared_targets(cls, v: Any) -> SharedTargetsConfig | list[SharedTargetsConfig] | None:
        """Parse shared targets configuration."""
        if v is None:
            return None
        if isinstance(v, SharedTargetsConfig):
            return v
        if isinstance(v, dict):
            return SharedTargetsConfig(**v)
        if isinstance(v, list):
            return [
                SharedTargetsConfig(**item) if isinstance(item, dict) else item
                for item in v
            ]
        return cast(SharedTargetsConfig | list[SharedTargetsConfig] | None, v)

    @field_validator("shared_metadata", mode="before")
    @classmethod
    def parse_shared_metadata(cls, v: Any) -> SharedMetadataConfig | list[SharedMetadataConfig] | None:
        """Parse shared metadata configuration."""
        if v is None:
            return None
        if isinstance(v, SharedMetadataConfig):
            return v
        if isinstance(v, dict):
            return SharedMetadataConfig(**v)
        if isinstance(v, list):
            return [
                SharedMetadataConfig(**item) if isinstance(item, dict) else item
                for item in v
            ]
        return cast(SharedMetadataConfig | list[SharedMetadataConfig] | None, v)

    @field_validator("variations", mode="before")
    @classmethod
    def parse_variations(cls, v: Any) -> list[VariationConfig] | None:
        """Parse variations list to VariationConfig objects."""
        if v is None:
            return None
        if not isinstance(v, list):
            return cast(list[VariationConfig] | None, v)

        parsed = []
        for item in v:
            if isinstance(item, VariationConfig):
                parsed.append(item)
            elif isinstance(item, dict):
                parsed.append(VariationConfig(**item))
            else:
                raise ValueError(f"Invalid variation config type: {type(item)}")
        return parsed

    @field_validator("variation_mode", mode="before")
    @classmethod
    def normalize_variation_mode(cls, v: Any) -> VariationMode | None:
        """Normalize variation_mode to enum."""
        if v is None:
            return None
        if isinstance(v, VariationMode):
            return v
        if isinstance(v, str):
            try:
                return VariationMode(v.lower())
            except ValueError:
                raise ValueError(
                    f"Invalid variation_mode: '{v}'. "
                    f"Valid values: {[m.value for m in VariationMode]}"
                ) from None
        return cast(VariationMode | None, v)

    @model_validator(mode="after")
    def validate_data_sources(self) -> "DatasetConfigSchema":
        """Validate that at least one data source is specified."""
        has_legacy = self.train_x is not None or self.test_x is not None
        has_files = self.files is not None and len(self.files) > 0
        has_sources = self.sources is not None and len(self.sources) > 0
        has_variations = self.variations is not None and len(self.variations) > 0

        if not has_legacy and not has_files and not has_sources and not has_variations:
            # This is a warning, not an error - empty configs are allowed
            # The actual error will be raised when trying to load data
            pass

        # Validate variation_select if provided
        if self.variation_select and self.variations:
            variation_names = {v.name for v in self.variations}
            unknown_variations = set(self.variation_select) - variation_names
            if unknown_variations:
                raise ValueError(
                    f"variation_select contains unknown variation names: {unknown_variations}. "
                    f"Available variations: {variation_names}"
                )

        # Validate variation_mode 'select' requires variation_select
        if self.variation_mode == VariationMode.SELECT and not self.variation_select:
            raise ValueError(
                "variation_mode='select' requires 'variation_select' to specify which variations to use."
            )

        return self

    # --- Utility methods ---

    def get_effective_params(
        self,
        partition: str,
        data_type: str
    ) -> LoadingParams:
        """Get effective loading parameters for a specific data file.

        Parameters are merged with precedence: specific > partition > global.

        Args:
            partition: 'train', 'val', or 'test'
            data_type: 'x', 'y', or 'group'

        Returns:
            Merged LoadingParams.
        """
        # Start with global params
        result = self.global_params or LoadingParams()

        # Merge partition-level params
        partition_params = self.val_params if partition == "val" else (
            self.train_params if partition == "train" else self.test_params
        )
        if partition_params:
            result = partition_params.merge_with(result)

        # Merge file-specific params
        file_params_attr = f"{partition}_{data_type}_params"
        file_params = getattr(self, file_params_attr, None)
        if file_params:
            if isinstance(file_params, list):
                raise ValueError("Per-source feature parameters require selecting a source; use the positional loader's per-source merge.")
            result = file_params.merge_with(result)

        return result

    def is_multi_source(self) -> bool:
        """Check if this config has multiple feature sources."""
        # Legacy format multi-source
        if isinstance(self.train_x, list) and len(self.train_x) > 1:
            return True
        if isinstance(self.test_x, list) and len(self.test_x) > 1:
            return True
        if isinstance(self.val_x, list) and len(self.val_x) > 1:
            return True
        # New format multi-source
        return bool(self.sources is not None and len(self.sources) > 1)

    def is_sources_format(self) -> bool:
        """Check if this config uses the new sources format."""
        return self.sources is not None and len(self.sources) > 0

    def get_source_names(self) -> list[str]:
        """Get names of all sources in this config.

        Returns:
            List of source names, or empty list if not multi-source.
        """
        if self.sources:
            return [s.name for s in self.sources]
        return []

    def get_source_count(self) -> int:
        """Get the number of feature sources.

        Returns:
            Number of sources (1 for single-source, >1 for multi-source).
        """
        if self.sources:
            return len(self.sources)
        # Legacy format
        if isinstance(self.train_x, list):
            return len(self.train_x)
        if isinstance(self.test_x, list):
            return len(self.test_x)
        if isinstance(self.val_x, list):
            return len(self.val_x)
        return 1

    def is_variations_format(self) -> bool:
        """Check if this config uses the variations format."""
        return self.variations is not None and len(self.variations) > 0

    def get_variation_names(self) -> list[str]:
        """Get names of all variations in this config.

        Returns:
            List of variation names, or empty list if no variations.
        """
        if self.variations:
            return [v.name for v in self.variations]
        return []

    def get_variation_count(self) -> int:
        """Get the number of feature variations.

        Returns:
            Number of variations.
        """
        if self.variations:
            return len(self.variations)
        return 0

    def get_selected_variations(self) -> list[VariationConfig]:
        """Get the variations to use based on variation_mode and variation_select.

        For mode='select', returns only the selected variations.
        For other modes, returns all variations.

        Returns:
            List of VariationConfig objects to use.
        """
        if not self.variations:
            return []

        if self.variation_mode == VariationMode.SELECT and self.variation_select:
            selected = []
            for v in self.variations:
                if v.name in self.variation_select:
                    selected.append(v)
            return selected

        return list(self.variations)

    @staticmethod
    def _feature_file_params(source: SourceConfig | VariationConfig, path: str) -> dict[str, Any]:
        """Merge source and file parameters, retaining a placeholder per path."""
        params = source.params.model_dump(exclude_none=True) if source.params else {}
        for file in source.files or []:
            if isinstance(file, str):
                continue
            definition = file if isinstance(file, dict) else file.model_dump(exclude_none=True)
            if definition["path"] == path:
                params.update(definition.get("params") or {})
        return params

    def variations_to_legacy_format(self) -> dict[str, Any]:
        """Convert variations format to legacy format for backward compatibility.

        This converts the variations syntax to the train_x/test_x format
        that existing loaders understand. The conversion depends on variation_mode:

        - separate: Supports a single variation; multiple variations are refused
        - concat: Returns list of paths to be concatenated
        - select: Returns config for selected variations only
        - compare: Supports a single variation; multiple variations are refused

        Returns:
            Dictionary with legacy format configuration.
        """
        if not self.variations:
            return self.to_dict()

        result = self.model_dump(exclude_none=True, exclude={
            "sources", "variations", "files", "variation_mode", "variation_select", "variation_prefix",
        })

        # Get variations to use
        variations_to_use = self.get_selected_variations()
        mode = self.variation_mode or VariationMode.SEPARATE

        if mode in (VariationMode.SEPARATE, VariationMode.COMPARE):
            if len(variations_to_use) > 1:
                raise ValueError(
                    f"variation_mode='{mode.value}' with multiple variations is not supported by DatasetConfigs. "
                    "Provide independent dataset configs for separate runs, or use concat/select explicitly."
                )
            if variations_to_use:
                first_var = variations_to_use[0]
                train_paths = first_var.get_train_paths()
                test_paths = first_var.get_test_paths()

                if train_paths:
                    result['train_x'] = train_paths[0] if len(train_paths) == 1 else train_paths
                if test_paths:
                    result['test_x'] = test_paths[0] if len(test_paths) == 1 else test_paths

                for partition, paths in (('train', train_paths), ('test', test_paths)):
                    if paths:
                        params = [self._feature_file_params(first_var, path) for path in paths]
                        result[f'{partition}_x_params'] = params if len(params) > 1 else params[0]

        elif mode in (VariationMode.CONCAT, VariationMode.SELECT):
            # Concatenate all variations (multi-source style)
            train_x_paths = []
            test_x_paths = []
            train_x_params = []
            test_x_params = []

            for var in variations_to_use:
                train_paths = var.get_train_paths()
                test_paths = var.get_test_paths()

                if train_paths:
                    train_x_paths.extend(train_paths)
                    for path in train_paths:
                        train_x_params.append(self._feature_file_params(var, path))

                if test_paths:
                    test_x_paths.extend(test_paths)
                    for path in test_paths:
                        test_x_params.append(self._feature_file_params(var, path))

            if train_x_paths:
                result['train_x'] = train_x_paths if len(train_x_paths) > 1 else train_x_paths[0]
            if test_x_paths:
                result['test_x'] = test_x_paths if len(test_x_paths) > 1 else test_x_paths[0]
            if train_x_params:
                result['train_x_params'] = train_x_params if len(train_x_params) > 1 else train_x_params[0]
            if test_x_params:
                result['test_x_params'] = test_x_params if len(test_x_params) > 1 else test_x_params[0]

        # Handle shared targets
        if self.shared_targets:
            targets_list = self.shared_targets if isinstance(self.shared_targets, list) else [self.shared_targets]
            for targets in targets_list:
                if targets.partition == PartitionType.TRAIN or targets.partition == 'train' or targets.partition is None:
                    result['train_y'] = targets.path
                    if targets.params:
                        result['train_y_params'] = targets.params.model_dump(exclude_none=True)
                if targets.partition == PartitionType.TEST or targets.partition == 'test' or targets.partition is None:
                    result['test_y'] = targets.path
                    if targets.params:
                        result['test_y_params'] = targets.params.model_dump(exclude_none=True)

        # Handle shared metadata
        if self.shared_metadata:
            metadata_list = self.shared_metadata if isinstance(self.shared_metadata, list) else [self.shared_metadata]
            for metadata in metadata_list:
                if metadata.partition == PartitionType.TRAIN or metadata.partition == 'train' or metadata.partition is None:
                    result['train_group'] = metadata.path
                    if metadata.params:
                        result['train_group_params'] = metadata.params.model_dump(exclude_none=True)
                if metadata.partition == PartitionType.TEST or metadata.partition == 'test' or metadata.partition is None:
                    result['test_group'] = metadata.path
                    if metadata.params:
                        result['test_group_params'] = metadata.params.model_dump(exclude_none=True)

        # Store variation metadata for advanced processing
        result['_variations'] = [
            {
                'name': v.name,
                'description': v.description,
                'files': [f if isinstance(f, (str, dict)) else f.model_dump(exclude_none=True) for f in v.files or []],
                'preprocessing_applied': [p.model_dump() for p in v.preprocessing_applied] if v.preprocessing_applied else None,
                'params': v.params.model_dump(exclude_none=True) if v.params else None,
            }
            for v in variations_to_use
        ]
        result['_variation_mode'] = mode.value if mode else None

        return result

    def to_legacy_format(self) -> dict[str, Any]:
        """Convert sources or variations format to legacy format for backward compatibility.

        This converts the sources/variations syntax to the train_x/test_x array syntax
        that existing loaders understand.

        Returns:
            Dictionary with legacy format configuration.
        """
        # Check for variations format first
        if self.is_variations_format():
            return self.variations_to_legacy_format()

        if not self.sources:
            return self.to_dict()

        result = self.model_dump(exclude_none=True, exclude={
            "sources", "variations", "files", "variation_mode", "variation_select", "variation_prefix",
        })

        # Convert sources to train_x/test_x lists
        train_x_paths = []
        test_x_paths = []
        train_x_params = []
        test_x_params = []

        for source in self.sources:
            train_paths = source.get_train_paths()
            test_paths = source.get_test_paths()

            if train_paths:
                train_x_paths.extend(train_paths)
                for path in train_paths:
                    train_x_params.append(self._feature_file_params(source, path))

            if test_paths:
                test_x_paths.extend(test_paths)
                for path in test_paths:
                    test_x_params.append(self._feature_file_params(source, path))

        if train_x_paths:
            result['train_x'] = train_x_paths if len(train_x_paths) > 1 else train_x_paths[0]
        if test_x_paths:
            result['test_x'] = test_x_paths if len(test_x_paths) > 1 else test_x_paths[0]

        if train_x_params:
            result['train_x_params'] = train_x_params if len(train_x_params) > 1 else train_x_params[0]
        if test_x_params:
            result['test_x_params'] = test_x_params if len(test_x_params) > 1 else test_x_params[0]

        # Handle shared targets
        if self.shared_targets:
            targets_list = self.shared_targets if isinstance(self.shared_targets, list) else [self.shared_targets]
            for targets in targets_list:
                if targets.partition == PartitionType.TRAIN or targets.partition == 'train' or targets.partition is None:
                    result['train_y'] = targets.path
                    if targets.params:
                        result['train_y_params'] = targets.params.model_dump(exclude_none=True)
                if targets.partition == PartitionType.TEST or targets.partition == 'test' or targets.partition is None:
                    result['test_y'] = targets.path
                    if targets.params:
                        result['test_y_params'] = targets.params.model_dump(exclude_none=True)

        # Handle shared metadata
        if self.shared_metadata:
            metadata_list = self.shared_metadata if isinstance(self.shared_metadata, list) else [self.shared_metadata]
            for metadata in metadata_list:
                if metadata.partition == PartitionType.TRAIN or metadata.partition == 'train' or metadata.partition is None:
                    result['train_group'] = metadata.path
                    if metadata.params:
                        result['train_group_params'] = metadata.params.model_dump(exclude_none=True)
                if metadata.partition == PartitionType.TEST or metadata.partition == 'test' or metadata.partition is None:
                    result['test_group'] = metadata.path
                    if metadata.params:
                        result['test_group_params'] = metadata.params.model_dump(exclude_none=True)

        # Store source metadata for advanced processing
        result['_sources'] = [
            {
                'name': s.name,
                'link_by': s.link_by,
                'params': s.params.model_dump(exclude_none=True) if s.params else None,
                'files': [f if isinstance(f, str) else f.model_dump(exclude_none=True) if isinstance(f, BaseModel) else f for f in s.files] if s.files else None,
            }
            for s in self.sources
        ]

        # Carry experimental relational fields through to the legacy dict so the
        # loader guardrails and (phase N3) relation materialisation can see them.
        if self.experimental_relation_pipeline is not None:
            result['experimental_relation_pipeline'] = self.experimental_relation_pipeline
        if self.repetition_spec is not None:
            result['repetition_spec'] = self.repetition_spec
        if self.relations is not None:
            result['relations'] = self.relations
        if self.representations is not None:
            result['representations'] = self.representations
        if self.reducers is not None:
            result['reducers'] = self.reducers
        if self.fit_influence is not None:
            result['fit_influence'] = self.fit_influence
        if self.meta_features is not None:
            result['meta_features'] = self.meta_features
        if self.refit_slots is not None:
            result['refit_slots'] = self.refit_slots

        return result

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary, excluding None values."""
        return self.model_dump(exclude_none=True)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DatasetConfigSchema":
        """Create from dictionary."""
        return cls(**data)
