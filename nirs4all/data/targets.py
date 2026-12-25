"""Target data management with processing chains."""

import warnings
from datetime import datetime
from typing import Any, Optional, Union

import numpy as np
import pandas as pd
from sklearn.base import TransformerMixin
from sklearn.preprocessing import FunctionTransformer

from nirs4all.core.task_detection import detect_task_type
from nirs4all.core.task_type import TaskType
from nirs4all.data._targets.converters import ColumnWiseTransformer, NumericConverter, read_numbers

# Re-export for backward compatibility
from nirs4all.data._targets.encoders import FlexibleLabelEncoder  # noqa: F401
from nirs4all.data._targets.processing_chain import ProcessingChain
from nirs4all.data._targets.transformers import TargetTransformer
from nirs4all.data.types import SampleIndices


class Targets:
    """
    Target manager that stores target arrays with processing chains.

    Manages multiple versions of target data (raw, numeric, scaled, etc.) with
    processing ancestry tracking and transformation capabilities. Delegates
    specialized operations to helper components for better maintainability.

    Attributes:
        num_samples (int): Number of samples in target data
        num_targets (int): Number of target variables
        num_classes (int): Number of unique classes (for classification tasks)
        num_processings (int): Number of processing versions
        processing_ids (list of str): Names of available processings

    Examples:
        >>> targets = Targets()
        >>> targets.add_targets(np.array([1, 2, 3, 1, 2]))
        >>> targets.num_samples
        5
        >>> targets.num_classes
        3

        >>> # Add scaled version
        >>> from sklearn.preprocessing import StandardScaler
        >>> scaler = StandardScaler()
        >>> scaled_data = scaler.fit_transform(targets.get_targets('numeric'))
        >>> targets.add_processed_targets('scaled', scaled_data, 'numeric', scaler)

        >>> # Transform predictions back to numeric space
        >>> predictions = model.predict(X_test)
        >>> numeric_preds = targets.transform_predictions(
        ...     predictions, 'scaled', 'numeric'
        ... )

    See Also:
        ProcessingChain: Manages processing ancestry
        NumericConverter: Converts raw data to numeric
        TargetTransformer: Transforms predictions between states
    """

    #: Refuse a regression target cell that holds no number, instead of reading it as missing.
    refuse_missing: bool = False

    def __init__(self) -> None:
        """Initialize empty target manager."""
        # Core data storage
        self._data: dict[str, np.ndarray] = {}

        # Delegate to specialized components
        self._processing_chain = ProcessingChain()
        self._converter = NumericConverter()
        self._transformer = TargetTransformer(self._processing_chain)

        # Performance caching
        self._stats_cache: dict[str, Any] = {}

        # Task type detection
        self._task_type: TaskType | None = None
        self._task_type_forced: bool = False  # If True, task type was explicitly set and should not be re-detected
        self._task_type_by_processing: dict[str, TaskType] = {}  # Track task_type per processing

    def __repr__(self) -> str:
        """
        Return unambiguous string representation.

        Returns:
            str: String showing samples, targets, and processings
        """
        return (
            f"Targets(samples={self.num_samples}, "
            f"targets={self.num_targets}, "
            f"processings={self._processing_chain.processing_ids})"
        )

    def __str__(self) -> str:
        """
        Return readable string representation with statistics.

        Returns:
            str: Multi-line string with processing statistics

        Notes:
        - Skips 'raw' processing in display
        - Shows min/max/mean for numeric processings
        - Computed statistics are not cached
        """
        if self.num_samples == 0:
            return "Targets:\n(empty)"

        # Show statistics for each processing (excluding "raw")
        processing_stats: list[tuple[str, float | str, float | str, float | str]] = []
        for proc_name in self._processing_chain.processing_ids:
            if proc_name == "raw":
                continue  # Skip raw processing in display

            data = self._data[proc_name]
            if np.issubdtype(data.dtype, np.number) and data.size > 0:
                try:
                    min_val = round(float(np.min(data)), 3)
                    max_val = round(float(np.max(data)), 3)
                    mean_val = round(float(np.mean(data)), 3)
                    processing_stats.append((proc_name, min_val, max_val, mean_val))
                except (TypeError, ValueError):
                    # Skip non-numeric data
                    processing_stats.append((proc_name, "N/A", "N/A", "N/A"))
            else:
                processing_stats.append((proc_name, "N/A", "N/A", "N/A"))

        # Format output
        visible_processings = [p for p in self._processing_chain.processing_ids if p != "raw"]
        result = f"Targets: (samples={self.num_samples}, targets={self.num_targets}, processings={visible_processings})"

        for proc_name, min_v, max_v, mean_v in processing_stats:
            result += f"\n- {proc_name}: min={min_v}, max={max_v}, mean={mean_v}"

        return result

    @property
    def num_samples(self) -> int:
        """
        Get the number of samples.

        Returns:
            int: Number of samples (0 if no data)
        """
        if not self._data:
            return 0
        # Use first available processing to get sample count
        first_data = next(iter(self._data.values()))
        return int(first_data.shape[0])

    @property
    def num_targets(self) -> int:
        """
        Get the number of target variables.

        Returns:
            int: Number of targets (0 if no data)
        """
        if not self._data:
            return 0
        # Use first available processing to get target count
        first_data = next(iter(self._data.values()))
        return int(first_data.shape[1])

    @property
    def num_processings(self) -> int:
        """
        Get the number of unique processings.

        Returns:
            int: Number of processing versions
        """
        return self._processing_chain.num_processings

    @property
    def processing_ids(self) -> list[str]:
        """
        Get the list of processing IDs.

        Returns:
            list of str: Copy of processing names
        """
        return self._processing_chain.processing_ids

    @property
    def num_classes(self) -> int:
        """
        Get the number of unique classes from numeric targets.

        Returns:
            int: Number of unique classes

        Raises:
            ValueError: If no target data available
            ValueError: If numeric targets not available

        Notes:
        - Uses numeric targets (not raw)
        - For multi-target, uses first column
        - Result is cached until data changes
        - NaN values are excluded from count
        """
        # Check cache first
        if 'num_classes' in self._stats_cache:
            return int(self._stats_cache['num_classes'])

        if self.num_samples == 0:
            raise ValueError("Cannot compute num_classes: no target data available")

        # Get numeric targets (all samples)
        y_numeric = self._data.get("numeric")
        if y_numeric is None:
            raise ValueError("Cannot compute num_classes: numeric targets not available")

        # For multi-target, use first column (typical for classification)
        if y_numeric.ndim > 1:
            y_numeric = y_numeric[:, 0]

        # Count unique classes
        unique_classes = np.unique(y_numeric[~np.isnan(y_numeric)])
        num_classes = len(unique_classes)

        # Cache result
        self._stats_cache['num_classes'] = num_classes
        return num_classes

    @property
    def task_type(self) -> TaskType | None:
        """
        Get the detected task type.

        Returns:
            TaskType enum or None if no targets added
        """
        return self._task_type

    @property
    def task_type_forced(self) -> bool:
        """Check if task type was explicitly forced (disabling auto-detection)."""
        return self._task_type_forced

    def set_task_type(self, task_type: TaskType, forced: bool = True) -> None:
        """
        Set the task type explicitly.

        Args:
            task_type: TaskType enum value
            forced: If True, prevents auto-detection from overriding this value
                   in subsequent processing (e.g., after MinMaxScaler). Default True.
        """
        if forced and task_type == TaskType.REGRESSION and "raw" in self._data:
            # Dataset loaders commonly apply the explicit task after ingestion.
            # Undo automatic categorical encoding before any derived processing
            # is created; changing just the task label leaves scientifically
            # different targets in the numeric training view.
            raw = self._data["raw"]
            numeric, transformer = self._converter.convert(
                self._read_measurements(raw), task_type=task_type,
                numeric_dtype=np.float32 if np.can_cast(raw.dtype, np.float32) else np.float64,
            )
            if not np.array_equal(numeric, self._data["numeric"], equal_nan=True) or not isinstance(self._processing_chain.get_transformer("numeric"), FunctionTransformer):
                if self.num_processings > 2:
                    raise ValueError("Set regression task_type before target preprocessing: derived processings already use encoded class targets")
                chain = ProcessingChain()
                chain.add_processing("raw")
                chain.add_processing("numeric", ancestor="raw", transformer=transformer)
                self._data["numeric"] = numeric
                self._processing_chain = chain
                self._transformer = TargetTransformer(chain)
                self._stats_cache.clear()
            self._task_type_by_processing["raw"] = task_type
            self._task_type_by_processing["numeric"] = task_type
        self._task_type = task_type
        self._task_type_forced = forced

    def _read_measurements(self, targets: np.ndarray, first_row: int = 0) -> np.ndarray:
        """Read regression targets given as text; a cell that is no number is a missing target."""
        if targets.dtype.kind not in "OUS":
            return targets
        numbers, unread = read_numbers(targets)
        if not unread.any():
            return numbers
        if first_row == 0 and (np.isnan(numbers).all(axis=0) & unread.any(axis=0)).any():
            raise ValueError("Explicit regression targets must contain numeric values")
        cells = [
            f"row {first_row + row}{f', column {column}' if targets.shape[1] > 1 else ''}: {str(targets[row, column])!r}"
            for row, column in np.argwhere(unread)
        ]
        shown = "; ".join(cells[:10]) + (f"; and {len(cells) - 10} more" if len(cells) > 10 else "")
        message = f"{len(cells)} target cell(s) are not numbers (rows count from 0, training rows first): {shown}."
        if self.refuse_missing:
            raise ValueError(f"{message} Missing targets are refused here (na_policy 'abort').")
        warnings.warn(
            f"{message} A regression reads them as missing targets: their rows take no part in training and scores. "
            "Write a decimal point and no thousands separator, as in 1234.5.",
            UserWarning, stacklevel=3,
        )
        return numbers

    def get_task_type_for_processing(self, processing: str) -> TaskType | None:
        """
        Get the task type for a specific processing.

        This method allows retrieving the task type that was detected when a specific
        processing was added. Useful for understanding how different transformations
        (e.g., discretization, binning) affect the task type.

        Args:
            processing (str): Processing name to query

        Returns:
            Optional[TaskType]: Task type for the processing, or None if not available

        Examples:
            >>> targets.add_targets([1.0, 2.0, 3.0, 4.0, 5.0])
            >>> targets.get_task_type_for_processing('numeric')
            TaskType.REGRESSION

            >>> # After discretization
            >>> targets.add_processed_targets('binned', [0, 0, 1, 1, 2], 'numeric')
            >>> targets.get_task_type_for_processing('binned')
            TaskType.MULTICLASS_CLASSIFICATION
        """
        return self._task_type_by_processing.get(processing)

    def add_targets(
        self, targets: np.ndarray | list | tuple, *, fit_indices: list[int] | np.ndarray | None = None,
        preserve_regression_precision: bool = False, training_rows: np.ndarray | None = None,
    ) -> None:
        """
        Add target samples. Can be called multiple times to append.

        Automatically creates 'raw' and 'numeric' processings on first call.
        Subsequent calls append to existing data.

        Args:
            targets (array-like): Target data as 1D (single target) or 2D (multiple targets)
            fit_indices: Optional training rows used to fit the initial numeric
                converter and infer the task. All rows retain their original
                order. Classification labels outside this subset must already
                occur in it. Only supported on the first call.
            training_rows: Rows that number the classes when a later call adds
                targets. A class that only other rows have comes after them.
                All rows by default.
            preserve_regression_precision: Keep typed regression measurements in
                double precision when converting them for the DAG.

        Raises:
            ValueError: If processings beyond 'raw' and 'numeric' exist
            ValueError: If target dimensions don't match existing data

        Notes:
        - First call: creates 'raw' and 'numeric' processings
        - Subsequent calls: appends to existing arrays. Class labels are
          numbered again over all parts, as if they were added at once.
        - Invalidates statistics cache

        Examples:
        >>> targets = Targets()
        >>> targets.add_targets([1, 2, 3])
        >>> targets.num_samples
        3
        >>> targets.add_targets([4, 5])
        >>> targets.num_samples
        5
        """
        if self.num_processings > 2:  # Allow if only "raw" and "numeric" exist
            raise ValueError("Cannot add new samples after additional processings have been created.")

        targets = np.asarray(targets)
        if targets.ndim == 1:
            targets = targets.reshape(-1, 1)
        elif targets.ndim != 2:
            raise ValueError(f"Targets must be 1D or 2D array, got {targets.ndim}D")
        if targets.dtype.kind == "O":
            missing = pd.isna(targets)
            if not missing.all() and all(isinstance(cell, (bool, int, float, np.bool_, np.number)) for cell in targets[~missing]):
                # Numbers and booleans in an object array are the same targets as in an array of numbers.
                targets = np.array([np.nan if gap else cell for cell, gap in zip(targets.flat, missing.flat, strict=True)]).reshape(targets.shape)
        if targets.dtype.kind == "b":
            targets = targets.astype(np.int64)  # False and True are the classes 0 and 1.
        if targets.dtype.kind in "OSU":
            if any(isinstance(cell, bytes) for cell in targets.flat):  # Text from a file that was not decoded, such as HDF5. Archives hold text.
                targets = np.array([cell.decode() if isinstance(cell, bytes) else cell for cell in targets.flat], dtype=object).reshape(targets.shape)
            # NumPy writes a missing value as "nan" when it makes a text array.
            empty = np.array([isinstance(cell, str) and cell.strip() in ("", "nan", "NaN") for cell in targets.flat], dtype=bool).reshape(targets.shape)
            if empty.any():  # An empty cell of a file is a missing target: an empty text in an array is the same.
                warnings.warn(f"{int(empty.any(axis=1).sum())} rows have an empty text or 'nan' as target. This is a missing target, not a class: "
                              "these rows take no part in the fits and scores. If it is a class, give it a name.", UserWarning, stacklevel=2)
                targets = targets.astype(object)
                targets[empty] = np.nan

        selected = None
        if fit_indices is not None:
            if self.num_processings != 0:
                raise ValueError("fit_indices can only be supplied when initializing targets")
            selected = np.asarray(fit_indices)
            if selected.ndim != 1 or selected.size == 0 or selected.dtype.kind not in "iu":
                raise ValueError("fit_indices must be a nonempty one-dimensional array of integer row indices")
            if np.any(selected < 0) or np.any(selected >= len(targets)) or len(np.unique(selected)) != len(selected):
                raise ValueError("fit_indices must contain distinct row indices within the target array")

        classes = self._data["numeric"] if self.num_processings else None
        if classes is not None and targets.shape[1] == self.num_targets and (
            self._task_type != TaskType.REGRESSION or not self._task_type_forced and np.unique(classes[~np.isnan(classes)]).size < 2
        ):
            # A later part can hold a class that the first one did not have: number the classes of all parts together.
            targets = np.vstack([self._data["raw"], targets])
            known = np.arange(len(targets)) if training_rows is None else np.asarray(training_rows)
            known = known[known < len(targets)]
            selected = known if known.size else None
            self._data.clear()
            self._processing_chain = ProcessingChain()
            self._transformer = TargetTransformer(self._processing_chain)

        # First time: initialize structure
        if self.num_processings == 0:
            measured = self._read_measurements(targets) if self._task_type_forced and self._task_type == TaskType.REGRESSION else targets
            fit_targets = measured if selected is None else measured[selected]
            detected_task = self._task_type if self._task_type_forced else None
            if detected_task is None and fit_targets.size > 0 and np.issubdtype(fit_targets.dtype, np.number):
                # Infer from original training precision: float32 storage may
                # round continuous measurements to apparent integer classes.
                detected_task = detect_task_type(fit_targets)
            preserve = preserve_regression_precision and detected_task == TaskType.REGRESSION
            dtype = np.float64 if preserve else np.float32
            numeric_fit, transformer = self._converter.convert(
                fit_targets, task_type=detected_task if self._task_type_forced or preserve else None,
                numeric_dtype=dtype,
            )
            if detected_task is None and numeric_fit.size > 0:
                detected_task = detect_task_type(numeric_fit)
            if (detected_task is not None and detected_task.is_classification and targets.dtype.kind in "MO"
                    and any(isinstance(cell, (datetime, np.datetime64)) for cell in targets.flat)):
                raise ValueError("A date with a time cannot be the name of a class. Write the classes as text, such as y.astype(str).")
            if selected is not None:
                if fit_indices is not None and detected_task is not None and detected_task.is_classification:
                    for column in range(targets.shape[1]):
                        if not np.isin(targets[:, column], fit_targets[:, column]).all():
                            raise ValueError(f"Classification target column {column} contains labels absent from training; unknown held-out classes are unsupported. For a regression on integer values, declare task_type='regression'")
                numeric_data, _ = self._converter.convert(measured, existing_transformer=transformer, numeric_dtype=dtype)
            else:
                numeric_data = numeric_fit
            # Add "raw" processing (preserves original data types)
            self._data["raw"] = targets.copy()
            self._processing_chain.add_processing("raw", ancestor=None, transformer=None)

            # Automatically create "numeric" processing (converts to numeric format)
            self._data["numeric"] = numeric_data
            self._processing_chain.add_processing("numeric", ancestor="raw", transformer=transformer)

            # Retain the task inferred from the original training labels.
            if detected_task is not None:
                self._task_type = detected_task
                self._task_type_by_processing['numeric'] = detected_task
                # Also store for 'raw' if it exists
                if 'raw' in self._data:
                    self._task_type_by_processing['raw'] = detected_task
        else:
            # Subsequent times: append to existing data
            if targets.shape[1] != self.num_targets:
                raise ValueError(f"Target data has {targets.shape[1]} targets, expected {self.num_targets}")

            # Update numeric data using existing transformer
            transformer = self._processing_chain.get_transformer("numeric")
            keeps_values = isinstance(transformer, FunctionTransformer) or (
                isinstance(transformer, ColumnWiseTransformer) and not any(transformer.column_transformers.values())
            )
            measured = self._read_measurements(targets, self.num_samples) if keeps_values and self._task_type == TaskType.REGRESSION else targets
            numeric_data, _ = self._converter.convert(
                measured,
                transformer,
                numeric_dtype=np.float64 if preserve_regression_precision and self._task_type == TaskType.REGRESSION
                else self._data["numeric"].dtype.type,
            )
            self._data["raw"] = np.vstack([self._data["raw"], targets])
            self._data["numeric"] = np.vstack([self._data["numeric"], numeric_data])

        # Invalidate cache
        self._stats_cache.clear()

    def add_processed_targets(self,
                              processing_name: str,
                              targets: np.ndarray | list | tuple,
                              ancestor: str = "numeric",
                              transformer: TransformerMixin | None = None,
                              mode: str = "train") -> None:
        """
        Add processed version of target data.

        Args:
            processing_name (str): Unique name for this processing
            targets (array-like): Processed target data (same number of samples)
            ancestor (str, optional): Source processing name. Defaults to 'numeric'.
            transformer (TransformerMixin, optional): Transformer used to create this processing
            mode (str, optional): Mode for validation ('train' enforces shape checks). Defaults to 'train'.

        Raises:
            ValueError: If processing_name already exists
            ValueError: If ancestor doesn't exist
            ValueError: If shape doesn't match existing data (in train mode)

        Examples:
        >>> from sklearn.preprocessing import StandardScaler
        >>> scaler = StandardScaler()
        >>> scaled = scaler.fit_transform(targets.get_targets('numeric'))
        >>> targets.add_processed_targets('scaled', scaled, 'numeric', scaler)
        """
        if self._processing_chain.has_processing(processing_name):
            raise ValueError(f"Processing '{processing_name}' already exists")

        if not self._processing_chain.has_processing(ancestor):
            raise ValueError(f"Ancestor processing '{ancestor}' does not exist")

        targets = np.asarray(targets)
        if mode == "train":
            if targets.ndim == 1:
                targets = targets.reshape(-1, 1)
            elif targets.ndim != 2:
                raise ValueError(f"Targets must be 1D or 2D array, got {targets.ndim}D")

            if targets.shape[0] != self.num_samples:
                raise ValueError(f"Target data has {targets.shape[0]} samples, expected {self.num_samples}")

            if targets.shape[1] != self.num_targets:
                raise ValueError(f"Target data has {targets.shape[1]} targets, expected {self.num_targets}")

        self._data[processing_name] = targets.copy()
        self._processing_chain.add_processing(processing_name, ancestor, transformer)
        self._stats_cache.clear()

        # Re-detect task type after adding processed targets (e.g., discretization may change regression to classification)
        # But only if task type was not explicitly forced
        if targets.size > 0:
            new_task_type = detect_task_type(targets)
            self._task_type_by_processing[processing_name] = new_task_type

            # Only update global task_type if not forced
            if not self._task_type_forced and self._task_type != new_task_type:
                print(f"⚠️  Task type changed: {self._task_type.value if self._task_type else 'None'} → {new_task_type.value} "
                      f"(processing '{processing_name}')")
                self._task_type = new_task_type

    def get_targets(self,
                    processing: str = "numeric",
                    indices: list[int] | np.ndarray | None = None) -> np.ndarray:
        """
        Get target data for a specific processing.

        Args:
            processing (str, optional): Processing name to retrieve. Defaults to 'numeric'.
            indices (array-like of int, optional): Sample indices to retrieve (None for all)

        Returns:
            np.ndarray: Target array of shape (n_samples, n_targets) or
            (selected_samples, n_targets)

        Raises:
            ValueError: If processing doesn't exist

        Examples:
        >>> targets.get_targets('numeric')
        array([[1.], [2.], [3.]])

        >>> targets.get_targets('numeric', indices=[0, 2])
        array([[1.], [3.]])
        """
        if not self._processing_chain.has_processing(processing):
            available = self._processing_chain.processing_ids
            raise ValueError(f"Processing '{processing}' not found. Available: {available}")

        data = self._data[processing]

        if indices is None:
            return data.copy()

        indices = np.asarray(indices, dtype=int)
        return np.asarray(data[indices])

    def y(self,
          indices: SampleIndices,
          processing: str) -> np.ndarray:
        """
        Convenience method to get targets with indices.

        Alias for get_targets with different parameter order.

        Args:
            indices (array-like of int): Sample indices to retrieve
            processing (str): Processing name

        Returns:
            np.ndarray: Target array for specified indices

        Examples:
        >>> targets.y([0, 1, 2], 'numeric')
        array([[1.], [2.], [3.]])
        """
        if len(self._data) == 0:
            return np.array([])

        # Unlabeled trailing samples have no stored target row. Preserve the
        # requested order of the labeled samples, including repeated origins.
        indices = np.asarray(indices, dtype=int)
        return self.get_targets(processing, indices[indices < self.num_samples])

    def get_processing_ancestry(self, processing: str) -> list[str]:
        """
        Get the full ancestry chain for a processing.

        Args:
            processing (str): Processing name

        Returns:
            list of str: Processing names from root to specified processing

        Raises:
            ValueError: If processing doesn't exist

        Examples:
        >>> targets.get_processing_ancestry('scaled')
        ['raw', 'numeric', 'scaled']
        """
        return self._processing_chain.get_ancestry(processing)

    def invert_transform(self,
                         y_pred: np.ndarray,
                         from_processing: str,
                         to_processing: str = "raw") -> np.ndarray:
        """
        Inverse transform predictions from one processing back to another.

        Args:
            y_pred (np.ndarray): Predictions to transform
            from_processing (str): Source processing name
            to_processing (str, optional): Target processing name. Defaults to 'raw'.

        Returns:
            np.ndarray: Inverse transformed predictions

        Notes:
        This method delegates to transform_predictions for the actual transformation.

        See Also:
        transform_predictions: Main transformation method
        """
        return self.transform_predictions(y_pred, from_processing, to_processing)

    def transform_predictions(self,
                              y_pred: np.ndarray,
                              from_processing: str,
                              to_processing: str) -> np.ndarray:
        """
        Transform predictions from one processing state to another.

        Applies appropriate forward or inverse transformations based on
        the ancestry relationship between processings.

        Args:
            y_pred (np.ndarray): Prediction array to transform
            from_processing (str): Current processing state of predictions
            to_processing (str): Target processing state

        Returns:
            np.ndarray: Transformed predictions in target processing state

        Raises:
            ValueError: If either processing doesn't exist
            ValueError: If no transformation path exists
            ValueError: If transformation fails

        Examples:
        >>> # Model trained on scaled targets
        >>> predictions = model.predict(X_test)
        >>> # Transform back to numeric space
        >>> numeric_preds = targets.transform_predictions(
        ...     predictions, 'scaled', 'numeric'
        ... )

        Notes:
        - Empty predictions return empty array
        - Uses cached ancestry for efficiency
        - Handles both forward and inverse transformations

        See Also:
        TargetTransformer: Handles transformation logic
        """
        return self._transformer.transform(
            y_pred, from_processing, to_processing, self._data
        )
