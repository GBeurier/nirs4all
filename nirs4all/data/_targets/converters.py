"""Numeric conversion utilities for target data."""

from typing import Optional

import numpy as np
from sklearn.base import TransformerMixin
from sklearn.preprocessing import FunctionTransformer

from nirs4all.core.task_detection import detect_task_type
from nirs4all.core.task_type import TaskType

from .encoders import FlexibleLabelEncoder


def read_numbers(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Read the cells of a text or object array as numbers.

    Args:
        values: Target cells of any dtype.

    Returns:
        The numbers in double precision, NaN where a cell holds none, and the
        mask of the cells that hold something else than a number. Empty cells
        are missing values and are not in this mask.
    """
    numbers = np.full(values.shape, np.nan, dtype=np.float64)
    unread = np.zeros(values.shape, dtype=bool)
    for cell, value in np.ndenumerate(values):
        try:
            numbers[cell] = float(value)
        except (TypeError, ValueError):
            unread[cell] = isinstance(value, (str, bytes)) and bool(value.strip())
    return numbers, unread


class NumericConverter:
    """
    Converts raw target data to numeric representation.

    Handles multiple data types (numeric, string, object, mixed) and applies
    appropriate transformations column-wise. Supports both classification
    labels and regression targets.

    Methods:
        convert(data, existing_transformer): Convert data to numeric format with appropriate transformer

    Examples:
        >>> converter = NumericConverter()
        >>> data = np.array(['cat', 'dog', 'cat', 'bird'])
        >>> numeric, transformer = converter.convert(data)
        >>> numeric
        array([0., 1., 0., 2.])

    See Also:
        FlexibleLabelEncoder: Handles label encoding with unseen labels
    """

    @staticmethod
    def convert(data: np.ndarray,
                existing_transformer: TransformerMixin | None = None,
                *, task_type: TaskType | None = None,
                numeric_dtype: type[np.float32] | type[np.float64] = np.float32,
                ) -> tuple[np.ndarray, TransformerMixin]:
        """
        Convert raw target data to numeric format.

        Analyzes data type and applies appropriate transformation:
        - Already numeric: identity or label encoding for classification
        - String/object: label encoding
        - Mixed columns: column-wise transformation

        Args:
            data (np.ndarray): Raw target data of any dtype
            existing_transformer (TransformerMixin, optional): Reuse existing transformer if provided (for appending data)
            task_type: Explicit task override. Regression preserves numerical values,
                including integer-like measurements, instead of inferring class labels.
            numeric_dtype: Storage precision for explicit regression or reuse of a fitted converter.

        Returns:
            Tuple[np.ndarray, TransformerMixin]: Tuple of (numeric_data, transformer)

        Notes:
        - Preserves NaN values in numeric data
        - Detects classification labels (small set of integer-like values)
        - Creates column-wise transformers for mixed data types
        - Defaults to float32. Typed regression inputs can request float64.

        Examples:
        >>> # Numeric regression data
        >>> data = np.array([1.5, 2.3, 3.1])
        >>> numeric, trans = NumericConverter.convert(data)
        >>> numeric.dtype
        dtype('float32')

        >>> # Classification labels
        >>> data = np.array([1, 2, 1, 3])
        >>> numeric, trans = NumericConverter.convert(data)
        >>> numeric
        array([0., 1., 0., 2.])  # Re-encoded to 0-based
        """
        # Reuse existing transformer if provided
        if existing_transformer is not None and hasattr(existing_transformer, 'transform'):
            numeric = existing_transformer.transform(data)
            return numeric.astype(numeric_dtype), existing_transformer

        # Ensure 2D shape
        data = np.asarray(data)
        if data.ndim == 1:
            data = data.reshape(-1, 1)

        if task_type == TaskType.REGRESSION:
            try:
                numeric = data.astype(numeric_dtype)
            except (ValueError, TypeError) as exc:
                raise ValueError("Explicit regression targets must contain numeric values") from exc
            transformer = FunctionTransformer(validate=False)
            transformer.fit(numeric)
            return numeric, transformer

        # Check if already numeric
        if np.issubdtype(data.dtype, np.number):
            return NumericConverter._handle_numeric_data(data, task_type=task_type)

        # Handle non-numeric data column by column
        return NumericConverter._handle_mixed_data(data)

    @staticmethod
    def _handle_numeric_data(data: np.ndarray, *, task_type: TaskType | None = None) -> tuple[np.ndarray, TransformerMixin]:
        """
        Handle already numeric data.

        Args:
            data (np.ndarray): Numeric data array
            task_type: Explicit classification must encode the complete class axis.

        Returns:
            Tuple[np.ndarray, TransformerMixin]: Tuple of (numeric_data, transformer)
        """
        # Check if classification labels needing encoding
        data_flat = data.flatten()
        unique_vals = np.unique(data_flat[~np.isnan(data_flat)])

        # Detect classification: integer-like values, small set, not 0-based
        is_integer_like = np.allclose(unique_vals, np.round(unique_vals), atol=1e-10)
        expected_consecutive = np.arange(len(unique_vals))
        is_classification = (task_type is not None and task_type.is_classification) or (
            is_integer_like
            and unique_vals.size > 0
            and detect_task_type(data).is_classification
            and not np.array_equal(unique_vals, expected_consecutive)
        )

        if is_classification:
            # Re-encode to 0-based consecutive integers
            encoder = FlexibleLabelEncoder()
            encoded = encoder.fit_transform(data_flat)
            return encoded.reshape(data.shape).astype(np.float32), encoder
        else:
            # Identity transformation for regression or already 0-based
            transformer = FunctionTransformer(validate=False)
            transformer.fit(data)
            return data.astype(np.float32), transformer

    @staticmethod
    def _handle_mixed_data(data: np.ndarray) -> tuple[np.ndarray, TransformerMixin]:
        """
        Handle mixed or non-numeric data column by column.

        Args:
            data (np.ndarray): Mixed or non-numeric data array

        Returns:
            Tuple[np.ndarray, TransformerMixin]: Tuple of (numeric_data, transformer)
        """
        numeric = np.empty_like(data, dtype=np.float32)
        column_transformers: dict[int, TransformerMixin | None] = {}

        for col in range(data.shape[1]):
            col_data = data[:, col]

            if col_data.dtype.kind == "O" and all(isinstance(value, (int, float, np.number)) for value in col_data):
                numeric[:, col] = col_data.astype(np.float32)
                column_transformers[col] = None
            elif col_data.dtype.kind in {"U", "S", "O"}:  # String/object types
                encoder = FlexibleLabelEncoder()
                numeric[:, col] = encoder.fit_transform(col_data)
                column_transformers[col] = encoder
            else:
                # Try numeric conversion
                try:
                    numeric[:, col] = col_data.astype(np.float32)
                    column_transformers[col] = None
                except (ValueError, TypeError):
                    # Fallback to encoding
                    encoder = FlexibleLabelEncoder()
                    numeric[:, col] = encoder.fit_transform(col_data.astype(str))
                    column_transformers[col] = encoder

        # Wrap in a transformer that remembers column-wise logic
        transformer = ColumnWiseTransformer(column_transformers)
        return numeric, transformer

class ColumnWiseTransformer(TransformerMixin):
    """
    Applies different transformers to different columns.

    Args:
        column_transformers (dict): Maps column index to transformer (or None for identity)

    Attributes:
        column_transformers (dict): Stored column transformer mapping

    Examples:
    >>> transformers = {0: encoder1, 1: None, 2: encoder2}
    >>> transformer = ColumnWiseTransformer(transformers)
    >>> result = transformer.transform(data)
    """

    def __init__(self, column_transformers: dict[int, TransformerMixin | None]):
        """
        Initialize with column transformer mapping.

        Args:
            column_transformers (dict): Mapping from column index to transformer
        """
        self.column_transformers = column_transformers

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> 'ColumnWiseTransformer':
        """
        Fit transformer (no-op, already fitted).

        Args:
            X (np.ndarray): Input data (ignored)
            y (np.ndarray, optional): Target data (ignored)

        Returns:
            ColumnWiseTransformer: This instance
        """
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transform data using column-specific transformers.

        Args:
            X (np.ndarray): Data to transform

        Returns:
            np.ndarray: Transformed data as float32
        """
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        result = np.empty_like(X, dtype=np.float32)
        for col, transformer in self.column_transformers.items():
            if transformer is None:
                result[:, col] = X[:, col].astype(np.float32)
            else:
                # Reshape to 2D for sklearn compatibility
                col_data = X[:, col:col+1]
                transformed = transformer.transform(col_data)
                result[:, col] = transformed.flatten()
        return result

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Inverse transform data using column-specific transformers.

        Args:
            X (np.ndarray): Data to inverse transform

        Returns:
            np.ndarray: Original representation
        """
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        result = np.empty(X.shape, dtype=object)
        for col, transformer in self.column_transformers.items():
            if transformer is None:
                result[:, col] = X[:, col]
            elif hasattr(transformer, 'inverse_transform'):
                # Reshape to 2D for sklearn compatibility
                col_data = X[:, col:col+1].astype(int)
                inv_transformed = transformer.inverse_transform(col_data)
                result[:, col] = inv_transformed.flatten()
            else:
                result[:, col] = X[:, col]
        return result
