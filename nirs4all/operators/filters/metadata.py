"""The filter on the values of one metadata column."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from .base import SampleFilter


class MetadataFilter(SampleFilter):
    """Keep or exclude rows by the values of one metadata column.

    In an ``exclude`` step, its training rows leave the run before the folds. Write exactly one of ``condition``,
    ``values_to_exclude`` and ``values_to_keep``.

    Args:
        column: The metadata column.
        condition: A function of one value, which returns True to keep the row. A value on which it fails is excluded.
        values_to_exclude: The values to exclude.
        values_to_keep: The only values to keep.
        exclude_missing: Exclude the rows without a value in this column.
        tag_name: The name of the flag in a ``tag`` step.

    Example:
        >>> MetadataFilter("quality", values_to_exclude=["bad", "corrupted"])
        >>> MetadataFilter("temperature", condition=lambda value: 20 <= value <= 30)
    """

    reads_metadata_only = True

    def __init__(
        self,
        column: str,
        condition: Callable[[Any], bool] | None = None,
        values_to_exclude: list[Any] | None = None,
        values_to_keep: list[Any] | None = None,
        exclude_missing: bool = True,
        tag_name: str | None = None,
    ):
        super().__init__(tag_name=tag_name)
        self.column = column
        self.condition = condition
        self.values_to_exclude = values_to_exclude
        self.values_to_keep = values_to_keep
        self.exclude_missing = exclude_missing
        if not column:
            raise ValueError("column must be provided")
        given = sum(rule is not None for rule in (condition, values_to_exclude, values_to_keep))
        if given != 1:
            wrong = "Only one" if given else "One"
            raise ValueError(f"{wrong} of 'condition', 'values_to_exclude', or 'values_to_keep' {'can be set' if given else 'must be provided'}")

    def _meets_condition(self, value: Any) -> bool:
        assert self.condition is not None
        try:
            return bool(self.condition(value))
        except Exception:  # The function of the user does not read this value, for example a missing one.
            return False

    def get_mask(self, X: np.ndarray, y: np.ndarray | None = None, metadata: Any = None) -> np.ndarray:
        """The rows to keep. ``metadata`` is a table or a dictionary with the column."""
        if metadata is None:
            raise ValueError(f"MetadataFilter requires metadata containing column '{self.column}'. Pass metadata to get_mask().")
        if self.column not in metadata:
            raise KeyError(f"Column '{self.column}' not found in metadata. Available: {list(metadata)}")
        cells = np.asarray(metadata[self.column])
        if len(cells) != len(X):
            raise ValueError(f"The metadata column '{self.column}' has {len(cells)} values for {len(X)} rows")
        if self.condition is not None:
            keep = np.array([self._meets_condition(cell) for cell in cells], dtype=bool)
        elif self.values_to_exclude is not None:
            keep = ~np.isin(cells, self.values_to_exclude)
        else:
            keep = np.isin(cells, self.values_to_keep or [])
        return keep & ~pd.isna(cells) if self.exclude_missing else keep
