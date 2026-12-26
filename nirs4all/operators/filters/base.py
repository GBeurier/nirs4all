"""The base class of a filter that a user writes, and the filter made of several filters."""

import inspect
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator


class SampleFilter(BaseEstimator, ABC):
    """A filter of the user, for the steps ``exclude`` and ``tag`` and the branches ``by_filter`` and ``by_tag``.

    A filter learns from the training rows in ``fit``, and ``get_mask`` says which rows it keeps. A ``get_mask`` with a
    parameter ``metadata`` receives the metadata columns of the rows, by name.

    Args:
        tag_name: The name of the flag in a ``tag`` step. Without it, the flag has the name of the class.

    Example:
        >>> class HighValue(SampleFilter):
        ...     def fit(self, X, y=None):
        ...         self.limit_ = X.max(axis=1).mean() * 2
        ...         return self
        ...
        ...     def get_mask(self, X, y=None):
        ...         return X.max(axis=1) < self.limit_
    """

    # A filter that reads neither X nor y but the metadata alone is a rule of the user on the rows
    # of the run: an `exclude` step removes its rows before the folds.
    reads_metadata_only = False

    def __init__(self, tag_name: str | None = None):
        self.tag_name = tag_name

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "SampleFilter":
        """Learn from the training rows. A filter with fixed limits learns nothing."""
        return self

    @abstractmethod
    def get_mask(self, X: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        """One boolean for each row: True keeps the row, and False excludes or flags it."""


class CompositeFilter(SampleFilter):
    """Several filters as one, for example in a ``tag`` step.

    In an ``exclude`` step, the list of the filters with ``mode`` beside it gives the same run.

    Args:
        filters: The filters: those of ``n4m.roles`` and instances of :class:`SampleFilter`.
        mode: ``"any"`` excludes a row that one filter excludes, and ``"all"`` a row that every filter excludes.
        tag_name: The name of the flag in a ``tag`` step.
    """

    def __init__(self, filters: list[Any] | None = None, mode: str = "any", tag_name: str | None = None):
        super().__init__(tag_name=tag_name)
        self.filters = filters if filters is not None else []
        self.mode = mode
        if mode not in ("any", "all"):
            raise ValueError(f"mode must be 'any' or 'all', got '{mode}'")

    @property
    def reads_metadata_only(self) -> bool:  # type: ignore[override]
        """Whether every filter reads the metadata alone."""
        return bool(self.filters) and all(getattr(member, "reads_metadata_only", False) is True for member in self.filters)

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "CompositeFilter":
        """Fit each filter on the training rows."""
        for member in self.filters:
            if isinstance(member, type):
                raise TypeError(f"CompositeFilter combines filters, and `{member.__name__}` is a class. Write an instance: `{member.__name__}()`.")
            if isinstance(member, dict):
                raise TypeError(f"CompositeFilter combines filters, and {member} is a dictionary. Write an instance, or the list of the filters in `exclude`, which reads dictionaries.")
            member.fit(X, y)
        return self

    def get_mask(self, X: np.ndarray, y: np.ndarray | None = None, metadata: Any = None) -> np.ndarray:
        """The rows that the filters keep together. Without a filter, every row."""
        if not self.filters:
            return np.ones(len(X), dtype=bool)
        masks = [
            member.get_mask(X, y, **({"metadata": metadata} if "metadata" in inspect.signature(member.get_mask).parameters else {}))
            for member in self.filters
        ]
        return np.asarray(np.all(masks, axis=0) if self.mode == "any" else np.any(masks, axis=0))
