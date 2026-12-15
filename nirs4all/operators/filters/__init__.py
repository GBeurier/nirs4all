"""
Sample filtering operators for nirs4all.

This module provides operators for filtering (excluding) samples from training datasets.
Filters are non-destructive - they mark samples as excluded in the indexer rather than
removing data.

Classes:
    SampleFilter: Base class for all sample filtering operators
    CompositeFilter: Combine multiple filters with AND/OR logic
    n4m.roles.YOutlierFilter: Filter samples with outlier target values (IQR, zscore, percentile, MAD)
    n4m.roles.XOutlierFilter: Filter samples with outlier spectral features (Mahalanobis, PCA, LOF, etc.)
    n4m.roles.SpectralQualityFilter: Filter samples with poor spectral quality (NaN, zeros, variance)
    n4m.roles.HighLeverageFilter: Filter high-leverage samples that may unduly influence models
    MetadataFilter: Filter samples based on metadata column values
    FilteringReport: Comprehensive report of sample filtering operations
    FilteringReportGenerator: Generator for creating filtering reports

Example:
    >>> from n4m import roles
    >>> step = {"exclude": [
    ...     roles.YOutlierFilter(method="iqr", threshold=1.5),
    ...     roles.XOutlierFilter(method="mahalanobis", threshold=3.0),
    ... ]}
"""

from .base import CompositeFilter, SampleFilter
from .metadata import MetadataFilter
from .report import FilteringReport, FilteringReportGenerator, FilterResult

__all__ = [
    "SampleFilter",
    "CompositeFilter",
    "MetadataFilter",
    "FilteringReport",
    "FilteringReportGenerator",
    "FilterResult",
]
