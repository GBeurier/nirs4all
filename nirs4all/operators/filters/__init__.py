"""
Sample filtering operators for nirs4all.

This module provides operators for filtering (excluding) samples from training datasets.
Filters are non-destructive - they mark samples as excluded in the indexer rather than
removing data.

Classes:
    SampleFilter: Base class for all sample filtering operators
    CompositeFilter: Combine multiple filters with AND/OR logic
    YOutlierFilter: Filter samples with outlier target values (IQR, zscore, percentile, MAD)
    n4m.roles.XOutlierFilter: Filter samples with outlier spectral features (Mahalanobis, PCA, LOF, etc.)
    SpectralQualityFilter: Filter samples with poor spectral quality (NaN, zeros, variance)
    n4m.roles.HighLeverageFilter: Filter high-leverage samples that may unduly influence models
    MetadataFilter: Filter samples based on metadata column values
    FilteringReport: Comprehensive report of sample filtering operations
    FilteringReportGenerator: Generator for creating filtering reports

Example:
    >>> from n4m import roles
    >>> from nirs4all.operators.filters import YOutlierFilter
    >>>
    >>> # In a pipeline
    >>> pipeline = [
    ...     {
    ...         "sample_filter": {
    ...             "filters": [
    ...                 YOutlierFilter(method="iqr", threshold=1.5),
    ...                 roles.XOutlierFilter(method="mahalanobis", threshold=3.0),
    ...             ],
    ...             "report": True,
    ...         }
    ...     },
    ...     "snv",
    ...     "model:PLSRegression",
    ... ]
"""

from .base import CompositeFilter, SampleFilter
from .metadata import MetadataFilter
from .report import FilteringReport, FilteringReportGenerator, FilterResult
from .spectral_quality import SpectralQualityFilter
from .y_outlier import YOutlierFilter

__all__ = [
    "SampleFilter",
    "CompositeFilter",
    "YOutlierFilter",
    "SpectralQualityFilter",
    "MetadataFilter",
    "FilteringReport",
    "FilteringReportGenerator",
    "FilterResult",
]
