"""Scikit-learn model operators.

This module provides wrappers and utilities for using scikit-learn models
as operators in nirs4all pipelines.
"""

from .tabpfn_nirs import TabPFNNIRSRegressor

__all__ = [
    # TabPFN NIRS-tuned regressor (fixed AGG preprocessing, no HPO)
    "TabPFNNIRSRegressor",
]
