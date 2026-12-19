"""Refit infrastructure for pipeline execution.

This package provides utilities for the refit phase (Phase 2+), where
the winning pipeline configuration from cross-validation is retrained
on the full training set.
"""

from .config_extractor import RefitConfig, RefitSlotPlan, extract_per_model_configs, extract_winning_config
from .executor import RefitResult, execute_simple_refit
from .model_selector import PerModelSelection, select_best_per_model

__all__ = [
    "PerModelSelection",
    "RefitConfig",
    "RefitResult",
    "RefitSlotPlan",
    "execute_simple_refit",
    "extract_per_model_configs",
    "extract_winning_config",
    "select_best_per_model",
]
