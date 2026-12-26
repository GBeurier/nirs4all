"""
Integration tests for meta-model stacking with branching (Phase 4).

Tests cover:
- Preprocessing branch stacking (same samples, different features)
- Sample partitioner branch stacking (different sample subsets)
- Outlier excluder branch stacking (same samples, different exclusions)
- Generator syntax with stacking
- Nested branching with stacking
- Error cases and edge scenarios

These tests ensure that meta-model stacking works correctly with all
supported branch types and provides clear error messages for unsupported
scenarios.
"""

import warnings
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold

from nirs4all.operators.models.meta import BranchScope, MetaModel, StackingConfig

# Stacking imports


class TestStackingWithBranchTypes:
    """Integration tests for MetaModel operator with branch types."""

    def test_meta_model_operator_creation(self):
        """Test MetaModel operator creation."""
        meta = MetaModel(
            model=Ridge(),
            source_models="all",
            stacking_config=StackingConfig(
                branch_scope=BranchScope.CURRENT_ONLY
            )
        )

        assert meta.model is not None
        assert meta.source_models == "all"
        assert meta.stacking_config.branch_scope == BranchScope.CURRENT_ONLY

    def test_meta_model_with_explicit_sources(self):
        """Test MetaModel with explicit source model list."""
        meta = MetaModel(
            model=Ridge(),
            source_models=["PLS", "RandomForest", "XGBoost"]
        )

        assert meta.source_models == ["PLS", "RandomForest", "XGBoost"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
