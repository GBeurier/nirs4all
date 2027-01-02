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


import pytest
from sklearn.linear_model import Ridge

from nirs4all.operators.models.meta import BranchScope, MetaModel, StackingConfig
from tests._core_reads import lines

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


def test_a_choice_between_a_stack_and_the_mean_of_a_shared_branch():
    import numpy as np

    import nirs4all

    x = np.random.default_rng(0).normal(size=(30, 4))
    data = (x, x[:, 0] + .1 * x[:, 1] ** 2)
    branch = {"branch": [[{"model": Ridge(.1)}], [{"model": Ridge(20)}]]}
    stack = MetaModel(Ridge(.4), name="stack", stacking_config=StackingConfig(branch_scope=BranchScope.ALL_BRANCHES))
    ends = [stack, {"merge": "mean"}]

    def best(*steps):
        return nirs4all.run([{"split": "kfold", "n_splits": 3}, branch, *steps], data, verbose=0, save_artifacts=False)

    alone = {end: best(step).best.score() for end, step in zip(("stack", "mean"), ends, strict=True)}
    both = best({"_or_": ends})
    assert both.best.score() == min(alone.values())
    assert {row["score"] for row in lines(both, fold="folds", partition="cv")} >= set(alone.values())
