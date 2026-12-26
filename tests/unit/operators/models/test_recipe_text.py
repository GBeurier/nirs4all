"""``MetaModel`` and ``ResidualModel`` as steps of the recipe language."""

import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Lasso, Ridge
from sklearn.preprocessing import StandardScaler

from nirs4all.operators.models import BranchScope, CoverageStrategy, MetaModel, StackingConfig, TestAggregation
from nirs4all.operators.models.residual import ResidualModel
from nirs4all.operators.models.selection import DiversitySelector, ExplicitModelSelector, TopKByMetricSelector

BASES = [StandardScaler(), PLSRegression(3), {"model": Ridge(), "name": "R"}]
LAST = Lasso()
BRANCH = {"branch": [[PLSRegression(3)], [Ridge()]]}


def merge_of(model, before=BASES, step=None):
    """The merge of the text, and the steps around it."""
    *steps, merge, last = model.recipe_steps(before, step or {"model": model})
    assert last["model"] is LAST
    return steps, merge["merge"], last


def test_a_stack_reads_every_earlier_model():
    steps, merge, last = merge_of(MetaModel(LAST))
    assert (steps, merge, last) == (BASES, "predictions", {"name": "MetaModel_Lasso", "model": LAST})
    assert merge_of(MetaModel(LAST), step={"model": None, "name": "top"})[2]["name"] == "top"
    assert merge_of(MetaModel(LAST), BASES[:2])[:2] == (BASES[:2], "predictions")


@pytest.mark.parametrize("model, entry", [
    (MetaModel(LAST, source_models=["R", "PLSRegression"]), {"select": ["R", "PLSRegression"]}),
    (MetaModel(LAST, use_proba=True), {"select": "all", "proba": True}),
    (MetaModel(LAST, selector=TopKByMetricSelector(2, metric="r2")), {"select": {"fold_candidates_top_k": 2}, "metric": "r2"}),
    (MetaModel(LAST, selector=DiversitySelector(1, ["Ridge"])), {"select": {"diverse_fold_candidates": {"max_per_class": 1, "preferred_classes": ["Ridge"]}}}),
    (MetaModel(LAST, selector=ExplicitModelSelector(["R", "X"], strict=False)), {"select": ["R"]}),
])
def test_the_choice_of_the_models_is_one_entry_of_the_merge(model, entry):
    assert merge_of(model)[1] == {"predictions": [entry]}


def test_a_second_level_names_the_models_of_the_first():
    first = MetaModel(LAST, source_models=["R"], name="first").recipe_steps(BASES, {})
    assert merge_of(MetaModel(LAST), first)[1] == {"predictions": [{"select": ["PLSRegression", "R", "first"]}]}
    config = StackingConfig(allow_meta_sources=False)
    assert merge_of(MetaModel(LAST, stacking_config=config), first)[1] == {"predictions": [{"select": ["PLSRegression", "R"]}]}


def test_a_stack_after_a_branch_keeps_the_merge_of_the_recipe():
    everything = StackingConfig(branch_scope=BranchScope.ALL_BRANCHES)
    merged = [BRANCH, {"merge": "predictions"}]
    for before in ([BRANCH], merged):
        assert merge_of(MetaModel(LAST, stacking_config=everything), before)[:2] == ([BRANCH], "predictions")
    assert merge_of(MetaModel(LAST, source_models=["Ridge"]), merged)[:2] == ([BRANCH], {"predictions": [{"select": ["Ridge"]}]})
    with pytest.raises(ValueError, match="reads only its own branch"):
        MetaModel(LAST).recipe_steps([BRANCH], {})
    chosen = [BRANCH, {"merge": {"predictions": [{"branch": 0}]}}]
    with pytest.raises(ValueError, match="already chooses the models"):
        MetaModel(LAST, source_models=["Ridge"]).recipe_steps(chosen, {})


def test_the_options_that_change_the_model_of_new_samples_are_refused():
    with pytest.raises(ValueError, match="leave test_aggregation out"):
        MetaModel(LAST, stacking_config=StackingConfig(test_aggregation=TestAggregation.BEST_FOLD)).recipe_steps(BASES, {})
    with pytest.warns(UserWarning, match="coverage_strategy=DROP_INCOMPLETE changes nothing"):
        MetaModel(LAST, stacking_config=StackingConfig(coverage_strategy=CoverageStrategy.DROP_INCOMPLETE)).recipe_steps(BASES, {})


def test_a_search_goes_to_the_learner():
    last = merge_of(MetaModel(LAST, finetune_space={"model__alpha": [0.1, 1.0], "n_trials": 4}))[2]
    assert last["finetune_params"]["model_params"] == {"alpha": [0.1, 1.0]}
    assert last["finetune_params"]["n_trials"] == 4


def test_a_residual_model_is_a_residual_step():
    base, learner = PLSRegression(1), Ridge()
    *before, step = ResidualModel(base, learner, lam=0.5, gate=False).recipe_steps(BASES, {"model": None})
    assert before == BASES
    assert step["residual"] == {"base": base, "learner": learner, "lam": 0.5, "gate": False, "rli_threshold": 0.0, "train_params": None, "name": "Residual_PLSRegression+Ridge"}
    with pytest.raises(ValueError, match="_or_"):
        ResidualModel(base, learner, finetune_space={"alpha": [1, 2]}).recipe_steps([], {})
