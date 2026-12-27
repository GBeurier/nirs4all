"""``MetaModel`` and ``ResidualModel`` as steps of the recipe language."""

import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Lasso, Ridge
from sklearn.preprocessing import StandardScaler

from nirs4all.operators.models import BranchScope, MetaModel, StackingConfig
from nirs4all.operators.models.residual import ResidualModel
from nirs4all.operators.models.selection import AllPreviousModelsSelector, DiversitySelector, ExplicitModelSelector, TopKByMetricSelector

BASES = [StandardScaler(), PLSRegression(3), {"model": Ridge(), "name": "R"}]
LAST = Lasso()
EVERY = {"predictions": [{"select": {"previous": {}}}]}
BRANCH = {"branch": [[PLSRegression(3)], [Ridge()]]}


def merge_of(model, before=BASES, step=None):
    """The merge of the text, and the steps around it."""
    *steps, merge, last = model.recipe_steps(before, step or {"model": model})
    assert last["model"] is LAST
    return steps, merge["merge"], last


def test_a_stack_reads_every_earlier_model():
    steps, merge, last = merge_of(MetaModel(LAST))
    assert (steps, merge, last) == (BASES, EVERY, {"name": "MetaModel_Lasso", "model": LAST})
    assert merge_of(MetaModel(LAST), step={"model": None, "name": "top"})[2]["name"] == "top"
    assert merge_of(MetaModel(LAST), BASES[:2])[:2] == (BASES[:2], EVERY)


@pytest.mark.parametrize("model, entry", [
    (MetaModel(LAST, source_models=["R", "PLSRegression"]), {"select": ["R", "PLSRegression"]}),
    (MetaModel(LAST, use_proba=True), {"select": {"previous": {}}, "proba": True}),
    (MetaModel(LAST, selector=TopKByMetricSelector(2, metric="r2")), {"select": {"top_k": 2}, "metric": "r2"}),
    (MetaModel(LAST, selector=DiversitySelector(1)), {"select": {"per_class": {"top_k": 1}}}),
    (MetaModel(LAST, selector=ExplicitModelSelector(["R", "X"], strict=False)), {"select": {"names": ["R", "X"], "strict": False}}),
    (MetaModel(LAST, selector=ExplicitModelSelector(["R", "X"])), {"select": ["R", "X"]}),
    (MetaModel(LAST, selector=AllPreviousModelsSelector(["Ridge", "PLSRegression"])), {"select": {"previous": {"exclude_classes": ["PLSRegression", "Ridge"]}}}),
    (MetaModel(LAST, stacking_config=StackingConfig(allow_meta_sources=False)), {"select": {"previous": {"stacks": False}}}),
])
def test_the_choice_of_the_models_is_one_entry_of_the_merge(model, entry):
    assert merge_of(model)[1] == {"predictions": [entry]}


def test_a_stack_after_a_branch_keeps_the_merge_of_the_recipe():
    everything = StackingConfig(branch_scope=BranchScope.ALL_BRANCHES)
    merged = [BRANCH, {"merge": "predictions"}]
    for before in ([BRANCH], merged):
        assert merge_of(MetaModel(LAST, stacking_config=everything), before)[:2] == ([BRANCH], EVERY)
    assert merge_of(MetaModel(LAST, source_models=["Ridge"]), merged)[:2] == ([BRANCH], {"predictions": [{"select": ["Ridge"]}]})
    with pytest.raises(ValueError, match="reads only its own branch"):
        MetaModel(LAST).recipe_steps([BRANCH], {})
    chosen = [BRANCH, {"merge": {"predictions": [{"branch": 0}]}}]
    with pytest.raises(ValueError, match="already chooses the models"):
        MetaModel(LAST, source_models=["Ridge"]).recipe_steps(chosen, {})


def test_the_models_of_the_folds_are_a_choice_of_the_merge():
    config = StackingConfig(branch_scope="all_branches", test_aggregation="best_fold")
    rule = {"test_aggregation": "best_fold"}
    assert merge_of(MetaModel(LAST, stacking_config=config))[1] == {**EVERY, **rule}
    assert merge_of(MetaModel(LAST, source_models=["R"], stacking_config=config))[1] == {"predictions": [{"select": ["R"]}], **rule}
    chosen = [BRANCH, {"merge": {"predictions": [{"branch": 0}]}}]
    assert merge_of(MetaModel(LAST, stacking_config=config), chosen)[1] == {"predictions": [{"branch": 0}], **rule}
    with pytest.raises(ValueError, match="median"):
        StackingConfig(test_aggregation="median")


def test_a_residual_model_is_a_residual_step():
    base, learner = PLSRegression(1), Ridge()
    *before, step = ResidualModel(base, learner, lam=0.5, gate=False).recipe_steps(BASES, {"model": None})
    assert before == BASES
    assert step["residual"] == {"base": base, "learner": learner, "lam": 0.5, "gate": False, "rli_threshold": 0.0, "train_params": None}
