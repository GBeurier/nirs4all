"""A stack refuses what is no model and no list of models."""

import pytest
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor

from nirs4all.operators.models import MetaModel
from nirs4all.operators.models.selection import AllPreviousModelsSelector, DiversitySelector, ExplicitModelSelector, TopKByMetricSelector


@pytest.mark.parametrize(("make", "message"), [
    (lambda: MetaModel(Ridge(), source_models="PLS"), "a list of model names"),
    (lambda: MetaModel("ridge"), "`fit` and `predict`"),
    (lambda: ExplicitModelSelector([]), "one model or more"),
    (lambda: TopKByMetricSelector(k=0), "at least 1"),
    (lambda: DiversitySelector(max_per_class=0), "at least 1"),
])
def test_a_stack_refuses_another_form(make, message):
    with pytest.raises(ValueError, match=message):
        make()


def test_a_stack_is_an_estimator_with_parameters():
    model = MetaModel(Ridge(), name="old").set_params(name="new")
    assert clone(model).name == "new"
    with pytest.raises(ValueError, match="Invalid parameter"):
        model.set_params(level=4)


def test_the_parameters_of_the_learner_are_those_of_the_stack():
    model = MetaModel(Ridge(alpha=1.0))
    assert model.get_params(deep=True)["model__alpha"] == 1.0
    copy = clone(model.set_params(model__alpha=7.0))
    assert copy.get_params()["model__alpha"] == copy.model.alpha == 7.0


def test_a_stack_leaves_a_class_of_models_out():
    before = [{"name": "z", "model": Ridge()}, {"name": "tree", "model": DecisionTreeRegressor()}, {"name": "a", "model": Ridge(2.0)}]
    stack = MetaModel(Ridge(), selector=AllPreviousModelsSelector(exclude_classnames=["DecisionTreeRegressor"]))
    *_, merge, _ = stack.recipe_steps(before, {})
    assert merge == {"merge": {"predictions": [{"select": ["z", "a"]}]}}
