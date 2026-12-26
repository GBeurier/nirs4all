"""The choices that a stack takes refuse what cannot choose."""

import pytest
from sklearn.base import clone
from sklearn.linear_model import Ridge

from nirs4all.operators.models import MetaModel
from nirs4all.operators.models.selection import DiversitySelector, ExplicitModelSelector, TopKByMetricSelector


@pytest.mark.parametrize(("make", "message"), [
    (lambda: ExplicitModelSelector([]), "cannot be empty"),
    (lambda: TopKByMetricSelector(k=0), "k must be at least 1"),
    (lambda: DiversitySelector(max_per_class=0), "max_per_class must be at least 1"),
    (lambda: MetaModel(Ridge(), source_models="PLS"), "a list of model names"),
    (lambda: MetaModel("ridge"), "`fit` and `predict`"),
])
def test_a_choice_that_chooses_nothing_is_refused(make, message):
    with pytest.raises(ValueError, match=message):
        make()


def test_a_stack_is_an_estimator_with_parameters():
    model = MetaModel(Ridge(), name="old").set_params(name="new")
    assert clone(model).name == "new"
    with pytest.raises(ValueError, match="Invalid parameter"):
        model.set_params(level=4)
