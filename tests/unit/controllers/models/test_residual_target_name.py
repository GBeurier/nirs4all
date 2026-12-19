"""Residual step routing and the historical oracle's deterministic target names."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.preprocessing import FunctionTransformer

from nirs4all.controllers.models.residual_model import ResidualModelController
from nirs4all.data.dataset import SpectroDataset
from nirs4all.operators.models.residual import ResidualModel
from nirs4all.pipeline.config.context import ExecutionContext, RuntimeContext
from nirs4all.pipeline.steps import ControllerRouter, StepParser
from tests._legacy_residual import ResidualModelController as LegacyResidualController


def _dataset() -> SpectroDataset:
    dataset = SpectroDataset("residual")
    dataset.add_samples(np.arange(24, dtype=float).reshape(8, 3), {"partition": "train"})
    dataset.add_targets(np.arange(8, dtype=float))
    return dataset


@pytest.mark.parametrize("keyword", ["model", "residual"])
def test_registered_residual_step_requires_dag_scheduling(keyword: str) -> None:
    step = {keyword: ResidualModel(base=Ridge(), learner=Ridge())}
    parsed = StepParser().parse(step)
    controller = ControllerRouter().route(parsed, step)
    assert type(controller) is ResidualModelController
    with pytest.raises(NotImplementedError, match=r"nirs4all\.run"):
        controller.execute(parsed, _dataset(), ExecutionContext(), RuntimeContext())


def test_repeated_executions_on_one_dataset_never_reuse_a_residual_target_name():
    dataset = _dataset()
    residual = np.zeros(8)
    names = []
    for _ in range(4):
        # Every execution resolves a new operator object; CPython may hand it a recycled address.
        name = LegacyResidualController._residual_target_name(dataset, "PLSRegression")
        dataset.add_processed_targets(name, residual, ancestor_processing="numeric", transformer=FunctionTransformer(validate=False))
        names.append(name)
    assert names == ["residual__PLSRegression", "residual__PLSRegression_2", "residual__PLSRegression_3", "residual__PLSRegression_4"]
    assert LegacyResidualController._residual_target_name(dataset, "Ridge") == "residual__Ridge"
    with pytest.raises(ValueError, match="already exists"):
        dataset.add_processed_targets(names[0], residual, ancestor_processing="numeric", transformer=FunctionTransformer(validate=False))


def test_residual_target_name_is_the_same_in_every_process():
    assert LegacyResidualController._residual_target_name(_dataset(), "PLSRegression") == "residual__PLSRegression"
