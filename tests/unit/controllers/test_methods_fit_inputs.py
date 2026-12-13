"""Fit inputs follow the Methods manifest and the SDK's stored row identities."""

from types import SimpleNamespace

import numpy as np
import pytest

from nirs4all.controllers.models.base_model import n4m_fit_inputs
from nirs4all.controllers.models.sklearn_model import SklearnModelController
from nirs4all.controllers.transforms.transformer import TransformerMixinController
from nirs4all.data.dataset import SpectroDataset
from nirs4all.pipeline.config.context import DataSelector, ExecutionContext, RuntimeContext
from nirs4all.pipeline.steps.parser import StepParser

roles = pytest.importorskip("n4m.roles")
pytestmark = pytest.mark.methods


@pytest.fixture
def dataset() -> SpectroDataset:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(8, 3))
    other = X @ np.array([[1.1, 0.1, 0], [0, 0.9, 0.1], [0, 0.1, 1.0]])
    dataset = SpectroDataset("methods inputs")
    dataset.add_samples(
        [X, other], {"partition": ["train"] * 6 + ["reference", "test"], "group": [0, 0, 1, 1, 2, 2, 3, 4]},
        headers=[["900", "1000", "1100"], ["910", "1010", "1110"]], header_unit=["nm", "nm"],
    )
    dataset.add_targets(X[:, 0] + X[:, 1])
    dataset.add_metadata(np.array([[20.0], [34.0], [25.0], [28.0], [29.0], [32.0], [33.0], [99.0]]), ["temperature"])
    dataset.set_folds([([2, 3, 4, 5], [0, 1]), ([0, 1, 4, 5], [2, 3]), ([0, 1, 2, 3], [4, 5])])
    return dataset


def test_axis_reaches_transformer_fit(dataset: SpectroDataset) -> None:
    step = StepParser().parse({"class": "n4m.AxisUnitConversion", "params": {"spectral_density": True}})
    raw = dataset.x({}, concat_source=False)
    assert isinstance(raw, list)
    expected = roles.AxisUnitConversion(spectral_density=True).fit(raw[0][:6], axis=[900, 1000, 1100]).transform(raw[0])
    context = ExecutionContext(selector=DataSelector(partition=None, processing=[["raw"], ["raw"]]))
    TransformerMixinController().execute(step, dataset, context, RuntimeContext(), mode="train")
    transformed = dataset.x({}, concat_source=False)
    assert isinstance(transformed, list)
    np.testing.assert_array_equal(transformed[0], expected.astype(np.float32))


def test_model_uses_source_widths(dataset: SpectroDataset) -> None:
    X = dataset.x({"partition": "train"})
    y = dataset.y({"partition": "train"})
    method = roles.method_class("models.multiblock.mb_pls")
    expected = method(n_components=1).fit(X, y.ravel(), blocks=[3, 3]).predict(X)
    controller = SklearnModelController()
    controller.verbose = 0
    model = controller._build_and_train_model(
        dataset, {"model_instance": method(n_components=1)}, ExecutionContext(), RuntimeContext(),
        SimpleNamespace(name="MBPLS"), X, y, None, None, X, None, None, train_sample_ids=list(range(6)),
    )
    np.testing.assert_array_equal(model.predict(X), expected)


def test_groups_follow_fit_order(dataset: SpectroDataset) -> None:
    inputs = n4m_fit_inputs(roles.EPO(), dataset, [4, 0, 5], ExecutionContext())
    np.testing.assert_array_equal(inputs["groups"], [0, 1, 0])
    assert "external_parameter" not in inputs


def test_fold_ids_keep_pipeline_numbers(dataset: SpectroDataset) -> None:
    inputs = n4m_fit_inputs(roles.SPA(validation_fold=2), dataset, [4, 2, 5, 3], ExecutionContext())
    np.testing.assert_array_equal(inputs["fold_ids"], [2, 1, 2, 1])
    assert n4m_fit_inputs(roles.SPA(), dataset, [4, 2, 5, 3], ExecutionContext()) == {}


def test_fit_influence_weights(dataset: SpectroDataset) -> None:
    weights = np.array([0.25, 0.75])
    context = ExecutionContext(custom={"_methods_sample_weight": weights})
    weighted = roles.method_class("models.regularized.weighted_pls")
    np.testing.assert_array_equal(n4m_fit_inputs(weighted(), dataset, [1, 4], context)["sample_weight"], weights)


def test_aligned_target_source(dataset: SpectroDataset) -> None:
    transfer = roles.method_class("models.transfer.ds")
    inputs = n4m_fit_inputs(transfer(), dataset, [4, 1], ExecutionContext())
    np.testing.assert_array_equal(inputs["X_target"], dataset.x_rows([4, 1], concat_source=False)[1])


def test_declared_target_partition(dataset: SpectroDataset) -> None:
    transfer = roles.method_class("models.transfer.ds")
    context = ExecutionContext(custom={"fit_inputs": {"target_partition": "reference"}, "_current_source_idx": 0})
    inputs = n4m_fit_inputs(transfer(), dataset, [4, 1], context)
    np.testing.assert_array_equal(inputs["X_target"], dataset.x_rows([6], concat_source=False)[0])


def test_external_parameter_from_metadata(dataset: SpectroDataset) -> None:
    context = ExecutionContext(custom={"fit_inputs": {"external_parameter": "temperature"}})
    inputs = n4m_fit_inputs(roles.EPO(), dataset, [4, 1], context)
    np.testing.assert_array_equal(inputs["external_parameter"], [29, 34])


def test_static_feature_groups(dataset: SpectroDataset) -> None:
    context = ExecutionContext(custom={"fit_inputs": {"feature_groups": [0, 0, 1, 1, 2, 2]}})
    inputs = n4m_fit_inputs(roles.GroupSparsePLS(), dataset, [4, 1], context)
    assert inputs["feature_groups"] == [0, 0, 1, 1, 2, 2]


def test_required_fit_input_is_refused(dataset: SpectroDataset) -> None:
    with pytest.raises(ValueError, match="requires Methods fit input 'feature_groups'"):
        n4m_fit_inputs(roles.GroupSparsePLS(), dataset, [4, 1], ExecutionContext())
