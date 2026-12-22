"""Fit inputs follow the Methods manifest and the SDK's stored row identities."""

from types import SimpleNamespace

import numpy as np
import pytest

from nirs4all.controllers.models.base_model import n4m_fit_inputs
from nirs4all.controllers.models.sklearn_model import SklearnModelController
from nirs4all.controllers.transforms.transformer import TransformerMixinController
from nirs4all.data.dataset import SpectroDataset
from nirs4all.optimization.optuna import OptunaManager
from nirs4all.pipeline.config.context import DataSelector, ExecutionContext, RuntimeContext
from nirs4all.pipeline.steps.parser import StepParser
from tests import _legacy_oracle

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
    context = ExecutionContext(custom={"fit_inputs": {"fold_ids": "pipeline"}})
    inputs = n4m_fit_inputs(roles.SPA(validation_fold=2), dataset, [4, 2, 5, 3], context)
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


def _paired_dataset(delta=0.0):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(24, 3))
    target = X + rng.normal(size=X.shape) * 0.1
    target[:8] += delta
    data = SpectroDataset("paired")
    data.add_samples([X, target], {"partition": "train"})
    data.add_targets(X[:, 0] + X[:, 1])
    data.set_folds([([i for i in range(24) if i // 8 != k], list(range(k * 8, k * 8 + 8))) for k in range(3)])
    return data


def test_ds_training_is_independent_of_validation_reference() -> None:
    from tests._legacy_preprocessing import observe_feature_step

    def transformed(delta):
        data = _paired_dataset(delta)
        context = ExecutionContext().with_partition(None).with_processing([["raw"], ["raw"]])
        step = {"preprocessing": roles.DS(), "fit_inputs": {"target_source": 1}}
        observe_feature_step(step, data, context, RuntimeContext())
        train = data.folds[0][0]
        plan = context.custom["cv_preprocessing"]
        return plan.prepare_fold(data, context, train).transform(plan.raw_features(train))

    np.testing.assert_array_equal(transformed(0), transformed(10))


@pytest.mark.parametrize("partition", ["val", "validation", "train", "test", "all"])
def test_dipls_refuses_evaluation_reference(partition) -> None:
    data = SpectroDataset("reference")
    data.add_samples(np.ones((9, 3)), {"partition": ["train"] * 6 + [partition] * 3})
    context = ExecutionContext(custom={"fit_inputs": {"target_partition": partition}})
    with pytest.raises(ValueError, match="separate target reference partition"):
        n4m_fit_inputs(roles.DIPLS(), data, [0, 1, 2], context)


def test_ds_cannot_skip_its_only_source() -> None:
    data = SpectroDataset("single")
    data.add_samples(np.ones((6, 3)), {"partition": "train"})
    step = StepParser().parse({"preprocessing": roles.DS(), "fit_inputs": {"target_source": 0}})
    with pytest.raises(ValueError, match="different source for paired X_target"):
        TransformerMixinController().execute(step, data, ExecutionContext().with_partition(None).with_processing([["raw"]]), RuntimeContext(), mode="train")


def test_dipls_fold_replay_keeps_primary_source() -> None:
    from sklearn.feature_selection import SelectKBest, f_regression

    from tests._legacy_preprocessing import FoldPreprocessing

    data = _paired_dataset()
    context = ExecutionContext(custom={"_current_source_idx": 0}).with_processing([["raw"], ["raw"]])
    plan = FoldPreprocessing.capture(data, context)
    plan.replay.steps = [(1, SelectKBest(f_regression, k=3))]
    train = data.folds[0][0]
    replay = plan.prepare_fold(data, context, train)
    X = replay.transform(plan.raw_features(train))
    target = n4m_fit_inputs(roles.DIPLS(), data, train, context)
    roles.DIPLS().fit(X, data.y({})[train].ravel(), **target)
    assert X.shape == target["X_target"].shape == (16, 3)
    primary = data.x_rows(train, concat_source=False)[0]
    np.testing.assert_array_equal(replay.transform(primary), X)


def test_axis_density_round_trip() -> None:
    data = SpectroDataset("axis")
    data.add_samples(np.array([[1., 2., 3.]]), {"partition": "train"}, headers=["900", "1000", "1100"], header_unit="nm")
    context = ExecutionContext().with_partition(None).with_processing([["raw"]])
    for src, dst in [("nm", "cm-1"), ("cm-1", "nm")]:
        op = roles.AxisUnitConversion(source_unit=src, target_unit=dst, spectral_density=True)
        reference = op.fit(data.x({}), axis=data.float_headers(0)).fit_result_
        context, _ = TransformerMixinController().execute(StepParser().parse(op), data, context, RuntimeContext(), mode="train")
        assert data.header_unit(0) == dst
        np.testing.assert_array_equal(data.float_headers(0), reference["axis"].ravel())
    np.testing.assert_allclose(data.x({}), [[1, 2, 3]], rtol=1e-6)


def _fold_data():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(24, 16))
    data = SpectroDataset("folds")
    data.add_samples(X, {"partition": "train", "group": np.repeat(np.arange(12), 2).tolist()})
    data.add_targets(X[:, 0] + X[:, 1])
    data.set_folds(_paired_dataset().folds)
    return data


@pytest.mark.parametrize("role", [roles.AOMPLS, roles.AOMSweep, roles.AOMRidgePLSSuperblock])
def test_aom_outer_folds(role) -> None:
    data = _fold_data()
    for train, _ in data.folds:
        assert "fold_ids" not in n4m_fit_inputs(role(), data, train, ExecutionContext())
        inputs = n4m_fit_inputs(role(), data, train, ExecutionContext(custom={"use_pipeline_folds_for_aom": "auto"}))
        role().fit(data.x_rows(train), data.y({})[train].ravel(), **inputs)
        np.testing.assert_array_equal(inputs["fold_ids"], np.repeat([0, 1], 8))


@pytest.mark.parametrize("policy", [False, "required"])
def test_aom_fold_policy(policy, monkeypatch) -> None:
    data = _fold_data()
    if policy == "required":
        data.set_folds([])
    seen = []
    fit = roles.AOMPLS.fit

    def capture(self, *args, **kwargs):
        seen.append(kwargs)
        return fit(self, *args, **kwargs)

    monkeypatch.setattr(roles.AOMPLS, "fit", capture)
    config = {"model_instance": roles.AOMPLS(), "train_params": {"use_pipeline_folds_for_aom": policy}}

    def train():
        controller = SklearnModelController()
        controller.verbose = 0
        controller._build_and_train_model(
            data, config, ExecutionContext(), RuntimeContext(), SimpleNamespace(name="AOMPLS"),
            data.x({}), data.y({}), None, None, data.x({}), None, None, pipeline_folds=data.folds, train_sample_ids=list(range(24)),
        )

    if policy == "required":
        with pytest.raises(ValueError, match="fold_ids|folds are required"):
            train()
    else:
        train()
        assert len(seen) == 1 and "fold_ids" not in seen[0]


def test_uve_optional_folds_are_opt_in() -> None:
    data = _fold_data()
    op = roles.UVE(preset="plsvarsel", noise_seed=7)
    inputs = n4m_fit_inputs(op, data, range(24), ExecutionContext())
    op.fit(data.x({}), data.y({}).ravel(), **inputs)
    assert "fold_ids" not in inputs


def test_rosa_requires_contiguous_blocks(dataset) -> None:
    with pytest.raises(ValueError, match="blocks require a source-contiguous layout"):
        n4m_fit_inputs(roles.ROSA(), dataset, range(6), ExecutionContext().with_layout("3d_transpose"))
    inputs = n4m_fit_inputs(roles.ROSA(), dataset, range(6), ExecutionContext())
    assert inputs["blocks"] == [3, 3]
    roles.ROSA().fit(dataset.x_rows(range(6)), dataset.y({})[:6].ravel(), **inputs)


def test_branch_weights_use_active_sample_ids() -> None:
    data = SpectroDataset("branch")
    data.add_samples(np.ones((8, 3)), {"partition": "train"})
    data.add_metadata(np.array([[i, "cartesian_full"] for i in "aabcdeef"]), ["physical_sample_id", "representation"])
    context = ExecutionContext(custom={"sample_partition": {"sample_indices": [4, 5, 6, 7]}})
    controller = SklearnModelController()
    weighted = roles.method_class("models.regularized.weighted_pls")
    for model in (weighted(), roles.DIPLS()):
        influence = controller._resolve_fit_influence_for_training(
            dataset=data, context=context, model_config={}, model=model, X_train=data.x_rows([4, 5, 6]), train_indices=[0, 1, 2],
        )
        assert influence is not None
        resolution, _ = influence
        if isinstance(model, weighted):
            np.testing.assert_array_equal(resolution.sample_weight, [1, 0.5, 0.5])
        else:
            assert resolution.resample_indices is not None
            np.testing.assert_array_equal(np.bincount(resolution.resample_indices), [2, 1, 1])


@pytest.mark.parametrize("sequential", [False, True])
def test_sample_augmentation_fit_rows_include_children(monkeypatch, sequential) -> None:
    import nirs4all.controllers.transforms.transformer as transforms

    data = _fold_data()
    data.augment_samples(data.x_rows([0, 9]), ["raw"], "copy", count=[int(i in {0, 9}) for i in range(24)])
    context = ExecutionContext().with_processing([["raw"]]).with_metadata(augment_sample=True, target_samples=[1, 2])
    ids = []

    def capture(operator, dataset, fit_ids, fit_context):
        ids.extend(fit_ids)
        return n4m_fit_inputs(operator, dataset, fit_ids, fit_context)

    monkeypatch.setattr(transforms, "n4m_fit_inputs", capture)
    controller = TransformerMixinController()
    execute = controller._execute_for_sample_augmentation_sequential if sequential else controller._execute_for_sample_augmentation
    execute(roles.SNV(), data, context, RuntimeContext(), "train", None, None, declared_inputs={})
    np.testing.assert_array_equal(ids, np.arange(26))
    np.testing.assert_array_equal(n4m_fit_inputs(roles.EPO(), data, [24, 25, 0], context)["groups"], [0, 1, 0])
    context.custom["fit_inputs"] = {"fold_ids": "pipeline"}
    np.testing.assert_array_equal(n4m_fit_inputs(roles.SPA(), data, [24, 25, 0], context)["fold_ids"], [0, 1, 0])


@pytest.mark.parametrize("approach,phases", [("single", False), ("individual", False), ("grouped", False), ("grouped", True), ("single", True)])
def test_optuna_supplies_feature_groups(approach, phases) -> None:
    data = _fold_data()
    tuning = {"approach": approach, "n_trials": 1, "model_params": {"n_components": [1]}, "metric": "rmse"}
    if phases:
        tuning["phases"] = [{"n_trials": 1, "sampler": "random"}]
    config = {"model_instance": roles.GroupSparsePLS(), "fit_inputs": {"feature_groups": np.repeat(np.arange(4), 4).tolist()}}
    controller = SklearnModelController()
    controller.verbose = 0
    results = OptunaManager().finetune(
        data, config, data.x({}), data.y({}), None, None, data.folds if approach != "single" else [], tuning, ExecutionContext(), controller,
    )
    for result in results if isinstance(results, list) else [results]:
        assert np.isfinite(result.best_value)


def test_optuna_weights_follow_trial_rows(monkeypatch) -> None:
    data = _fold_data()
    data.add_metadata(np.array([[str(i // 3), "cartesian_full"] for i in range(24)]), ["physical_sample_id", "representation"])
    weighted = roles.method_class("models.regularized.weighted_pls")
    seen = []
    fit = weighted.fit

    def capture(self, X, y, **kwargs):
        seen.append((X.copy(), kwargs.get("sample_weight")))
        return fit(self, X, y, **kwargs)

    monkeypatch.setattr(weighted, "fit", capture)
    controller = SklearnModelController()
    controller.verbose = 0
    OptunaManager().finetune(
        data, {"model_instance": weighted()}, data.x({}), data.y({}), None, None, data.folds,
        {"approach": "grouped", "n_trials": 1, "model_params": {"n_components": [1]}}, ExecutionContext(), controller,
    )
    assert len(seen) == 3
    for (X, weights), (train, _) in zip(seen, data.folds, strict=True):
        np.testing.assert_array_equal(X, data.x_rows(train))
        groups = np.asarray(train) // 3
        np.testing.assert_allclose(weights, 1 / np.bincount(groups)[groups])


def test_trial_reference_uses_fold_fitted_preprocessing(monkeypatch) -> None:
    from sklearn.preprocessing import StandardScaler

    from tests._legacy_preprocessing import FoldPreprocessing

    data = _paired_dataset()
    context = ExecutionContext(custom={"_current_source_idx": 0}).with_partition(None).with_processing([["raw"], ["raw"]])
    plan = FoldPreprocessing.capture(data, context)
    plan.replay.steps = [(1, StandardScaler())]
    context.custom["cv_preprocessing"] = plan
    targets = []
    fit = roles.DIPLS.fit

    def capture(self, X, y, **kwargs):
        targets.append(kwargs["X_target"])
        return fit(self, X, y, **kwargs)

    monkeypatch.setattr(roles.DIPLS, "fit", capture)
    controller = SklearnModelController()
    controller.verbose = 0
    result = OptunaManager().finetune(
        data, {"model_instance": roles.DIPLS()}, data.x({}, concat_source=False)[0], data.y({}), None, None, data.folds,
        {"approach": "grouped", "n_trials": 1, "model_params": {"n_components": [1]}}, context, controller,
    )
    assert np.isfinite(result.best_value)
    for target, (train, _) in zip(targets, data.folds, strict=True):
        expected = StandardScaler().fit_transform(data.x_rows(train, concat_source=False)[1])
        np.testing.assert_allclose(target, expected, atol=1e-6)


def test_nested_ds_fit_excludes_test_references(monkeypatch) -> None:
    from sklearn.feature_selection import SelectKBest, f_regression

    from tests._legacy_preprocessing import observe_feature_step

    seen = []
    fit = roles.DS.fit

    def capture(self, X, **kwargs):
        seen.append((len(X), len(kwargs["X_target"])))
        return fit(self, X, **kwargs)

    monkeypatch.setattr(roles.DS, "fit", capture)

    def transformed(delta):
        data = _paired_dataset()
        test = np.random.default_rng(7).normal(size=(6, 3))
        data.add_samples([test, test + delta], {"partition": "test"})
        data.add_targets(test[:, 0] + test[:, 1])
        context = ExecutionContext().with_partition(None).with_processing([["raw"], ["raw"]])
        ds = {"preprocessing": roles.DS(), "fit_inputs": {"target_source": 1}, "fit_on_all": True}
        for step in ({"feature_augmentation": [ds]}, SelectKBest(f_regression, k=2)):
            observe_feature_step(step, data, context, RuntimeContext())
        train = data.folds[0][0]
        plan = context.custom["cv_preprocessing"]
        _, local = plan.fit_fold(data, context, train)
        return local.x_rows(train, concat_source=False)[0]

    baseline, perturbed = transformed(0), transformed(10)
    assert seen == [(16, 16), (16, 16)]
    np.testing.assert_array_equal(baseline, perturbed)


@pytest.mark.parametrize("role", [roles.AOMPLS, roles.AOMSweep, roles.AOMRidgeGlobal])
@pytest.mark.parametrize("policy", ["auto", "required"])
def test_aom_refit_keeps_shuffled_folds(role, policy) -> None:
    from sklearn.feature_selection import SelectKBest, f_regression
    from sklearn.model_selection import KFold

    from tests._legacy_preprocessing import FoldPreprocessing
    from tests._legacy_refit.executor import _make_full_train_fold_step
    from tests._legacy_splitters import CrossValidatorController

    data = _fold_data()
    data.set_folds([])
    context = ExecutionContext(custom={"use_pipeline_folds_for_aom": policy}).with_partition(None).with_processing([["raw"]])
    plan = FoldPreprocessing.capture(data, context)
    plan.replay.steps = [(1, SelectKBest(f_regression, k=14))]
    splitter = KFold(3, shuffle=True, random_state=42)
    step = _make_full_train_fold_step(data, {"split": splitter})
    CrossValidatorController().execute(StepParser().parse(step), data, context, RuntimeContext(), mode="train")
    assert len(data.folds) == 1
    train, _ = data.folds[0]
    _, local = plan.fit_fold(data, context, train)
    X, y = local.x_rows(train), data.y({})[train].ravel()
    expected = np.empty(len(train), dtype=int)
    for index, (_, val) in enumerate(splitter.split(X)):
        expected[val] = index
    inputs = n4m_fit_inputs(role(), local, train, context)
    actual = role().fit(X, y, **inputs).predict(X)
    np.testing.assert_array_equal(actual, role().fit(X, y, fold_ids=expected).predict(X))
    np.testing.assert_array_equal(inputs["fold_ids"], expected)


@pytest.mark.parametrize("role", [roles.AOMRobustHPO, roles.POPPLS])
def test_required_aom_cannot_fall_back(role) -> None:
    data = _fold_data()
    data.set_folds([])
    controller = SklearnModelController()
    controller.verbose = 0
    with pytest.raises(ValueError, match="fold_ids|folds are required"):
        controller._build_and_train_model(
            data, {"model_instance": role(), "train_params": {"use_pipeline_folds_for_aom": "required"}},
            ExecutionContext(), RuntimeContext(), SimpleNamespace(name=role.__name__),
            data.x({}), data.y({}), None, None, data.x({}), None, None, train_sample_ids=list(range(24)),
        )


def test_explicit_aom_fold_request_requires_folds() -> None:
    data = _fold_data()
    data.set_folds([])
    with pytest.raises(ValueError, match="fold_ids"):
        n4m_fit_inputs(roles.AOMPLS(), data, range(24), ExecutionContext(custom={"fit_inputs": {"fold_ids": "pipeline"}}))


def _forced_layout_transfer(transfer):
    from sklearn.feature_selection import SelectKBest, f_regression
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold

    data = _paired_dataset()
    test = np.random.default_rng(7).normal(size=(6, 3))
    data.add_samples([test, test + 0.1], {"partition": "test"})
    data.add_targets(test[:, 0] + test[:, 1])
    ds = {"preprocessing": roles.DS(), "fit_inputs": {"target_source": 1}}
    stages = [ds, KFold(3), {"model": Ridge(), "force_layout": "3d_transpose"}] if transfer == "DS" else [
        SelectKBest(f_regression, k=3), KFold(3), {"model": roles.DIPLS(), "force_layout": "3d_transpose"},
    ]
    return data, stages


@pytest.mark.parametrize("transfer", ["DS", "DIPLS"])
def test_forced_layout_fold_predictions_and_export(tmp_path, transfer) -> None:
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold

    data, stages = _forced_layout_transfer(transfer)
    primary, reference = data.x({}, concat_source=False)
    y = data.y({}).ravel()
    expected = []
    for train, _ in KFold(3).split(primary[:24]):
        if transfer == "DS":
            mapped = roles.DS().fit(primary[train], X_target=reference[train]).transform(primary).astype(np.float32)
            features = np.stack([mapped, reference], axis=2).reshape(30, 6)
            model = Ridge().fit(features[train], y[train, None])
        else:
            features = primary
            model = roles.DIPLS().fit(features[train], y[train], X_target=reference[train])
        expected.append(model.predict(features[24:]).ravel())
    with _legacy_oracle.run(stages, data, engine="legacy", workspace_path=tmp_path / "ws", save_charts=False, verbose=0, refit=False) as result:
        archive = result.export(tmp_path / "forced.n4a")
        for record in result.predictions.filter_predictions(partition="test", load_arrays=True):
            if record["fold_id"] not in ("avg", "w_avg"):
                np.testing.assert_allclose(record["y_pred"].ravel(), expected[int(record["fold_id"])], rtol=1e-5, atol=1e-6)
        raw = np.column_stack([primary[24:], reference[24:]])
        for matrix in ([raw, primary[24:]] if transfer == "DIPLS" else [raw]):
            actual = _legacy_oracle.predict(archive, matrix, engine="legacy", verbose=0)
            np.testing.assert_allclose(actual.y_pred.ravel(), np.mean(expected, axis=0), rtol=1e-5, atol=1e-6)
            replay = _legacy_oracle.predict(result.best, matrix, engine="legacy", workspace_path=tmp_path / "ws", verbose=0)
            np.testing.assert_allclose(replay.y_pred.ravel(), np.mean(expected, axis=0), rtol=1e-5, atol=1e-6)



@pytest.mark.parametrize("transfer", ["DS", "DIPLS"])
def test_native_forced_layout_requires_shaped_binding(tmp_path, transfer, monkeypatch) -> None:
    from nirs4all_core import native_workspace
    from sklearn.linear_model import Ridge

    import nirs4all
    from nirs4all.pipeline.dagml.rt import RtError

    data, stages = _forced_layout_transfer(transfer)
    project = tmp_path / "workspace"
    native_workspace(project, "create", project_id="forced-layout-transfer")
    before = native_workspace(project, "list", read_only=True, verify_objects=True)

    def unexpected_fit(*args, **kwargs):
        pytest.fail("The unsupported shaped route must refuse before fitting")

    for cls in (roles.DS, roles.DIPLS, Ridge):
        monkeypatch.setattr(cls, "fit", unexpected_fit)
    with pytest.raises(RtError, match="non-2D force_layout .* requires a shaped data-plane binding") as error:
        nirs4all.run(stages, data, engine="dag-ml", workspace_path=project, save_charts=False, verbose=0, refit=False)
    assert error.value.cause == "unsupported_shape"
    assert native_workspace(project, "list", read_only=True, verify_objects=True) == before
    assert not list((project / "objects").iterdir())


@pytest.mark.parametrize("engine,phases", [("optuna", False), ("optuna", True), ("n4m", False)])
@pytest.mark.parametrize("preprocess", [False, True])
def test_tuning_holdout_keeps_augmented_origins(monkeypatch, engine, phases, preprocess) -> None:
    from sklearn.preprocessing import StandardScaler

    from nirs4all.optimization.n4m_engine import N4MFinetuneManager
    from tests._legacy_preprocessing import FoldPreprocessing

    data = _fold_data()
    data.augment_samples(data.x_rows([0, 9]), ["raw"], "copy", count=[int(i in {0, 9}) for i in range(24)])
    context = ExecutionContext().with_partition(None).with_processing([["raw"]])
    seen = {}
    if preprocess:
        plan = FoldPreprocessing.capture(data, context)
        plan.replay.steps = [(1, StandardScaler())]
        context.custom["cv_preprocessing"] = plan
        fit = StandardScaler.fit

        def capture(self, X, *args, **kwargs):
            seen["preprocessing"] = X.copy()
            return fit(self, X, *args, **kwargs)

        monkeypatch.setattr(StandardScaler, "fit", capture)
    controller = SklearnModelController()
    controller.verbose = 0
    train = controller._train_model

    def capture_trial(model, X, y, X_val, y_val, **kwargs):
        seen.update(train=y.ravel(), val=y_val.ravel(), ids=kwargs["_methods_fit"][1])
        return train(model, X, y, X_val, y_val, **kwargs)

    monkeypatch.setattr(controller, "_train_model", capture_trial)
    config = {"model_instance": roles.GroupSparsePLS(), "fit_inputs": {"feature_groups": np.repeat(np.arange(4), 4).tolist()}}
    tuning = {"approach": "single", "n_trials": 1, "model_params": {"n_components": [1]}}
    if phases:
        tuning["phases"] = [{"n_trials": 1, "sampler": "random"}]
    manager = OptunaManager() if engine == "optuna" else N4MFinetuneManager()
    result = manager.finetune(data, config, data.x({}), data.y({}), None, None, [], tuning, context, controller)
    assert not isinstance(result, list)
    assert np.isfinite(result.best_value)
    if preprocess:
        np.testing.assert_array_equal(seen["preprocessing"], data.x_rows(sorted(seen["ids"])))
    assert len(seen["val"]) == 5
    assert 9 in seen["ids"] and 25 in seen["ids"]
    assert not set(seen["train"]).intersection(seen["val"])
    for origin, child in [(0, 24), (9, 25)]:
        assert (origin in seen["ids"]) == (child in seen["ids"])


@pytest.mark.parametrize("approach,phases", [("single", False), ("individual", False), ("grouped", False), ("grouped", True), ("single", True)])
@pytest.mark.parametrize("role,missing", [(roles.GroupSparsePLS, "feature_groups"), (roles.DIPLS, "X_target")])
def test_optuna_propagates_required_inputs(approach, phases, role, missing) -> None:
    data = _fold_data()
    controller = SklearnModelController()
    controller.verbose = 0
    tuning = {"approach": approach, "n_trials": 1, "model_params": {"n_components": [1]}}
    if phases:
        tuning["phases"] = [{"n_trials": 1, "sampler": "random"}]
    with pytest.raises(ValueError, match=f"requires Methods fit input '{missing}'"):
        OptunaManager().finetune(
            data, {"model_instance": role()}, data.x({}), data.y({}), None, None, data.folds if approach != "single" else [], tuning, ExecutionContext(), controller,
        )


def test_native_study_propagates_required_inputs() -> None:
    from nirs4all.optimization.n4m_engine import N4MFinetuneManager

    data = _fold_data()
    controller = SklearnModelController()
    controller.verbose = 0
    with pytest.raises(ValueError, match="requires Methods fit input 'feature_groups'"):
        N4MFinetuneManager().finetune(
            data, {"model_instance": roles.GroupSparsePLS()}, data.x({}), data.y({}), None, None, data.folds,
            {"approach": "grouped", "n_trials": 1, "model_params": {"n_components": [1]}}, ExecutionContext(), controller,
        )


def test_variance_selection_is_fold_local() -> None:
    from n4m.feature_selection import Selector
    from sklearn.linear_model import Ridge

    from tests._legacy_preprocessing import observe_feature_step

    def fit(delta):
        data = _fold_data()
        train, val = data.folds[0]
        X = data.x({})
        X[val, 15] += delta
        changed = SpectroDataset("perturbation")
        changed.add_samples(X, {"partition": "train"})
        changed.add_targets(data.y({}))
        context = ExecutionContext().with_partition(None).with_processing([["raw"]])
        op = Selector("filters.variance", 2, {"top_k": 1})
        changed.set_folds(data.folds)
        observe_feature_step(op, changed, context, RuntimeContext())
        plan = context.custom["cv_preprocessing"]
        features = plan.prepare_fold(changed, context, train).transform(plan.raw_features(train))
        return features, Ridge().fit(features, data.y({})[train]).predict(features)

    baseline, perturbed = fit(0), fit(100)
    for expected, actual in zip(baseline, perturbed, strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_feature_fit_state_controls_replay() -> None:
    from sklearn.preprocessing import FunctionTransformer, StandardScaler

    from nirs4all.pipeline.execution.preprocessing import feature_step

    assert feature_step(FunctionTransformer()) == (True, False)
    assert feature_step(StandardScaler()) == (True, True)
    assert feature_step(roles.MSC()) == (True, True)
    assert feature_step(roles.SNV()) == (True, False)


def _repeated_data(partitions=None):
    from nirs4all.data.raw_multisource import AlignedMaterialization

    X = np.repeat(_fold_data().x({})[:12], 2, axis=0)
    return AlignedMaterialization(
        "cartesian_full", X, [f"sample-{i // 2}" for i in range(24)], [str(i) for i in range(16)],
        (X[:, 0] + X[:, 1]).tolist(), partitions=partitions,
    ).to_spectro_dataset()


@pytest.mark.parametrize("engine", ["optuna", "n4m"])
def test_tuning_holdout_keeps_physical_samples(monkeypatch, engine) -> None:
    from nirs4all.optimization.n4m_engine import N4MFinetuneManager

    data = _repeated_data()
    data.set_folds(_fold_data().folds)
    controller = SklearnModelController()
    controller.verbose = 0
    manager = OptunaManager() if engine == "optuna" else N4MFinetuneManager()
    seen = []
    train = controller._train_model

    def capture(model, X, y, X_val, y_val, **kwargs):
        seen.append((X.copy(), X_val.copy()))
        return train(model, X, y, X_val, y_val, **kwargs)

    monkeypatch.setattr(controller, "_train_model", capture)
    result = manager.finetune(
        data, {"model_instance": roles.WeightedPLS()}, data.x({}), data.y({}), None, None, data.folds,
        {"approach": "single", "n_trials": 1, "model_params": {"n_components": [1]}}, ExecutionContext(), controller,
    )
    assert not isinstance(result, list)
    assert np.isfinite(result.best_value)
    [(training, validation)] = seen
    assert set(map(tuple, training)).isdisjoint(map(tuple, validation))
    assert (len(training), len(validation)) == (18, 6)


@pytest.mark.parametrize("defect", ["exclusions", "overlap"])
@pytest.mark.parametrize("policy", ["required", "auto"])
def test_lossy_refit_folds_are_not_forwarded(defect, policy) -> None:
    data = _fold_data()
    blocks = [val for _, val in data.folds]
    folds = [(blocks[(i + 1) % 3], val) for i, val in enumerate(blocks)] if defect == "exclusions" else data.folds + data.folds[:1]
    data.set_folds([(list(range(24)), [])])
    data._nirs4all_aom_pipeline_folds = folds
    context = ExecutionContext(custom={"use_pipeline_folds_for_aom": policy})
    if policy == "required":
        with pytest.raises(ValueError, match="fold_ids"):
            n4m_fit_inputs(roles.AOMSweep(), data, range(24), context)
    else:
        assert "fold_ids" not in n4m_fit_inputs(roles.AOMSweep(), data, range(24), context)


@pytest.mark.parametrize("partition", ["train", "test", "val", "validation"])
def test_reference_must_be_physically_independent(partition) -> None:
    data = _repeated_data(["train"] * 16 + [partition, "reference"] * 4)
    context = ExecutionContext(custom={"fit_inputs": {"target_partition": "reference"}})
    with pytest.raises(ValueError, match="overlap"):
        n4m_fit_inputs(roles.DIPLS(), data, range(16), context)


@pytest.mark.parametrize("generic", [False, True])
@pytest.mark.parametrize("method", ["selection.interval_select", "selection.uve"])
def test_selector_pipeline_folds_are_local(method, generic) -> None:
    from n4m.feature_selection import Selector

    data = _fold_data()
    context = ExecutionContext(custom={"fit_inputs": {"fold_ids": "pipeline"}})
    params = {"interval_width": 4} if method == "selection.interval_select" else {"noise_seed": 7, "min_features": 1}
    for train, _ in data.folds:
        op = Selector(method, 2, params) if generic else roles.method_class(method)(**params)
        inputs = n4m_fit_inputs(op, data, train, context)
        op.fit(data.x_rows(train), data.y({})[train].ravel(), **inputs)
        np.testing.assert_array_equal(inputs["fold_ids"], np.repeat([0, 1], 8))


def test_poppls_preserves_owner_cv_by_default() -> None:
    from sklearn.model_selection import KFold

    data = _fold_data()
    X = data.x({})
    y = np.random.default_rng(42).normal(size=len(X))
    data.set_folds([(train.tolist(), val.tolist()) for train, val in KFold(3, shuffle=True, random_state=42).split(X)])
    controller = SklearnModelController()
    controller.verbose = 0
    model = controller._build_and_train_model(
        data, {"model_instance": roles.POPPLS()}, ExecutionContext(), RuntimeContext(), SimpleNamespace(name="POPPLS"),
        X, y[:, None], None, None, X, None, None, pipeline_folds=data.folds, train_sample_ids=list(range(24)),
    )
    np.testing.assert_array_equal(model.predict(X), roles.POPPLS().fit(X, y).predict(X))
    assert "fold_ids" not in n4m_fit_inputs(roles.POPPLS(), data, range(24), ExecutionContext())
    explicit = ExecutionContext(custom={"use_pipeline_folds_for_aom": "required"})
    assert "fold_ids" in n4m_fit_inputs(roles.POPPLS(), data, range(24), explicit)


def test_repetition_key_controls_reference_folds_and_children() -> None:
    data = _fold_data()
    data.add_metadata(np.array([[str(i // 2)] for i in range(24)]), ["specimen"])
    data.set_repetition("specimen")
    data.augment_samples(data.x_rows([1]), ["raw"], "copy", count=[int(i == 1) for i in range(24)])
    requested = ExecutionContext(custom={"fit_inputs": {"fold_ids": "pipeline"}})
    ids = [24, 16, 0, 9, 24]
    inputs = n4m_fit_inputs(roles.IntervalSelect(), data, ids, requested)
    np.testing.assert_array_equal(inputs["fold_ids"], [0, 2, 0, 1, 0])

    # The split is complementary by row, but splits every physical sample.
    even, odd = list(range(0, 24, 2)), list(range(1, 24, 2))
    data.set_folds([(even, odd), (odd, even)])
    with pytest.raises(ValueError, match="physical sample"):
        n4m_fit_inputs(roles.IntervalSelect(), data, ids, requested)
    with pytest.raises(ValueError, match="physical sample"):
        SklearnModelController()._remap_folds_to_positions(data, ExecutionContext(), "train")
    data._indexer.update_by_indices([0], {"partition": "reference"})
    with pytest.raises(ValueError, match="overlap"):
        n4m_fit_inputs(roles.DIPLS(), data, [24], ExecutionContext(custom={"fit_inputs": {"target_partition": "reference"}}))
