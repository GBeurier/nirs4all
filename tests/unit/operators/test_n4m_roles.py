"""n4m generic roles (``n4m.roles``) inside nirs4all pipelines.

Transformers, selectors, regressors and splitters are scikit-learn objects and
run as they are; sample filters and augmenters reach the exclude / tag /
branch and ``sample_augmentation`` steps through small adapters. Every role
runs on the default and the legacy engine.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.operators.augmentation.native import NativeRoleAugmenter, as_augmenter
from nirs4all.operators.filters.native import NativeRoleFilter, as_sample_filter

roles = pytest.importorskip("n4m.roles")

pytestmark = pytest.mark.methods


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    scores = rng.normal(size=(80, 2))
    loadings = rng.normal(size=(2, 50))
    X = scores @ loadings + 1.0 + 0.05 * rng.normal(size=(80, 50))
    y = scores[:, 0] - 0.3 * scores[:, 1]
    return X, y


def run(pipeline, data, engine):
    return nirs4all.run(
        pipeline=pipeline,
        dataset=data,
        verbose=0,
        save_artifacts=False,
        save_charts=False,
        engine=engine,
    )


@pytest.mark.parametrize("engine", [None, "legacy"])
def test_native_regressor_matches_sklearn(data, engine):
    native = run([KFold(3), {"model": roles.PLSRegression(n_components=3)}], data, engine)
    reference = run([KFold(3), {"model": PLSRegression(n_components=3)}], data, engine)
    np.testing.assert_allclose(native.cv_best_score, reference.cv_best_score, rtol=1e-6)


@pytest.mark.parametrize("engine", [None, "legacy"])
@pytest.mark.parametrize(
    "steps",
    [
        [roles.SNV(), KFold(3)],
        [roles.VarianceFilter(top_k=20), KFold(3)],
        [{"exclude": roles.YOutlierFilter(threshold=1.5)}, KFold(3)],
        [{"tag": roles.HighLeverageFilter()}, KFold(3)],
        [roles.SPXYFold(n_splits=3)],
        [{"sample_augmentation": {"transformers": [roles.GaussianNoise(sigma=0.01)], "count": 2}}, KFold(3)],
        # Optional axis: the dataset has no wavelength headers.
        [{"sample_augmentation": {"transformers": [roles.WavelengthShift()], "count": 1}}, KFold(3)],
    ],
    ids=["transformer", "selector", "exclude", "tag", "splitter", "augmenter", "augmenter-axis"],
)
def test_roles_run_in_pipelines(data, engine, steps):
    result = run([*steps, {"model": roles.CPPLS(n_components=3)}], data, engine)
    assert np.isfinite(result.cv_best_score)


def test_sample_filter_adapter(data):
    X, y = data
    role = roles.YOutlierFilter(threshold=0.5)
    adapted = as_sample_filter(role)
    assert isinstance(adapted, NativeRoleFilter)
    assert adapted.exclusion_reason == "YOutlierFilter"
    mask = adapted.fit(X, y).get_mask(X, y)
    np.testing.assert_array_equal(mask, roles.YOutlierFilter(threshold=0.5).fit(X, y).get_mask(X, y))
    assert not mask.all()
    assert as_sample_filter(object()) is None


def test_augmenter_adapter_draws_a_new_seed_per_call(data):
    X, _ = data
    adapted = as_augmenter(roles.GaussianNoise(sigma=0.1, seed=3))
    assert isinstance(adapted, NativeRoleAugmenter)
    adapted.fit(X)
    first, second = adapted.transform(X), adapted.transform(X)
    np.testing.assert_array_equal(first, roles.GaussianNoise(sigma=0.1, seed=3).augment(X))
    np.testing.assert_array_equal(second, roles.GaussianNoise(sigma=0.1, seed=4).augment(X))
    assert as_augmenter(PLSRegression()) is not None
    assert not isinstance(as_augmenter(PLSRegression()), NativeRoleAugmenter)


def test_augmenter_seed_priority(data):
    X, _ = data
    # An explicit role seed becomes the adapter's base seed, directly or already wrapped.
    assert as_augmenter(roles.GaussianNoise(seed=7)).random_state == 7
    assert as_augmenter(NativeRoleAugmenter(roles.GaussianNoise(seed=7))).random_state == 7
    assert NativeRoleAugmenter(roles.GaussianNoise(seed=7)).base_seed == 7
    assert NativeRoleAugmenter(roles.GaussianNoise(seed=7), random_state=11).base_seed == 11
    # An unseeded role stays unseeded for the step to derive one; alone it runs the native default 0.
    unseeded = as_augmenter(roles.GaussianNoise(sigma=0.1))
    assert unseeded.random_state is None
    assert unseeded.base_seed == 0
    unseeded.fit(X)
    first, second = unseeded.transform(X), unseeded.transform(X)
    assert unseeded.seeds_ == [0, 1]
    np.testing.assert_array_equal(first, roles.GaussianNoise(sigma=0.1).augment(X))
    np.testing.assert_array_equal(second, roles.GaussianNoise(sigma=0.1, seed=1).augment(X))


@pytest.mark.parametrize("engine", [None, "legacy"])
@pytest.mark.parametrize(("step_seed", "expected"), [(123, [7, 124, 125]), (None, [7, 0, 0])], ids=["step-seed", "no-step-seed"])
def test_sample_augmentation_keeps_explicit_role_seeds(data, engine, step_seed, expected, monkeypatch):
    """F09: an explicit role seed wins; the step random_state derives seeds for unseeded roles only."""
    from nirs4all.controllers.data.sample_augmentation import SampleAugmentationController
    from nirs4all.pipeline.trace.recorder import TraceRecorder

    resolved: list[list[int | None]] = []
    recorded: list[list[dict]] = []
    record_seeds = SampleAugmentationController._record_seeds
    add_step_metadata = TraceRecorder.add_step_metadata

    def spy_resolved(transformers, runtime_context):
        resolved.append([transformer.base_seed for transformer in transformers])
        record_seeds(transformers, runtime_context)

    def spy_recorded(self, key, value):
        if key == "augmentation_seeds":
            recorded.append(value)
        add_step_metadata(self, key, value)

    monkeypatch.setattr(SampleAugmentationController, "_record_seeds", staticmethod(spy_resolved))
    monkeypatch.setattr(TraceRecorder, "add_step_metadata", spy_recorded)
    config = {
        "transformers": [roles.GaussianNoise(sigma=0.01, seed=7), roles.GaussianNoise(sigma=0.01), roles.MultiplicativeNoise(sigma_gain=0.01)],
        "count": 2,
        "selection": "all",  # deterministic transformer assignment: only the seeds vary
    }
    if step_seed is not None:
        config["random_state"] = step_seed
    pipeline = [{"sample_augmentation": config}, KFold(3), {"model": roles.CPPLS(n_components=3)}]

    scores = [run(pipeline, data, engine).cv_best_score for _ in range(2)]
    assert scores[0] == scores[1]  # repeated runs reproduce the same augmented rows
    assert resolved
    assert all(seeds == expected for seeds in resolved)
    if engine == "legacy":  # the executor traces training steps; the seeds are part of it
        assert recorded
        assert all(entry == [{"operator": type(role).__name__, "seed": seed} for role, seed in zip(config["transformers"], expected, strict=True)] for entry in recorded)


@pytest.mark.parametrize(
    "method",
    ["augmentation.noise.gaussian_noise", "augmentation.environmental.temperature", "augmentation.wavelength.wavelength_shift"],
    ids=["no-axis", "axis-required", "axis-optional"],
)
def test_batch_scope_augments_the_calibration_batch_once_with_the_role_seed(method):
    """The qualified augmentation recipe: one seeded draw over the whole calibration batch, one origin per row."""
    from nirs4all.data.dataset import SpectroDataset
    from nirs4all.pipeline.config.context import ExecutionContext, RuntimeContext
    from nirs4all.pipeline.steps.step_runner import StepRunner

    rng = np.random.default_rng(5)
    X, y = rng.normal(size=(10, 6)) + 2.0, rng.normal(size=10)
    wavelengths = np.linspace(1100.0, 1150.0, 6)
    train, test = {"partition": "train"}, {"partition": "test"}

    def augmented(scope):
        dataset = SpectroDataset("batch_scope")
        dataset.add_samples(X[:8], train, headers=[str(v) for v in wavelengths], header_unit="nm")
        dataset.add_samples(X[8:], test)
        dataset.add_targets(y)
        held_out = dataset.x(test).copy()
        step = {"transformers": [roles.method_class(method)(seed=11)], "count": 1, "selection": "all", "variation_scope": scope}
        runner = StepRunner(verbose=0)
        runner.execute({"sample_augmentation": step}, dataset, ExecutionContext(), RuntimeContext(step_runner=runner))
        rows, origins = dataset._indexer.x_indices(train), dataset._indexer.y_indices(train)
        generated = rows != origins
        np.testing.assert_array_equal(origins[generated], np.arange(8))
        np.testing.assert_array_equal(dataset.y(train)[generated], dataset.y(train, include_augmented=False))
        np.testing.assert_array_equal(dataset.x(test), held_out)
        return dataset.x(train, include_augmented=False), dataset.x(train)[generated]

    base, batch = augmented("batch")
    role = roles.method_class(method)(seed=11)
    axis = None if role.input_requirements()["axis"] == "none" else wavelengths
    np.testing.assert_array_equal(batch, role.augment(base.astype(np.float64), axis=axis).astype(batch.dtype))
    # The default "sample" scope is another recipe: row i is augmented alone with seed 11 + i.
    rows = [roles.method_class(method)(seed=11 + i).augment(base[i : i + 1].astype(np.float64), axis=axis) for i in range(len(base))]
    per_row = np.vstack(rows).astype(batch.dtype)
    np.testing.assert_array_equal(augmented("sample")[1], per_row)
    if method == "augmentation.noise.gaussian_noise":
        assert not np.array_equal(per_row, batch)


def test_role_token_round_trips_through_serialization():
    from nirs4all.pipeline.config.component_serialization import deserialize_component, serialize_component

    assert serialize_component(roles.SNV()) == "n4m:preprocessing.scatter.snv"
    token = serialize_component(roles.CPPLS(n_components=3))
    assert token == {"class": "n4m:models.pls.cppls", "params": {"n_components": 3}}
    assert deserialize_component(token).get_params() == roles.CPPLS(n_components=3).get_params()
    assert isinstance(deserialize_component("n4m:preprocessing.scatter.snv"), roles.SNV)


@pytest.mark.parametrize("engine", [None, "legacy"])
def test_json_recipe_of_role_tokens_runs(data, engine, tmp_path):
    import json

    recipe = {
        "pipeline": [
            "n4m:preprocessing.scatter.snv",
            {"exclude": {"class": "n4m:filters.y_outlier", "params": {"threshold": 2.0}}},
            {"class": "sklearn.model_selection.KFold", "params": {"n_splits": 3}},
            {"model": {"class": "n4m:models.pls.cppls", "params": {"n_components": 3}}},
        ]
    }
    path = tmp_path / "recipe.json"
    path.write_text(json.dumps(recipe), encoding="utf-8")
    direct = [
        roles.SNV(),
        {"exclude": roles.YOutlierFilter(threshold=2.0)},
        KFold(3),
        {"model": roles.CPPLS(n_components=3)},
    ]
    np.testing.assert_allclose(run(str(path), data, engine).cv_best_score, run(direct, data, engine).cv_best_score, rtol=1e-12)


@pytest.mark.parametrize("make", [
    lambda: roles.HighLeverageFilter(),  # live instance
    lambda: "n4m:filters.high_leverage",  # default parameters serialize to a bare token
    lambda: {"class": "n4m:filters.y_outlier", "params": {"threshold": 2.1}},  # explicit parameters
], ids=["instance", "token", "dict"])
def test_filters_resolve_from_every_representation(make):
    from nirs4all.operators.filters.native import resolve_sample_filter

    resolved = resolve_sample_filter(make())
    assert isinstance(resolved, NativeRoleFilter)
    assert resolve_sample_filter("sklearn.preprocessing.StandardScaler") is None


@pytest.mark.parametrize("engine", [None, "legacy"])
def test_default_filter_runs_in_by_filter_branch(data, engine):
    # Default parameters make the filter serialize to "n4m:filters.high_leverage".
    pipeline = [
        {"branch": {"by_filter": roles.HighLeverageFilter(), "steps": [roles.SNV()]}},
        {"merge": "concat"},
        KFold(3),
        {"model": PLSRegression(n_components=2)},
    ]
    assert np.isfinite(run(pipeline, data, engine).cv_best_score)


def test_dagml_branch_filter_resolves_default_role_token():
    from nirs4all.pipeline.config.component_serialization import serialize_component
    from nirs4all.pipeline.dagml.run_paths import _branch_filter_from_spec

    token = serialize_component(roles.HighLeverageFilter())
    assert token == "n4m:filters.high_leverage"
    assert isinstance(_branch_filter_from_spec(token), NativeRoleFilter)
