"""n4m generic roles (``n4m.roles``) inside nirs4all pipelines.

Transformers, selectors, regressors and splitters are scikit-learn objects and
run as they are; sample filters and augmenters reach the exclude / tag /
branch and ``sample_augmentation`` steps through small adapters. Every role
runs through the public SDK router with a scoped assertion.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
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


def run(pipeline, data):
    return nirs4all.run(
        pipeline=pipeline,
        dataset=data,
        verbose=0,
        save_artifacts=False,
        save_charts=False,
        engine="dag-ml",
    )


def test_native_regressor_matches_sklearn(data, tmp_path):
    from nirs4all.data.dataset import SpectroDataset

    x, y = data
    stored = SpectroDataset("oracle")
    stored.add_samples(x)
    stored.add_targets(y)
    x_fit = stored.x({}, layout="2d").astype(np.float64)
    y_fit = stored.y({}).astype(np.float64).ravel()
    expected = np.empty_like(y_fit)
    folds = list(KFold(3).split(x_fit))
    for train, validation in folds:
        expected[validation] = PLSRegression(n_components=3).fit(x_fit[train], y_fit[train]).predict(x_fit[validation]).ravel()
    rmse = np.sqrt(np.mean((expected - y_fit) ** 2))
    with run([KFold(3), {"model": PLSRegression(n_components=3)}], data) as host:
        np.testing.assert_allclose(host.cv_best_score, rmse, rtol=1e-6)
        host_score = host.cv_best_score
    with run([KFold(3), {"model": roles.PLSRegression(n_components=3)}], data) as native:
        assert native.execution_lane == "native_methods"
        np.testing.assert_allclose(native.cv_best_score, host_score, rtol=1e-6)
        np.testing.assert_allclose(native.cv_best_score, rmse, rtol=1e-6)
        for index, (_, validation) in enumerate(folds):
            row, = native.predictions.filter_predictions(partition="val", fold_id=str(index), load_arrays=True)
            np.testing.assert_array_equal(row["sample_indices"], validation)
            np.testing.assert_allclose(np.ravel(row["y_pred"]), expected[validation], rtol=1e-6, atol=1e-8)
        archive = native.export(tmp_path / "pls.n4a")

    x_test = (x_fit[:6] + 0.1).astype(np.float32).astype(float)
    expected_final = PLSRegression(n_components=3).fit(x_fit, y_fit).predict(x_test).ravel()
    prediction = nirs4all.predict(archive, x_test)
    np.testing.assert_allclose(np.ravel(prediction.y_pred), expected_final, rtol=1e-6, atol=1e-8)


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
def test_roles_run_in_pipelines(data, steps):
    with run([*steps, {"model": roles.CPPLS(n_components=3)}], data) as result:
        assert np.isfinite(result.cv_best_score)
        rows = [result.predictions.filter_predictions(partition="val", fold_id=str(index), load_arrays=True) for index in range(3)]
        assert all(len(fold) == 1 for fold in rows)
        ids = np.concatenate([fold[0]["sample_indices"] for fold in rows])
        assert len(set(ids)) == len(ids)
        assert set(ids) <= set(range(len(data[0])))
        for (row,) in rows:
            assert row["model_name"] == "CPPLS"
            assert np.asarray(row["y_pred"]).size == len(row["sample_indices"]) > 0
            assert np.isfinite(row["y_pred"]).all()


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


@pytest.mark.parametrize(("step_seed", "expected"), [(123, [7, 124, 125]), (None, [7, 0, 0])], ids=["step-seed", "no-step-seed"])
def test_sample_augmentation_keeps_explicit_role_seeds(data, step_seed, expected, monkeypatch):
    """F09: an explicit role seed wins; the step derives only unseeded roles."""
    from nirs4all.controllers.data.sample_augmentation import SampleAugmentationController
    from nirs4all.pipeline.dagml import methods_operands

    recorded = []
    draws = []
    record_seeds = SampleAugmentationController._record_seeds
    augment_rows = methods_operands.augment_rows

    def observe_resolved(transformers, runtime_context):
        recorded.append([(type(transformer.role).__name__, transformer.base_seed) for transformer in transformers])
        record_seeds(transformers, runtime_context)

    def verify_draw(role, values, wavelengths):
        result = augment_rows(role, values, wavelengths)
        assert wavelengths is None
        # The independent Methods binding receives the same inputs and actual
        # resolved seed through its direct role API, without SDK augmentation.
        np.testing.assert_array_equal(result, role.augment(values))
        key = (type(role).__name__, role.get_params()["seed"], values.shape, values.tobytes())
        draws.append((key, result.copy()))
        return result

    monkeypatch.setattr(SampleAugmentationController, "_record_seeds", staticmethod(observe_resolved))
    monkeypatch.setattr(methods_operands, "augment_rows", verify_draw)
    config = {
        "transformers": [roles.GaussianNoise(sigma=0.01, seed=7), roles.GaussianNoise(sigma=0.01), roles.MultiplicativeNoise(sigma_gain=0.01)],
        "count": 2,
        "selection": "all",
    }
    if step_seed is not None:
        config["random_state"] = step_seed
    pipeline = [{"sample_augmentation": config}, KFold(3), {"model": roles.CPPLS(n_components=3)}]

    with run(pipeline, data) as first:
        score = first.cv_best_score
    first_draws = draws.copy()
    draws.clear()
    with run(pipeline, data) as second:
        assert second.cv_best_score == score
    assert recorded
    assert all(entries == list(zip(("GaussianNoise", "GaussianNoise", "MultiplicativeNoise"), expected, strict=True)) for entries in recorded)
    assert first_draws
    # Different fold workers can deliver the same draws in a different
    # order. Compare the actual input/seed pairs and all output rows.
    def by_input(draw):
        return draw[0]

    for (first_key, first_values), (second_key, second_values) in zip(
        sorted(first_draws, key=by_input), sorted(draws, key=by_input), strict=True,
    ):
        assert first_key == second_key
        np.testing.assert_array_equal(first_values, second_values)


def test_role_token_round_trips_through_serialization():
    from nirs4all.pipeline.config.component_serialization import deserialize_component, serialize_component

    assert serialize_component(roles.SNV()) == "n4m:preprocessing.scatter.snv"
    token = serialize_component(roles.CPPLS(n_components=3))
    assert token == {"class": "n4m:models.pls.cppls", "params": {"n_components": 3}}
    assert deserialize_component(token).get_params() == roles.CPPLS(n_components=3).get_params()
    assert isinstance(deserialize_component("n4m:preprocessing.scatter.snv"), roles.SNV)


def test_json_recipe_of_role_tokens_runs(data, tmp_path):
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
    with run(str(path), data) as token_run, run(direct, data) as instance_run:
        np.testing.assert_allclose(token_run.cv_best_score, instance_run.cv_best_score, rtol=1e-12)
        for index in range(3):
            token_row, = token_run.predictions.filter_predictions(partition="val", fold_id=str(index), load_arrays=True)
            instance_row, = instance_run.predictions.filter_predictions(partition="val", fold_id=str(index), load_arrays=True)
            np.testing.assert_array_equal(token_row["sample_indices"], instance_row["sample_indices"])
            np.testing.assert_array_equal(token_row["y_pred"], instance_row["y_pred"])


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


def test_default_filter_runs_in_by_filter_branch(data, monkeypatch):
    # Default parameters make the filter serialize to "n4m:filters.high_leverage".
    pipeline = [
        {"branch": {"by_filter": roles.HighLeverageFilter(), "steps": [roles.SNV()]}},
        {"merge": "concat"},
        KFold(3),
        {"model": PLSRegression(n_components=2)},
    ]
    def forbidden(*args, **kwargs):
        pytest.fail("Methods role was fitted in Python")

    monkeypatch.setattr(roles.SNV, "fit", forbidden)
    monkeypatch.setattr(roles.HighLeverageFilter, "fit", forbidden)
    with run(pipeline, data) as result, run([roles.SNV(), KFold(3), {"model": PLSRegression(n_components=2)}], data) as shared:
        assert np.isfinite(result.cv_best_score)
        assert result.execution_lane == "mixed"
        assert result.cv_best_score == shared.cv_best_score
        for index in range(3):
            row, = result.predictions.filter_predictions(partition="val", fold_id=str(index), load_arrays=True)
            reference, = shared.predictions.filter_predictions(partition="val", fold_id=str(index), load_arrays=True)
            np.testing.assert_array_equal(row["sample_indices"], reference["sample_indices"])
            np.testing.assert_array_equal(row["y_pred"], reference["y_pred"])


def test_dagml_branch_filter_resolves_default_role_token():
    from nirs4all.pipeline.config.component_serialization import serialize_component
    from nirs4all.pipeline.dagml.run_paths import _branch_filter_from_spec

    token = serialize_component(roles.HighLeverageFilter())
    assert token == "n4m:filters.high_leverage"
    assert isinstance(_branch_filter_from_spec(token), NativeRoleFilter)


@pytest.mark.parametrize("step_seed", [None, 11], ids=["unseeded", "seeded"])
def test_result_reports_the_seed_of_every_augmented_row(data, step_seed, monkeypatch):
    """Row i of an augmenter is its own draw, repeatable from the reported seed."""
    X, _ = data
    fits = []
    fit = Ridge.fit

    def record(model, X, y, **options):
        fits.append(np.array(X))
        return fit(model, X, y, **options)

    monkeypatch.setattr(Ridge, "fit", record)
    step = {"transformers": [roles.LinearDrift()], "count": 1}
    if step_seed is not None:
        step["random_state"] = step_seed
    with run([{"sample_augmentation": step}, KFold(3), {"model": Ridge()}], data) as result:
        ((seeds,),) = [metadata["augmentation_seeds"] for metadata in result.per_dataset.values()]
    assert seeds == [{"operator": "LinearDrift", "seed": step_seed or 0}]
    with pytest.warns(UserWarning, match="No splitter"), run([{"sample_augmentation": step}, {"model": Ridge()}], data) as result:
        assert [metadata["augmentation_seeds"] for metadata in result.per_dataset.values()] == [[seeds]]
    stored = X.astype(np.float32).astype(np.float64)
    expected = np.vstack([roles.LinearDrift(seed=seeds[0]["seed"] + i).augment(stored[i : i + 1]) for i in range(len(X))]).astype(np.float32)
    refit = {row.tobytes() for row in max(fits, key=len).astype(np.float32)}
    assert {row.tobytes() for row in expected} <= refit
    assert len({row.tobytes() for row in (expected - stored).astype(np.float32)}) == len(X)


@pytest.mark.parametrize(("method", "params"), [("models.local.lw_pls", {"n_neighbors": 20}), ("models.specialized.gpr_pls", {})])
def test_model_that_keeps_training_rows_needs_consent(data, method, params, tmp_path):
    """The archive of these models holds spectra, so the recipe must allow it."""
    X, y = data
    model = roles.method_class(method)(n_components=2, **params)
    with pytest.raises(Exception, match="allow_training_rows_in_artifact: true"):
        run([KFold(3), {"model": model}], data)
    with pytest.raises(Exception, match="allow_training_rows_in_artifact"):
        run([KFold(3), {"model": Ridge(), "allow_training_rows_in_artifact": True}], data)
    with run([KFold(3), {"model": model, "allow_training_rows_in_artifact": True}], data) as result:
        archive = result.export(tmp_path / "model.n4a")
    expected = roles.method_class(method)(n_components=2, **params).fit(X.astype(np.float32).astype(float), y).predict(X[:5].astype(np.float32).astype(float))
    np.testing.assert_allclose(np.ravel(nirs4all.predict(str(archive), X[:5], verbose=0).y_pred), np.ravel(expected), rtol=1e-6)


def test_unseeded_drift_differs_between_rows(data, monkeypatch):
    """Row i draws its offset and slope from NumPy's generator with seed i."""
    X, _ = data
    fits = []
    fit = Ridge.fit
    monkeypatch.setattr(Ridge, "fit", lambda model, X, y, **options: (fits.append(np.array(X)), fit(model, X, y, **options))[1])
    with run([{"sample_augmentation": {"transformers": [roles.LinearDrift()], "count": 1}}, {"model": Ridge()}], data):
        pass
    axis = np.arange(X.shape[1]) - (X.shape[1] - 1) / 2
    draws = [(rng.uniform(-0.05, 0.05), rng.uniform(-0.01, 0.01)) for rng in map(np.random.default_rng, range(len(X)))]
    expected = np.array([row + offset + slope * axis for row, (offset, slope) in zip(X, draws, strict=True)])
    np.testing.assert_allclose(max(fits, key=len)[len(X):], expected, rtol=0, atol=1e-6)


def test_every_unseeded_augmenter_starts_from_zero(data, monkeypatch):
    """A second augmenter keeps the draw that it has alone, as in 1.10.0."""
    X, _ = data
    fits = []
    fit = Ridge.fit
    monkeypatch.setattr(Ridge, "fit", lambda model, X, y, **options: (fits.append(np.array(X)), fit(model, X, y, **options))[1])
    step = {"transformers": [roles.LinearDrift(), roles.PathLength()], "selection": "all", "count": 2}
    with run([{"sample_augmentation": step}, KFold(3), {"model": Ridge()}], data):
        pass
    expected = roles.PathLength(seed=0).augment(X.astype(np.float32).astype(np.float64)).astype(np.float32)
    assert {row.tobytes() for row in expected} <= {row.tobytes() for row in max(fits, key=len).astype(np.float32)}


@pytest.mark.parametrize(("method", "columns", "groups"), [
    ("splitters.kennard_stone", 0, None), ("splitters.spxy", 1, None), ("splitters.spxy", 2, None),
    ("splitters.spxy_g_fold", 1, "text"), ("splitters.spxy_g_fold", 2, "text"),
])
def test_splitter_folds_equal_the_direct_call(data, method, columns, groups):
    from nirs4all.pipeline.dagml.methods_operands import plan_split

    X, y = data
    targets = np.column_stack([y, y**2])[:, :columns]
    labels = np.array([f"lot {i // 5}" for i in range(len(X))]) if groups else None
    splitter = roles.method_class(method)()
    direct = splitter.split(X, targets if columns else None, np.arange(len(X)) // 5 if groups else None)
    codes = plan_split(splitter, X, targets, [str(i) for i in range(len(X))], labels)
    assert len(codes) > 0
    for (train, validation), (expected_train, expected_validation) in zip(codes, direct, strict=True):
        np.testing.assert_array_equal(train, expected_train)
        np.testing.assert_array_equal(validation, expected_validation)


def test_reference_partition_reaches_every_fit():
    """Domain-invariant PLS fits against unlabelled rows that no fold holds."""
    from nirs4all.data.dataset import SpectroDataset

    rng = np.random.default_rng(5)
    x = (rng.normal(size=(38, 3)) @ rng.normal(size=(3, 8)) + 0.01 * rng.normal(size=(38, 8))).astype(np.float32)
    y = x[:, 0] - x[:, 3]
    x[30:] += 0.4
    stored = SpectroDataset("transfer")
    stored.add_samples(x[:30], {"partition": "train"})
    stored.add_samples(x[30:], {"partition": "new instrument"})
    stored.add_targets(y)
    x = x.astype(np.float64)
    targets = stored.y({"partition": "train"}).astype(float).ravel()
    model = roles.method_class("models.transfer.di_pls")
    with run([KFold(3), {"model": model(n_components=2), "fit_inputs": {"target_partition": "new instrument"}}], stored) as result:
        for index, (train, validation) in enumerate(KFold(3).split(x[:30])):
            row, = result.predictions.filter_predictions(partition="val", fold_id=str(index), load_arrays=True)
            expected = model(n_components=2).fit(x[train], targets[train], X_target=x[30:]).predict(x[validation])
            order = np.argsort(row["sample_indices"])
            np.testing.assert_array_equal(np.sort(row["sample_indices"]), validation)
            np.testing.assert_allclose(np.ravel(row["y_pred"])[order], np.ravel(expected), rtol=1e-12)
    with pytest.raises(Exception, match="separate target reference partition"):
        run([KFold(3), {"model": model(n_components=2), "fit_inputs": {"target_partition": "test"}}], stored)
