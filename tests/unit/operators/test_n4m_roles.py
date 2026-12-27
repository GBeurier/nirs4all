"""n4m generic roles (``n4m.roles``) inside nirs4all pipelines.

Transformers, selectors, regressors and splitters are scikit-learn objects and
run as they are; sample filters and augmenters reach the exclude / tag /
branch and ``sample_augmentation`` steps through small adapters. Every role
runs through `nirs4all.run`.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all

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


def run(pipeline, data, **options):
    return nirs4all.run(
        pipeline=pipeline,
        dataset=data,
        verbose=0,
        save_artifacts=False,
        save_charts=False,
        **options,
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
        np.testing.assert_allclose(native.cv_best_score, host_score, rtol=1e-6)
        np.testing.assert_allclose(native.cv_best_score, rmse, rtol=1e-6)
        for index, (_, validation) in enumerate(folds):
            row, = native.predictions.filter_predictions(partition="val", fold_id=f"fold{index}")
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
        [{"tag": roles.HighLeverageFilter()}, KFold(3)],
        # Optional axis: the dataset has no wavelength headers.
        [{"sample_augmentation": {"transformers": [roles.WavelengthShift()], "count": 1}}, KFold(3)],
    ],
    ids=["tag", "augmenter-axis"],
)
def test_roles_run_in_pipelines(data, steps):
    """The node battery runs the other steps on every host."""
    with run([*steps, {"model": roles.CPPLS(n_components=3)}], data) as result:
        assert np.isfinite(result.cv_best_score)
        rows = [result.predictions.filter_predictions(partition="val", fold_id=f"fold{index}") for index in range(3)]
        assert all(len(fold) == 1 for fold in rows)
        ids = np.concatenate([fold[0]["sample_indices"] for fold in rows])
        assert len(set(ids)) == len(ids)
        assert set(ids) <= set(range(len(data[0])))
        for (row,) in rows:
            assert row["model_name"] == "cppls"
            assert np.asarray(row["y_pred"]).size == len(row["sample_indices"]) > 0
            assert np.isfinite(row["y_pred"]).all()


@pytest.mark.parametrize("seed", [None, 11])
def test_each_augmented_row_has_its_own_draw_and_a_seed_repeats_them(data, seed, monkeypatch):
    X, _ = data
    fits = []
    fit = Ridge.fit
    monkeypatch.setattr(Ridge, "fit", lambda model, X, y, **options: (fits.append(np.array(X)), fit(model, X, y, **options))[1])

    def added(random_state):
        fits.clear()
        steps = [{"sample_augmentation": {"transformers": [roles.LinearDrift()], "count": 1}}, KFold(3), {"model": Ridge()}]
        result = nirs4all.run(steps, data, random_state=random_state, verbose=0, save_artifacts=False, save_charts=False)
        return result.random_state["seed"], max(fits, key=len)[len(X):] - X

    used, drift = added(seed)
    assert len({row.tobytes() for row in drift}) == len(X)
    np.testing.assert_array_equal(added(used)[1], drift)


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
            token_row, = token_run.predictions.filter_predictions(partition="val", fold_id=f"fold{index}")
            instance_row, = instance_run.predictions.filter_predictions(partition="val", fold_id=f"fold{index}")
            np.testing.assert_array_equal(token_row["sample_indices"], instance_row["sample_indices"])
            np.testing.assert_array_equal(token_row["y_pred"], instance_row["y_pred"])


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
        assert result.cv_best_score == shared.cv_best_score
        for index in range(3):
            row, = result.predictions.filter_predictions(partition="val", fold_id=f"fold{index}")
            reference, = shared.predictions.filter_predictions(partition="val", fold_id=f"fold{index}")
            np.testing.assert_array_equal(row["sample_indices"], reference["sample_indices"])
            np.testing.assert_array_equal(row["y_pred"], reference["y_pred"])


@pytest.mark.parametrize(("method", "params"), [("models.local.lw_pls", {"n_neighbors": 20}), ("models.specialized.gpr_pls", {})])
def test_model_that_keeps_training_rows_needs_consent(data, method, params, tmp_path):
    """The archive of these models holds spectra, so the recipe must allow it."""
    X, y = data
    model = roles.method_class(method)(n_components=2, **params)
    with pytest.raises(Exception, match="allow_training_rows_in_artifact"):
        run([KFold(3), {"model": model}], data)
    with pytest.raises(Exception, match="Ridge` does not read `allow_training_rows_in_artifact`"):
        run([KFold(3), {"model": Ridge(), "allow_training_rows_in_artifact": True}], data)
    with run([KFold(3), {"model": model, "allow_training_rows_in_artifact": True}], data) as result:
        archive = result.export(tmp_path / "model.n4a")
    expected = roles.method_class(method)(n_components=2, **params).fit(X, y).predict(X[:5])
    np.testing.assert_allclose(np.ravel(nirs4all.predict(str(archive), X[:5]).y_pred), np.ravel(expected), rtol=1e-6)


def test_unseeded_drift_differs_between_rows(data, monkeypatch):
    """Each copy has its own offset and its own slope for each channel, within the limits of the method."""
    X, _ = data
    fits = []
    fit = Ridge.fit
    monkeypatch.setattr(Ridge, "fit", lambda model, X, y, **options: (fits.append(np.array(X)), fit(model, X, y, **options))[1])
    with run([{"sample_augmentation": {"transformers": [roles.LinearDrift()], "count": 1}}, {"model": Ridge()}], data):
        pass
    axis = np.arange(X.shape[1]) - (X.shape[1] - 1) / 2
    drift = max(fits, key=len)[len(X):] - X
    slope, offset = np.polyfit(axis, drift.T, 1)
    np.testing.assert_allclose(drift, offset[:, None] + slope[:, None] * axis, rtol=0, atol=1e-6)
    assert np.abs(offset).max() <= 0.05 and np.abs(slope).max() <= 0.01
    assert len(np.unique(slope.round(6))) == len(np.unique(offset.round(6))) == len(X)


def test_the_random_state_of_the_run_seeds_every_augmenter(data, monkeypatch):
    """Two augmenters without a seed never draw the same numbers, and the same random state gives the same rows."""
    X, _ = data
    fits = []
    fit = Ridge.fit
    monkeypatch.setattr(Ridge, "fit", lambda model, X, y, **options: (fits.append(np.array(X)), fit(model, X, y, **options))[1])
    step = {"transformers": [roles.PathLength(), roles.PathLength()], "selection": "all", "count": 2}

    def added(random_state):
        fits.clear()
        with run([{"sample_augmentation": step}, KFold(3), {"model": Ridge()}], data, random_state=random_state):
            pass
        rows = max(fits, key=len)
        assert len(rows) == 3 * len(X)
        return rows[len(X):]

    rows = added(5)
    assert len(np.unique(rows, axis=0)) == 2 * len(X)
    np.testing.assert_array_equal(rows, added(5))
    assert not np.array_equal(rows, added(6))


def test_consent_is_refused_for_a_model_that_keeps_no_rows(data):
    with pytest.raises(Exception, match="allow_training_rows_in_artifact"):
        run([KFold(3), {"model": Ridge(), "allow_training_rows_in_artifact": True}], data)


@pytest.mark.parametrize("method", ["splitters.spxy_fold", "splitters.spxy_g_fold"])
def test_a_splitter_reads_every_target_and_the_names_of_the_groups(data, method):
    from nirs4all.data.dataset import SpectroDataset

    X, y = data
    targets = np.column_stack([y, np.sin(np.arange(len(y)) ** 2)])
    lots = np.arange(len(X)) // 5
    stored = SpectroDataset("two targets")
    stored.add_samples(X, {"partition": "train"})
    stored.add_targets(targets)
    stored.add_metadata(np.array([f"lot {lot}" for lot in lots]), headers=["lot"])
    grouped = method.endswith("g_fold")
    splitter = roles.method_class(method)(n_splits=3)

    def alone(targets):
        return [np.sort(validation).tolist() for _, validation in splitter.split(X, targets, lots if grouped else None)]

    step = {"split": splitter, "group_by": "lot"} if grouped else splitter
    with run([step, {"model": Ridge()}], stored) as result:
        folds = {row["fold_id"]: np.sort(row["sample_indices"]).tolist() for row in result.predictions.filter_predictions(partition="val", load_arrays=True)}
    assert [folds[f"fold{index}"] for index in range(3)] == alone(targets) != alone(y)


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
            row, = result.predictions.filter_predictions(partition="val", fold_id=f"fold{index}")
            expected = model(n_components=2).fit(x[train], targets[train], X_target=x[30:]).predict(x[validation])
            order = np.argsort(row["sample_indices"])
            np.testing.assert_array_equal(np.sort(row["sample_indices"]), validation)
            np.testing.assert_allclose(np.ravel(row["y_pred"])[order], np.ravel(expected), rtol=1e-12)
    with pytest.raises(Exception, match="separate target reference partition"):
        run([KFold(3), {"model": model(n_components=2), "fit_inputs": {"target_partition": "test"}}], stored)


def test_a_recipe_reads_the_short_names_of_methods(tmp_path):
    """`n4m.SNV` is `n4m.roles.SNV`, here before a model whose groups of columns alternate."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 6))
    y = x[:, 0] - x[:, 2] + 0.1 * x[:, 1]
    groups = np.array([0, 1, 0, 1, 0, 1])
    model = {
        "model": {"class": "n4m.GroupSparsePLS", "params": {"n_components": 2, "keep_groups": [1, 1]}},
        "fit_inputs": {"feature_groups": {"features": {f"x{i}": int(group) for i, group in enumerate(groups)}}},
    }
    result = run([{"class": "n4m.SNV"}, KFold(3), model], (x, y))
    scaled = roles.SNV().fit(x).transform(x)

    def expected(groups):
        return roles.GroupSparsePLS(n_components=2, keep_groups=(1, 1)).fit(scaled, y, feature_groups=groups).predict(scaled).ravel()

    assert not np.allclose(expected(groups), expected(np.sort(groups)), atol=1e-3)
    for trained in (result, result.export(tmp_path / "model.n4a")):
        np.testing.assert_allclose(nirs4all.predict(trained, x).y_pred, expected(groups), rtol=1e-10)
    with pytest.raises(ValueError, match="`n4m.PLSX` is no name of an operator of Methods"):
        run([{"model": {"class": "n4m.PLSX"}}], (x, y))
