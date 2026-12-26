"""Verify the SDK's distance geometry and fold-local training on the regression corpus."""

from pathlib import Path

import numpy as np
import pytest
from n4m import roles
from n4m.model_selection.splitters import KennardStone
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all import RunResult
from nirs4all.data import DatasetConfigs

from ._datasets import dataset_path

pytestmark = pytest.mark.parity


@pytest.mark.parametrize("snv_first", [True, False], ids=["normalized-distance", "raw-distance"])
def test_kennard_stone_respects_snv_position(tmp_path: Path, snv_first: bool) -> None:
    """The same model trains on SNV spectra in both orders, with different calibration IDs."""
    config = DatasetConfigs(dataset_path("regression"))
    data = config.get_dataset_at(0)
    pool = {"partition": "train"}
    ids = np.asarray(data.index_column("sample", pool))
    x = data.x(pool, layout="2d")
    y = data.y(pool).ravel()

    # Direct Methods and sklearn calls, independent of the SDK's FoldSet builder.
    normalized = roles.SNV().fit_transform(x)
    ((train, valid),) = roles.KennardStone(test_size=0.3).split(normalized if snv_first else x)
    reference = PLSRegression(n_components=10).fit(normalized[train], y[train])
    expected = reference.predict(normalized[valid]).ravel()
    rmse = np.sqrt(np.mean((expected - y[valid]) ** 2))
    assert rmse == pytest.approx(14.7353206705 if snv_first else 18.4273024250, abs=1e-6)

    snv = roles.SNV()
    splitter = roles.KennardStone(test_size=0.3)
    prefix = [snv, splitter] if snv_first else [splitter, snv]
    result = nirs4all.run(
        [*prefix, {"model": PLSRegression(n_components=10)}], config,
        workspace_path=tmp_path, save_artifacts=False, save_charts=False, verbose=0,
    )
    assert isinstance(result, RunResult)
    training, = [row for row in result.predictions.filter_predictions(partition="train") if row["fold_id"] == "fold0"]
    validation, = result.predictions.filter_predictions(partition="val", fold_id="fold0")
    np.testing.assert_array_equal(np.sort(training["sample_indices"]), np.sort(ids[train]))
    order = [list(ids[valid]).index(row) for row in validation["sample_indices"]]
    assert sorted(order) == list(range(len(valid)))
    np.testing.assert_array_equal(validation["y_true"], y[valid][order])
    np.testing.assert_allclose(validation["y_pred"], expected[order], atol=1e-5, rtol=0)
    assert result.cv_best_score == pytest.approx(rmse, abs=1e-6)


def test_kennard_stone_scaler_is_discarded_before_training(tmp_path: Path) -> None:
    """Partition on standardized calibration X, then learn the model scaler on train alone."""
    config = DatasetConfigs(dataset_path("regression"))
    data = config.get_dataset_at(0)
    pool = {"partition": "train"}
    ids = np.asarray(data.index_column("sample", pool))
    x = np.asarray(data.x(pool, layout="2d"))
    y = data.y(pool).ravel()
    geometry = StandardScaler().fit_transform(x)
    train, valid = KennardStone(test_size=0.3).split(geometry)
    _, raw_valid = KennardStone(test_size=0.3).split(x)
    assert set(raw_valid) != set(valid)
    model = make_pipeline(StandardScaler(), Ridge(alpha=1500.0))
    expected = model.fit(x[train], y[train]).predict(x[valid])
    leaked = Ridge(alpha=1500.0).fit(geometry[train], y[train]).predict(geometry[valid])
    assert np.max(np.abs(leaked - expected)) > 0.1

    scaler = StandardScaler()
    result = nirs4all.run(
        [scaler, roles.KennardStone(test_size=0.3), {"model": Ridge(alpha=1500.0)}], config,
        workspace_path=tmp_path, save_artifacts=False, save_charts=False, verbose=0,
    )
    assert not hasattr(scaler, "mean_")
    assert isinstance(result, RunResult)
    training, = [row for row in result.predictions.filter_predictions(partition="train") if row["fold_id"] == "fold0"]
    validation, = result.predictions.filter_predictions(partition="val", fold_id="fold0")
    np.testing.assert_array_equal(np.sort(training["sample_indices"]), np.sort(ids[train]))
    order = np.argsort(ids[valid])
    np.testing.assert_array_equal(validation["sample_indices"], ids[valid][order])
    np.testing.assert_allclose(validation["y_pred"], expected[order], atol=1e-5, rtol=0)


@pytest.mark.parametrize("before", [False, True])
def test_pca_split_geometry_preserves_fold_local_components(tmp_path: Path, before: bool) -> None:
    rng = np.random.default_rng(2026)
    x = rng.normal(size=(64, 21)).astype(np.float32)
    y = (x @ rng.normal(size=21)).astype(np.float32)
    pca = PCA(n_components=4, svd_solver="full")
    ks = roles.KennardStone(test_size=0.25)
    coordinates = PCA(n_components=4, svd_solver="full").fit_transform(x)
    ((train, validation),) = ks.split(coordinates if before else x)
    expected = make_pipeline(PCA(n_components=4, svd_solver="full"), Ridge()).fit(x[train], y[train]).predict(x[validation])
    leaked = Ridge().fit(coordinates[train], y[train]).predict(coordinates[validation])
    assert np.max(np.abs(leaked - expected)) > 0.1
    prefix = [pca, ks] if before else [ks, pca]
    result = nirs4all.run([*prefix, Ridge()], (x, y), workspace_path=tmp_path, save_artifacts=False, save_charts=False, verbose=0)
    assert not hasattr(pca, "components_")
    row, = result.predictions.filter_predictions(partition="val", fold_id="fold0")
    np.testing.assert_array_equal(row["sample_indices"], validation)
    np.testing.assert_allclose(row["y_pred"], expected, atol=1e-5, rtol=0)


@pytest.mark.parametrize("order", ["split-first", "snv-first", "scaler-first", "split-last"])
def test_split_design_excludes_augmentation_children_without_moving_preprocessing(tmp_path: Path, order: str) -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(50, 12)).astype(np.float32)
    y = (x[:, 1] + x[:, 2]).astype(np.float32)
    x[40:] *= 100
    ks = roles.KennardStone(test_size=0.25)
    snv = roles.SNV()
    scaler = StandardScaler()
    augment = {"sample_augmentation": {"transformers": [roles.GaussianNoise(sigma=0.01)], "count": 1, "selection": "all", "random_state": 42}}
    prefix, coordinates = {
        "split-first": ([ks, snv, augment], x[:40]),
        "snv-first": ([snv, ks, augment], roles.SNV().fit_transform(x[:40])),
        "scaler-first": ([scaler, ks, augment], StandardScaler().fit_transform(x[:40])),
        "split-last": ([scaler, augment, ks], StandardScaler().fit_transform(x[:40])),
    }[order]
    ((train, validation),) = ks.split(coordinates)
    result = nirs4all.run(
        [*prefix, Ridge()], (x, y, {"train": 40}), workspace_path=tmp_path, save_artifacts=False, save_charts=False, verbose=0,
    )
    row, = result.predictions.filter_predictions(partition="val", fold_id="fold0")
    np.testing.assert_array_equal(row["sample_indices"], validation)
    heldout = result.predictions.filter_predictions(partition="test")
    assert heldout
    for row in heldout:
        np.testing.assert_array_equal(row["sample_indices"], np.arange(40, 50))


def test_train_only_repetition_design_uses_exact_preceding_transforms(tmp_path: Path) -> None:
    """Changing the design matrix changes membership, never the fit population."""
    from nirs4all.data import SpectroDataset

    rng = np.random.default_rng(413)
    unit = np.tile(np.arange(16), 2)
    x = ((rng.normal(size=(16, 9))[unit] + 0.1 * rng.normal(size=(32, 9))) * np.geomspace(1, 60, 9)).astype(np.float32)
    y = (rng.normal(size=16)[unit] * 4).astype(np.float32)
    dataset = SpectroDataset("interleaved")
    dataset.add_samples(x, {"partition": "train"})
    dataset.add_targets(y)
    dataset.add_metadata(((7 * unit + 2) % 23)[:, None], headers=["specimen"])
    dataset.set_task_type("regression")
    dataset.set_repetition("specimen")

    scaled = StandardScaler().fit_transform(x)
    projected = PCA(n_components=3, svd_solver="full").fit_transform(scaled)
    memberships: set[frozenset[int]] = set()
    for position, design in enumerate((x, scaled, projected)):
        means = (design[:16] + design[16:]) / 2
        (_, held), = roles.KennardStone(test_size=0.25).split(means)
        memberships.add(frozenset(held))
        pipeline = [StandardScaler(), PCA(n_components=3, svd_solver="full"), Ridge(alpha=4.0)]
        pipeline.insert(position, roles.KennardStone(test_size=0.25))
        result = nirs4all.run(pipeline, dataset, workspace_path=tmp_path / str(position), save_charts=False, verbose=0)
        assert isinstance(result, RunResult)
        with result:
            training, = result.predictions.filter_predictions(partition="train", fold_id="fold0")
            validation, = result.predictions.filter_predictions(partition="val", fold_id="fold0")
            train, valid = np.asarray(training["sample_indices"]), np.asarray(validation["sample_indices"])
            np.testing.assert_array_equal(np.sort(valid), np.flatnonzero(np.isin(unit, held)))
            np.testing.assert_array_equal(np.sort(train), np.flatnonzero(~np.isin(unit, held)))
            model = make_pipeline(StandardScaler(), PCA(n_components=3, svd_solver="full"), Ridge(alpha=4.0))
            expected = model.fit(x[train], y[train]).predict(x[valid])
            np.testing.assert_allclose(np.ravel(validation["y_pred"]), expected, rtol=0, atol=1e-5)
    assert len(memberships) == 3


def test_choices_before_a_distance_splitter_with_several_models(tmp_path: Path) -> None:
    """Each choice gives its own distances and folds, so each one is a recipe, with every model."""
    rng = np.random.default_rng(0)
    x = 5 + rng.normal(size=(45, 20)).cumsum(1)
    y = x[:, 3] + rng.normal(size=45) / 10
    choices, models = [roles.SNV(), roles.MSC()], [Ridge(), KNeighborsRegressor(3)]
    splitter = roles.SPXYFold(n_splits=3)
    options = {"workspace_path": tmp_path, "save_artifacts": False, "save_charts": False, "verbose": 0}
    with pytest.raises(ValueError, match="write the choice after the split, or one recipe for each choice"):
        nirs4all.run([{"_or_": choices}, splitter, Ridge()], (x, y), **options)
    for choice in choices:
        result = nirs4all.run([choice, splitter, *({"model": model} for model in models)], (x, y), **options)
        rows = [row for row in result.predictions.filter_predictions(partition="val") if row["fold_id"] in ("fold0", "fold1", "fold2")]
        assert len(rows) == 6
        for fold, (train, valid) in enumerate(splitter.split(clone(choice).fit_transform(x), y)):
            for model in models:
                expected = make_pipeline(clone(choice), clone(model)).fit(x[train], y[train]).predict(x[valid])
                same = [
                    row for row in rows
                    if row["fold_id"] == f"fold{fold}" and list(row["sample_indices"]) == list(valid) and np.allclose(np.ravel(row["y_pred"]), expected, atol=1e-5)
                ]
                assert len(same) == 1, (choice, model, fold)
