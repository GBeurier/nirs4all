"""Spectral operators inside public runs, with NumPy and scikit-learn as references."""

from pathlib import Path

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.data import SpectroDataset

AXIS = np.linspace(1000, 2500, 30)
TOLERANCE = {"rtol": 1e-5, "atol": 1e-5}


def _run(pipeline: list, dataset, workspace: Path, **options):
    return nirs4all.run(
        pipeline, dataset, engine="dag-ml", workspace_path=workspace, save_charts=False, verbose=0, **options,
    )


@pytest.mark.parametrize(("operator", "grid"), [
    (roles.Resampler(tgt_min=1000, tgt_step=50, tgt_n=17), 1000 + 50 * np.arange(17)),
    (roles.Resampler(), AXIS),
    (roles.Resampler(target_wavelengths=[1200, 1400, 1600, 1800], use_crop=True, crop_min=1100, crop_max=2000), [1200, 1400, 1600, 1800]),
], ids=["regular_grid", "own_axis", "cropped_targets"])
def test_resampled_spectra_are_interpolated_on_the_declared_axis(tmp_path: Path, operator, grid) -> None:
    rng = np.random.default_rng(55)
    x = rng.normal(size=(30, len(AXIS))).astype(np.float32)
    y = (x[:, 0] + 0.1 * x[:, 2]).astype(float)
    dataset = SpectroDataset("resampling")
    dataset.set_task_type("regression")
    headers = [str(value) for value in AXIS]
    dataset.add_samples(x[:24], {"partition": "train"}, headers=headers, header_unit="cm-1")
    dataset.add_samples(x[24:], {"partition": "test"}, headers=headers, header_unit="cm-1")
    dataset.add_targets(y)
    resampled = np.stack([np.interp(grid, AXIS, spectrum) for spectrum in x])
    with _run([operator, KFold(3), Ridge()], dataset, tmp_path / "workspace") as result:
        for fold, (fit, held) in enumerate(KFold(3).split(x[:24])):
            (row,) = result.predictions.filter_predictions(partition="val", fold_id=str(fold), load_arrays=True)
            ids = np.asarray(row["sample_indices"])
            np.testing.assert_array_equal(np.sort(ids), held)
            expected = Ridge().fit(resampled[fit], y[fit]).predict(resampled[ids])
            np.testing.assert_allclose(np.ravel(row["y_pred"]), expected, **TOLERANCE)
        (final,) = result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)
        assert final["n_features"] == len(grid)
        expected = Ridge().fit(resampled[:24], y[:24]).predict(resampled[24:])
        np.testing.assert_allclose(np.ravel(final["y_pred"]), expected, **TOLERANCE)


def test_generated_regression_data_matches_an_independent_snv_pls(tmp_path: Path) -> None:
    dataset = nirs4all.generate.regression(n_samples=80, random_state=0, target_component=0, engine="dag-ml")
    train = {"partition": "train"}
    x, y = np.asarray(dataset.x(train, layout="2d"), dtype=float), np.ravel(dataset.y(train)).astype(float)
    snv = (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)
    splitter = ShuffleSplit(n_splits=2, random_state=0)
    pipeline = [roles.SNV(), splitter, {"model": roles.PLSRegression(n_components=5)}]
    with _run(pipeline, dataset, tmp_path / "workspace") as result:
        for fold, (fit, held) in enumerate(splitter.split(x)):
            (row,) = result.predictions.filter_predictions(partition="val", fold_id=str(fold), load_arrays=True)
            ids = np.asarray(row["sample_indices"])
            np.testing.assert_array_equal(np.sort(ids), np.sort(held))
            np.testing.assert_allclose(np.ravel(row["y_true"]), y[ids], rtol=1e-12)
            expected = np.ravel(PLSRegression(5).fit(snv[fit], y[fit]).predict(snv[ids]))
            np.testing.assert_allclose(np.ravel(row["y_pred"]), expected, rtol=0, atol=1e-3 * np.std(y))


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_generated_data_runs_through_a_sklearn_recipe(tmp_path: Path, task: str) -> None:
    if task == "regression":
        dataset = nirs4all.generate.regression(n_samples=120, target_component=0, complexity="simple", random_state=42, engine="dag-ml")
        steps = [MinMaxScaler(), PLSRegression(n_components=3)]
    else:
        dataset = nirs4all.generate.classification(n_samples=120, n_classes=2, complexity="simple", random_state=42, engine="dag-ml")
        steps = [StandardScaler(), KNeighborsClassifier(n_neighbors=3)]
    train, test = {"partition": "train"}, {"partition": "test"}
    x, y = np.asarray(dataset.x(train, layout="2d")), np.ravel(dataset.y(train))
    splitter = ShuffleSplit(n_splits=2, test_size=0.2, random_state=42)
    with _run([steps[0], splitter, steps[1]], dataset, tmp_path / "workspace") as result:
        for fold, (fit, held) in enumerate(splitter.split(x)):
            (row,) = result.predictions.filter_predictions(partition="val", fold_id=str(fold), load_arrays=True)
            ids = np.asarray(row["sample_indices"])
            np.testing.assert_array_equal(np.sort(ids), np.sort(held))
            expected = np.ravel(make_pipeline(*steps).fit(x[fit], y[fit]).predict(x[ids]))
            np.testing.assert_allclose(np.ravel(row["y_pred"]), expected, rtol=0, atol=1e-3 * np.std(y))
        held_out = np.asarray(dataset.x(test, layout="2d"))
        if len(held_out):
            (final,) = result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)
            expected = np.ravel(make_pipeline(*steps).fit(x, y).predict(held_out))
            np.testing.assert_allclose(np.ravel(final["y_pred"]), expected, rtol=0, atol=1e-3 * np.std(y))
