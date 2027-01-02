"""A width-changing transform invalidates wavelengths before optional selectors.

Full-precision reference scores were measured with released SDK 1.10.0 on
the same seeded recipes and train/test partitions on both transports.
"""

from __future__ import annotations

import numpy as np
import pytest
from n4m import roles
from n4m.roles import ResampleTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_predict

import nirs4all
from nirs4all.data import SpectroDataset


@pytest.mark.parity
@pytest.mark.parametrize("action", ["extend", "add", "replace"])
@pytest.mark.parametrize("unit", ["nm", "cm-1"])
def test_feature_augmentation_resampler_receives_axis_and_replays(
    tmp_path, action: str, unit: str,
) -> None:
    """The model reads the source columns beside the resampled ones, except with `replace`. `axis_unit` is the unit of the new wavelengths."""

    rng = np.random.default_rng(56)
    x = rng.normal(size=(20, 12))
    y = x[:, 2] - x[:, 5]
    wavelengths = np.linspace(1000, 1200, 12)
    targets = np.linspace(1010, 1190, 12)

    def dataset() -> SpectroDataset:
        samples = SpectroDataset("feature_augmentation_resampler")
        headers = 1e7 / wavelengths if unit == "nm" else wavelengths
        samples.add_samples(x[:16], {"partition": "train"}, wavelengths=[str(value) for value in headers], unit=unit)
        samples.add_samples(x[16:], {"partition": "test"})
        samples.add_targets(y)
        return samples

    pipeline = [
        {"feature_augmentation": [roles.Resampler(target_wavelengths=targets, axis_unit="cm-1")], "action": action},
        KFold(2),
        {"model": Ridge()},
    ]
    resampled = np.array([np.interp(targets, wavelengths, row) for row in x])
    views = resampled if action == "replace" else np.hstack([x, resampled])
    held_out = cross_val_predict(Ridge(), views[:16], y[:16], cv=KFold(2))
    tested = Ridge().fit(views[:16], y[:16]).predict(views[16:])
    native = nirs4all.run(pipeline, dataset(), workspace_path=tmp_path / "run", save_artifacts=False, verbose=0)
    assert native.best.score() == pytest.approx(root_mean_squared_error(y[:16], held_out), abs=1e-8)
    assert native.best.score("test.rmse") == pytest.approx(root_mean_squared_error(y[16:], tested), abs=1e-8)
    archive = native.export(tmp_path / f"feature_augmentation_resampler_{action}.n4a")
    assert np.asarray(nirs4all.predict(archive, x[16:]).predicted).shape == (4,)
    native.close()


@pytest.mark.parity
@pytest.mark.parametrize("width_step", ["crop", "resample"])
@pytest.mark.parametrize("selector", ["cars", "mcuve"])
def test_width_change_before_optional_selector_uses_legacy_index_axis(
    tmp_path, width_step: str, selector: str,
) -> None:
    """Both mechanisms keep the legacy-successful fit and fitted replay."""

    x = np.random.default_rng(2).normal(size=(18, 12))
    y = x[:, 2] - x[:, 5]
    headers = [str(value) for value in np.linspace(1000, 1200, 12)]

    def dataset() -> SpectroDataset:
        samples = SpectroDataset("changed_feature_axis")
        samples.add_samples(x[:14], {"partition": "train"}, wavelengths=headers, unit="cm-1")
        samples.add_samples(x[14:], {"partition": "test"})
        samples.add_targets(y)
        return samples

    width_transform = roles.CropTransformer(start=2, end=10) if width_step == "crop" else ResampleTransformer(num_samples=8)
    selection = (roles.CARS(n_components=2, n_runs=10, seed=42, fit_samples_ratio=0.8, n_variables_ratio_end=0.1) if selector == "cars"
                 else roles.UVE(n_components=2, n_runs=20, noise_seed=42, resampling="monte_carlo", ratio=0.8, threshold_percentile=99, min_features=2))
    pipeline = [width_transform, selection, KFold(2), {"model": Ridge()}]
    historical_rmse = {
        ("cars", "crop"): 0.1060795141986859,
        ("cars", "resample"): 0.7781346577117784,
        ("mcuve", "crop"): 0.14055984365142188,
        ("mcuve", "resample"): 1.4684249842975559,
    }[selector, width_step]
    native = nirs4all.run(pipeline, dataset(), workspace_path=tmp_path / "run", save_artifacts=False, verbose=0)
    assert np.isfinite(native.best.score())
    assert native.best.score("test.rmse") == pytest.approx(historical_rmse, abs=1e-5)
    archive = native.export(tmp_path / f"{width_step}_{selector}.n4a")
    assert np.asarray(nirs4all.predict(archive, x[14:]).predicted).shape == (4,)
    native.close()


@pytest.mark.parity
def test_resampler_crop_range_keeps_target_grid_for_legacy_and_dag(
    tmp_path,
) -> None:
    """The input crop precedes interpolation and never crops output columns."""
    rng = np.random.default_rng(54)
    x = rng.normal(size=(18, 12))
    y = x[:, 2] - x[:, 5]
    wavelengths = np.linspace(1000, 1200, 12)
    targets = np.linspace(1060, 1140, 12)

    def dataset() -> SpectroDataset:
        samples = SpectroDataset("cropped_resampler")
        samples.add_samples(x[:14], {"partition": "train"}, wavelengths=[str(value) for value in wavelengths], unit="cm-1")
        samples.add_samples(x[14:], {"partition": "test"})
        samples.add_targets(y)
        return samples

    operator = roles.Resampler(target_wavelengths=targets, use_crop=True, crop_min=1040, crop_max=1160)
    direct = roles.Resampler(target_wavelengths=targets, use_crop=True, crop_min=1040, crop_max=1160).fit(x[:14], axis=wavelengths)
    assert direct.transform(x).shape == (18, len(targets))
    pipeline = [operator, KFold(2), {"model": Ridge()}]
    historical_cv, historical_rmse = 0.9102532331015843, 2.1673985736703894
    native = nirs4all.run(pipeline, dataset(), workspace_path=tmp_path / "run", save_artifacts=False, verbose=0)
    assert native.best.score() == pytest.approx(historical_cv, abs=1e-5)
    assert native.best.score("test.rmse") == pytest.approx(historical_rmse, abs=1e-5)
    archive = native.export(tmp_path / "cropped_resampler.n4a")
    assert np.asarray(nirs4all.predict(archive, x[14:]).predicted).shape == (4,)
    native.close()


@pytest.mark.parity
def test_each_source_drops_invalidated_wavelengths_independently(tmp_path) -> None:
    """A mixed source-width crop keeps each selector's own index space."""
    rng = np.random.default_rng(53)
    left = rng.normal(size=(18, 20))
    right = rng.normal(size=(18, 16))
    y = left[:, 2] + right[:, 4]
    headers = [
        [str(value) for value in np.linspace(1000, 1200, 20)],
        [str(value) for value in np.linspace(800, 1500, 16)],
    ]

    def dataset() -> SpectroDataset:
        samples = SpectroDataset("multi_source_changed_axis")
        samples.add_samples([left[:14], right[:14]], {"partition": "train"}, wavelengths=headers, unit=["cm-1", "cm-1"])
        samples.add_samples([left[14:], right[14:]], {"partition": "test"})
        samples.add_targets(y)
        return samples

    pipeline = [roles.CropTransformer(start=2, end=14), roles.CARS(n_components=2, n_runs=10, seed=42, fit_samples_ratio=0.8, n_variables_ratio_end=0.1), KFold(2), {"model": Ridge()}]
    historical_rmse = 0.3015077659862509
    native = nirs4all.run(pipeline, dataset(), workspace_path=tmp_path / "run", save_artifacts=False, verbose=0)
    assert native.best.score("test.rmse") == pytest.approx(historical_rmse, abs=1e-5)
    archive = native.export(tmp_path / "multisource.n4a")
    assert np.asarray(nirs4all.predict(archive, {"X": [left[14:], right[14:]]}).predicted).shape == (4,)
    native.close()
