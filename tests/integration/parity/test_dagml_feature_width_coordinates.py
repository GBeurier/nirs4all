"""A width-changing transform invalidates wavelengths before optional selectors."""

from __future__ import annotations

import numpy as np
import pytest
from n4m import roles
from n4m.roles import ResampleTransformer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data import SpectroDataset
from tests import _legacy_oracle

from ._dagml_cli import dagml_cli_path


@pytest.mark.parity
@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
def test_resampler_before_sample_augmentation_replays_with_source_axis(
    tmp_path, monkeypatch: pytest.MonkeyPatch, mechanism: str,
) -> None:
    """The pre-augmentation replay fits Resampler on the source grid, including export."""
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1" if mechanism == "in_process" else "0")
    if mechanism == "subprocess":
        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))

    rng = np.random.default_rng(56)
    x = rng.normal(size=(20, 12))
    y = x[:, 2] - x[:, 5]

    def dataset() -> SpectroDataset:
        samples = SpectroDataset("resampler_before_augmentation")
        samples.add_samples(x[:16], {"partition": "train"}, headers=[str(value) for value in np.linspace(1000, 1200, 12)], header_unit="cm-1")
        samples.add_samples(x[16:], {"partition": "test"})
        samples.add_targets(y)
        return samples

    pipeline = [
        roles.Resampler(target_wavelengths=np.linspace(1010, 1190, 12)),
        {"sample_augmentation": {"transformers": [roles.GaussianNoise(sigma=0.01)], "count": 1, "selection": "all", "random_state": 42}},
        KFold(2),
        {"model": Ridge()},
    ]
    legacy = _legacy_oracle.run(pipeline, dataset(), engine="legacy", workspace_path=tmp_path / "legacy", save_artifacts=False, verbose=0)
    native = nirs4all.run(pipeline, dataset(), engine="dag-ml", workspace_path=tmp_path / mechanism, save_artifacts=False, verbose=0)
    assert native.cv_best_score == pytest.approx(legacy.cv_best_score, abs=1e-5)
    assert native.best_rmse == pytest.approx(legacy.best_rmse, abs=1e-5)
    archive = native.export(tmp_path / f"resampler_before_augmentation_{mechanism}.n4a")
    assert np.asarray(nirs4all.predict(archive, x[16:]).y_pred).shape == (4,)
    legacy.close()
    native.close()


@pytest.mark.parity
@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
@pytest.mark.parametrize("action", ["extend", "add", "replace"])
@pytest.mark.parametrize("unit", ["nm", "cm-1"])
def test_feature_augmentation_resampler_receives_axis_and_replays(
    tmp_path, monkeypatch: pytest.MonkeyPatch, mechanism: str, action: str, unit: str,
) -> None:
    """A configured Resampler inside feature augmentation uses the source grid in both engines."""
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1" if mechanism == "in_process" else "0")
    if mechanism == "subprocess":
        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))

    rng = np.random.default_rng(56)
    x = rng.normal(size=(20, 12))
    y = x[:, 2] - x[:, 5]
    wavelengths = np.linspace(1000, 1200, 12)
    targets = np.linspace(1010, 1190, 12)

    def dataset() -> SpectroDataset:
        samples = SpectroDataset("feature_augmentation_resampler")
        headers = 1e7 / wavelengths if unit == "nm" else wavelengths
        samples.add_samples(x[:16], {"partition": "train"}, headers=[str(value) for value in headers], header_unit=unit)
        samples.add_samples(x[16:], {"partition": "test"})
        samples.add_targets(y)
        return samples

    pipeline = [
        {"feature_augmentation": [roles.Resampler(target_wavelengths=targets)], "action": action},
        KFold(2),
        {"model": Ridge()},
    ]
    legacy = _legacy_oracle.run(pipeline, dataset(), engine="legacy", workspace_path=tmp_path / "legacy", save_artifacts=False, verbose=0)
    native = nirs4all.run(pipeline, dataset(), engine="dag-ml", workspace_path=tmp_path / mechanism, save_artifacts=False, verbose=0)
    assert native.cv_best_score == pytest.approx(legacy.cv_best_score, abs=1e-5)
    assert native.best_rmse == pytest.approx(legacy.best_rmse, abs=1e-5)
    archive = native.export(tmp_path / f"feature_augmentation_resampler_{action}_{mechanism}.n4a")
    assert np.asarray(nirs4all.predict(archive, x[16:]).y_pred).shape == (4,)
    legacy.close()
    native.close()


@pytest.mark.parity
@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
@pytest.mark.parametrize("width_step", ["crop", "resample"])
@pytest.mark.parametrize("selector", ["cars", "mcuve"])
def test_width_change_before_optional_selector_uses_legacy_index_axis(
    tmp_path, monkeypatch: pytest.MonkeyPatch, mechanism: str, width_step: str, selector: str,
) -> None:
    """Both mechanisms keep the legacy-successful fit and fitted replay."""
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1" if mechanism == "in_process" else "0")
    if mechanism == "subprocess":
        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))

    x = np.random.default_rng(2).normal(size=(18, 12))
    y = x[:, 2] - x[:, 5]
    headers = [str(value) for value in np.linspace(1000, 1200, 12)]

    def dataset() -> SpectroDataset:
        samples = SpectroDataset("changed_feature_axis")
        samples.add_samples(x[:14], {"partition": "train"}, headers=headers, header_unit="cm-1")
        samples.add_samples(x[14:], {"partition": "test"})
        samples.add_targets(y)
        return samples

    width_transform = roles.CropTransformer(start=2, end=10) if width_step == "crop" else ResampleTransformer(num_samples=8)
    selection = (roles.CARS(n_components=2, n_runs=10, seed=42, fit_samples_ratio=0.8, n_variables_ratio_end=0.1) if selector == "cars"
                 else roles.UVE(n_components=2, n_runs=20, noise_seed=42, resampling="monte_carlo", ratio=0.8, threshold_percentile=99, min_features=2))
    pipeline = [width_transform, selection, KFold(2), {"model": Ridge()}]
    legacy = _legacy_oracle.run(pipeline, dataset(), engine="legacy", workspace_path=tmp_path / "legacy", save_artifacts=False, verbose=0)
    native = nirs4all.run(pipeline, dataset(), engine="dag-ml", workspace_path=tmp_path / mechanism, save_artifacts=False, verbose=0)
    assert np.isfinite(native.cv_best_score)
    assert native.best_rmse == pytest.approx(legacy.best_rmse, abs=1e-5)
    archive = native.export(tmp_path / f"{width_step}_{selector}_{mechanism}.n4a")
    assert np.asarray(nirs4all.predict(archive, x[14:]).y_pred).shape == (4,)
    legacy.close()
    native.close()


@pytest.mark.parity
@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
def test_resampler_crop_range_keeps_target_grid_for_legacy_and_dag(
    tmp_path, monkeypatch: pytest.MonkeyPatch, mechanism: str,
) -> None:
    """The input crop precedes interpolation and never crops output columns."""
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1" if mechanism == "in_process" else "0")
    if mechanism == "subprocess":
        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    rng = np.random.default_rng(54)
    x = rng.normal(size=(18, 12))
    y = x[:, 2] - x[:, 5]
    wavelengths = np.linspace(1000, 1200, 12)
    targets = np.linspace(1060, 1140, 12)

    def dataset() -> SpectroDataset:
        samples = SpectroDataset("cropped_resampler")
        samples.add_samples(x[:14], {"partition": "train"}, headers=[str(value) for value in wavelengths], header_unit="cm-1")
        samples.add_samples(x[14:], {"partition": "test"})
        samples.add_targets(y)
        return samples

    operator = roles.Resampler(target_wavelengths=targets, use_crop=True, crop_min=1040, crop_max=1160)
    direct = roles.Resampler(target_wavelengths=targets, use_crop=True, crop_min=1040, crop_max=1160).fit(x[:14], axis=wavelengths)
    assert direct.transform(x).shape == (18, len(targets))
    pipeline = [operator, KFold(2), {"model": Ridge()}]
    legacy = _legacy_oracle.run(pipeline, dataset(), engine="legacy", workspace_path=tmp_path / "legacy", save_artifacts=False, verbose=0)
    native = nirs4all.run(pipeline, dataset(), engine="dag-ml", workspace_path=tmp_path / mechanism, save_artifacts=False, verbose=0)
    assert native.cv_best_score == pytest.approx(legacy.cv_best_score, abs=1e-5)
    assert native.best_rmse == pytest.approx(legacy.best_rmse, abs=1e-5)
    archive = native.export(tmp_path / f"cropped_resampler_{mechanism}.n4a")
    assert np.asarray(nirs4all.predict(archive, x[14:]).y_pred).shape == (4,)
    legacy.close()
    native.close()


@pytest.mark.parity
@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
def test_each_source_drops_invalidated_wavelengths_independently(tmp_path, monkeypatch: pytest.MonkeyPatch, mechanism: str) -> None:
    """A mixed source-width crop keeps each selector's own index space."""
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1" if mechanism == "in_process" else "0")
    if mechanism == "subprocess":
        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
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
        samples.add_samples([left[:14], right[:14]], {"partition": "train"}, headers=headers, header_unit=["cm-1", "cm-1"])
        samples.add_samples([left[14:], right[14:]], {"partition": "test"})
        samples.add_targets(y)
        return samples

    pipeline = [roles.CropTransformer(start=2, end=14), roles.CARS(n_components=2, n_runs=10, seed=42, fit_samples_ratio=0.8, n_variables_ratio_end=0.1), KFold(2), {"model": Ridge()}]
    legacy = _legacy_oracle.run(pipeline, dataset(), engine="legacy", workspace_path=tmp_path / "legacy", save_artifacts=False, verbose=0)
    native = nirs4all.run(pipeline, dataset(), engine="dag-ml", workspace_path=tmp_path / mechanism, save_artifacts=False, verbose=0)
    assert native.best_rmse == pytest.approx(legacy.best_rmse, abs=1e-5)
    archive = native.export(tmp_path / f"multisource_{mechanism}.n4a")
    assert np.asarray(nirs4all.predict(archive, np.hstack([left[14:], right[14:]])).y_pred).shape == (4,)
    legacy.close()
    native.close()
