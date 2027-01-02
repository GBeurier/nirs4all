"""Source-local feature coordinates reach wavelength-aware operators through DAG-ML.

Full-precision reference scores were measured with released SDK 1.10.0 on
the same seeded recipes and train/test partitions on both transports.
"""

import numpy as np
import pytest
from n4m import roles
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data import SpectroDataset
from tests._core_reads import lines

pytestmark = pytest.mark.parity

# Captured baseline linear interpolation, converted-axis and explicit linear cases agree.
_LINEAR_REFERENCE = (3.3821024160460476, 1.209796885159519)


def _dataset() -> tuple[SpectroDataset, np.ndarray]:
    x = np.random.default_rng(3).normal(size=(18, 12))
    y = 2 * x[:, 1] - x[:, 5] + 0.1 * x[:, 8]
    headers = [str(value) for value in np.linspace(1000, 1200, 12)]
    dataset = SpectroDataset("wavelength_oracle")
    dataset.add_samples(x[:14], {"partition": "train"}, wavelengths=headers, unit="cm-1")
    dataset.add_samples(x[14:], {"partition": "test"}, wavelengths=headers, unit="cm-1")
    dataset.add_targets(y)
    return dataset, x[14:]


def test_resampler_matches_legacy_and_archive(tmp_path):
    dataset, held_out = _dataset()
    pipeline = [
        roles.Resampler(target_wavelengths=np.linspace(1010, 1190, 8)),
        KFold(2),
        {"model": Ridge()},
    ]
    historical_cv, historical_rmse = _LINEAR_REFERENCE
    native = nirs4all.run(pipeline, dataset, save_artifacts=False, verbose=0)
    assert historical_cv == pytest.approx(3.382102416, abs=1e-6)
    assert historical_rmse == pytest.approx(1.209796885, abs=1e-6)
    assert native.best.score() == pytest.approx(historical_cv, abs=1e-6)
    assert native.best.score("test.rmse") == pytest.approx(historical_rmse, abs=1e-6)
    archive = native.export(tmp_path / "resampler.n4a")
    replay = nirs4all.predict(archive, held_out)
    assert np.asarray(replay.predicted).shape == (4,)
    assert np.isfinite(replay.predicted).all()


def test_resampler_keeps_distinct_source_axes(tmp_path):
    rng = np.random.default_rng(23)
    first = rng.normal(size=(18, 12))
    second = rng.normal(size=(18, 9))
    y = 2 * first[:, 1] - first[:, 5] + 0.5 * second[:, 3]
    headers = [
        [str(value) for value in np.linspace(1000, 1200, 12)],
        [str(value) for value in np.linspace(800, 1600, 9)],
    ]
    dataset = SpectroDataset("source_wavelength_oracle")
    dataset.add_samples([first[:14], second[:14]], {"partition": "train"}, wavelengths=headers, unit=["cm-1", "cm-1"])
    dataset.add_samples([first[14:], second[14:]], {"partition": "test"}, wavelengths=headers, unit=["cm-1", "cm-1"])
    dataset.add_targets(y)
    pipeline = [
        roles.Resampler(target_wavelengths=[np.linspace(1010, 1190, 8), np.linspace(850, 1550, 7)]),
        KFold(2),
        {"model": Ridge()},
    ]
    historical_cv, historical_rmse = 3.14601469885514, 1.4957199227243372
    native = nirs4all.run(pipeline, dataset, save_artifacts=False, verbose=0)
    assert native.best.score() == pytest.approx(historical_cv, abs=1e-6)
    assert native.best.score("test.rmse") == pytest.approx(historical_rmse, abs=1e-6)
    archive = native.export(tmp_path / "source_resampler.n4a")
    (final,) = lines(native, partition="test", fold="refit")
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, dataset).predicted)[-4:], np.ravel(final["predicted"]), rtol=1e-9)


@pytest.mark.parametrize("resampled", ["nm", "cm-1"])
def test_one_source_is_resampled_on_its_own_axis(tmp_path, resampled):
    """Each second band stays as it was, and the other source keeps its bands and its values."""
    rng, axes = np.random.default_rng(4), {"nm": np.linspace(1000, 1800, 9), "cm-1": np.linspace(4000, 6000, 5)}
    blocks = {unit: rng.normal(size=(18, len(axis))) for unit, axis in axes.items()}
    y = blocks["nm"][:, 2] - 2 * blocks["cm-1"][:, 1]
    dataset = SpectroDataset("two_axes")
    dataset.add_samples(list(blocks.values()), {"partition": "train"}, wavelengths=[[str(value) for value in axis] for axis in axes.values()], unit=list(axes))
    dataset.add_targets(y)
    steps = {f"source_{number}": [roles.Resampler(target_wavelengths=axis[::2])] if unit == resampled else [] for number, (unit, axis) in enumerate(axes.items())}
    kept = np.hstack([block[:, ::2] if unit == resampled else block for unit, block in blocks.items()])
    with nirs4all.run([{"branch": {"by_source": True, "steps": steps}}, {"merge": {"sources": "concat"}}, KFold(2), Ridge()], dataset) as result:
        archive = result.export(tmp_path / "resampled.n4a")
        for number, (train, held) in enumerate(KFold(2).split(kept)):
            row, = lines(result, fold=f"fold{number}", partition="cv")
            np.testing.assert_allclose(np.ravel(row["predicted"])[np.argsort(row["positions"])], Ridge().fit(kept[train], y[train]).predict(kept[held]), atol=1e-9)
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, dataset).predicted), Ridge().fit(kept, y).predict(kept), atol=1e-9)


def test_chained_resamplers_match_legacy(tmp_path):
    dataset, held_out = _dataset()
    pipeline = [
        roles.Resampler(target_wavelengths=np.linspace(1010, 1190, 8)),
        roles.Resampler(target_wavelengths=np.linspace(1020, 1180, 6)),
        KFold(2),
        {"model": Ridge()},
    ]
    historical_cv, historical_rmse = 3.0548395377565134, 1.6177539662616267
    native = nirs4all.run(pipeline, dataset, save_artifacts=False, verbose=0)
    assert native.best.score() == pytest.approx(historical_cv, abs=1e-6)
    assert native.best.score("test.rmse") == pytest.approx(historical_rmse, abs=1e-6)
    archive = native.export(tmp_path / "chained_resamplers.n4a")
    assert np.asarray(nirs4all.predict(archive, held_out).predicted).shape == (4,)


def test_resampler_converts_nm_headers_like_legacy(tmp_path):
    x = np.random.default_rng(3).normal(size=(18, 12))
    y = 2 * x[:, 1] - x[:, 5] + 0.1 * x[:, 8]
    headers = [str(10_000_000 / value) for value in np.linspace(1000, 1200, 12)]
    dataset = SpectroDataset("nm_wavelength_oracle")
    dataset.add_samples(x[:14], {"partition": "train"}, wavelengths=headers, unit="nm")
    dataset.add_samples(x[14:], {"partition": "test"}, wavelengths=headers, unit="nm")
    dataset.add_targets(y)
    pipeline = [roles.Resampler(axis_unit="cm-1", target_wavelengths=np.linspace(1010, 1190, 8)), KFold(2), {"model": Ridge()}]
    historical_cv, historical_rmse = _LINEAR_REFERENCE
    native = nirs4all.run(pipeline, dataset, save_artifacts=False, verbose=0)
    assert native.best.score() == pytest.approx(historical_cv, abs=1e-6)
    assert native.best.score("test.rmse") == pytest.approx(historical_rmse, abs=1e-6)
    archive = native.export(tmp_path / "nm_resampler.n4a")
    replay = nirs4all.predict(archive, x[14:])
    assert np.asarray(replay.predicted).shape == (4,)
    assert np.isfinite(replay.predicted).all()


@pytest.mark.parametrize("method", ["nearest", "cubic", "quadratic", "linear", "zero"])
def test_resampler_interpolation_methods_match_legacy_and_replay(tmp_path, method):
    dataset, held_out = _dataset()
    pipeline = [
        roles.Resampler(target_wavelengths=np.linspace(1010, 1190, 8), method=method),
        KFold(2),
        {"model": Ridge()},
    ]
    historical_cv, historical_rmse = {
        "nearest": (1.5292101137535763, 0.27586802233266394),
        "cubic": (1.649608756410093, 0.7158840510157695),
        "quadratic": (2.1430590080364724, 0.6123819500181676),
        "linear": _LINEAR_REFERENCE,
        "zero": (2.1380674579351786, 0.9394342178694469),
    }[method]
    native = nirs4all.run(pipeline, dataset, save_artifacts=False, verbose=0)
    assert native.best.score() == pytest.approx(historical_cv, abs=1e-6)
    assert native.best.score("test.rmse") == pytest.approx(historical_rmse, abs=1e-6)
    replay = nirs4all.predict(native.export(tmp_path / f"resampler_{method}.n4a"), held_out)
    assert np.asarray(replay.predicted).shape == (4,)
    assert np.isfinite(replay.predicted).all()


def test_resampler_outside_fill_matches_legacy(tmp_path):
    dataset, held_out = _dataset()
    pipeline = [
        roles.Resampler(target_wavelengths=np.linspace(990, 1210, 8), fill_value=-7.0),
        KFold(2),
        {"model": Ridge()},
    ]
    historical_cv, historical_rmse = 1.0252501182565386, 0.6913608816316096
    native = nirs4all.run(pipeline, dataset, save_artifacts=False, verbose=0)
    assert native.best.score() == pytest.approx(historical_cv, abs=1e-6)
    assert native.best.score("test.rmse") == pytest.approx(historical_rmse, abs=1e-6)
    replay = nirs4all.predict(native.export(tmp_path / "resampler_fill_value.n4a"), held_out)
    assert np.asarray(replay.predicted).shape == (4,)
    assert np.isfinite(replay.predicted).all()
