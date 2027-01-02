"""The rows and the numbers that each trial of `finetune_params` reads inside a fold."""

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data import SpectroDataset
from tests._core_reads import searches

QUIET = {"verbose": 0, "save_charts": False, "random_state": 0}
SEEN: list[tuple[np.ndarray, np.ndarray]] = []


class Seen(PLSRegression):
    def fit(self, X, y):
        SEEN.append((np.array(X), np.ravel(y)))
        return super().fit(X, y)


def test_the_distances_of_an_inner_split_are_those_of_its_own_rows(tmp_path):
    """Kennard-Stone reads the scaled spectra: the scaler learns again from the rows of each search, without the test rows."""
    rng = np.random.default_rng(413)
    x = rng.normal(size=(49, 8)) * np.arange(1.0, 9.0)
    y = x @ np.arange(1.0, 9.0) + rng.normal(size=49)
    x[40:] *= 30
    splitter = roles.KennardStone(test_size=0.25)
    search = {"approach": "grouped", "sampler": "grid", "n_trials": 2, "eval_mode": "mean", "model_params": {"n_components": [1, 2]}}
    result = nirs4all.run([{"preprocessing": StandardScaler()}, splitter, roles.SNV(), {"model": PLSRegression(), "finetune_params": search}],
                          (x, y, {"train": 40}), workspace_path=tmp_path, **QUIET)
    whole = StandardScaler().fit_transform(x[:40])
    outer = next(splitter.split(whole))[0]
    done = searches(result)
    assert len(done) == 2
    for found, rows in zip(done, (outer, np.arange(40)), strict=True):
        own = StandardScaler().fit_transform(x[rows])
        train, held = next(splitter.split(own))
        assert set(held) != set(next(splitter.split(x[rows]))[1])
        assert len(rows) == 40 or set(held) != set(next(splitter.split(whole[rows]))[1])
        for trial in found["trials"]:
            model = make_pipeline(StandardScaler(), roles.SNV(), PLSRegression(**trial["params"])).fit(x[rows[train]], y[rows[train]])
            error = np.ravel(model.predict(x[rows[held]])) - y[rows[held]]
            assert trial["score"] == pytest.approx(np.sqrt(np.mean(error**2)), rel=1e-8)


@pytest.mark.parametrize("unit", ["nm", "cm-1"])
def test_each_trial_resamples_its_rows_on_the_real_axis(tmp_path, unit):
    rng = np.random.default_rng(5)
    axis = np.sort(rng.uniform(1000, 2000, size=20))  # Not regular, in nanometres.
    x = np.cumsum(rng.normal(size=(24, 20)), axis=1)
    y = x[:, 4] - x[:, 9] + 0.01 * np.arange(24)
    written = axis if unit == "nm" else 1e7 / axis
    data = SpectroDataset("axis")
    data.add_samples(x, {"partition": "train"}, wavelengths=[repr(float(value)) for value in written], unit=unit)
    data.add_targets(y)
    grid = [1100.0, 1333.3, 1500.0, 1789.0]
    SEEN.clear()
    nirs4all.run([KFold(3), roles.Resampler(target_wavelengths=grid, axis_unit="nm"),
                  {"model": Seen(), "finetune_params": {"sampler": "grid", "n_trials": 2, "model_params": {"n_components": [1, 2]}}}],
                 data, workspace_path=tmp_path, **QUIET)
    sizes = set()
    for values, targets in SEEN:
        rows = np.abs(y[None] - targets[:, None]).argmin(axis=1)
        np.testing.assert_allclose(values, [np.interp(grid, axis, x[row]) for row in rows], rtol=1e-9)
        sizes.add(len(rows))
    assert min(sizes) < 16 and {16, 24} <= sizes
