"""Wavelength selection followed by resampling, recomputed fold by fold.

Each fold must select on its own training rows, resample on the wavelengths it
kept, and the exported refit must return the scored held-out predictions.
Published SDK 1.10.0 does this. The private pre-1.7 engine behind the
historical tests selected once before CV, so its CV scores used validation
targets.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from n4m import roles
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data import SpectroDataset

pytestmark = pytest.mark.parity

_WAVELENGTHS = np.linspace(1000, 1200, 24)
_TARGETS = np.linspace(1020, 1180, 7)
_N_TRAIN = 30


def _selector(name: str) -> Any:
    if name == "cars":
        return roles.CARS(n_components=2, n_runs=10, seed=42, fit_samples_ratio=0.8, n_variables_ratio_end=0.1)
    return roles.UVE(n_components=2, n_runs=20, noise_seed=42, resampling="monte_carlo", ratio=0.8, threshold_percentile=90, min_features=4)


def _fit_predict(name: str, x: np.ndarray, y: np.ndarray, queries: list[np.ndarray], select_on: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[list[np.ndarray], tuple[int, ...]]:
    selector = _selector(name).fit(*(select_on or (x, y)))
    # Recover the kept columns from the output instead of trusting reported metadata.
    probe = np.asarray(selector.transform(np.tile(np.arange(x.shape[1], dtype=x.dtype), (2, 1))))[0]
    kept = np.rint(probe).astype(int)
    resampler = roles.Resampler(target_wavelengths=_TARGETS).fit(x[:, kept], axis=_WAVELENGTHS[kept])
    model = Ridge().fit(resampler.transform(x[:, kept]), y)
    return [model.predict(resampler.transform(query[:, kept])).ravel() for query in queries], tuple(kept)


@pytest.mark.parametrize("name", ["cars", "mcuve"])
def test_each_fold_selects_and_resamples_on_its_own_training_rows(tmp_path, name: str) -> None:
    x = np.random.default_rng(7).normal(size=(38, 24)).cumsum(axis=1).astype(np.float32)
    y = 2.0 * x[:, 4] - x[:, 15] + 0.3 * np.random.default_rng(8).normal(size=38)
    dataset = SpectroDataset("fold_local_axis")
    headers = [str(value) for value in _WAVELENGTHS]
    dataset.add_samples(x[:_N_TRAIN], {"partition": "train"}, headers=headers, header_unit="cm-1")
    dataset.add_samples(x[_N_TRAIN:], {"partition": "test"}, headers=headers, header_unit="cm-1")
    dataset.add_targets(y)
    x_train, y_train, x_test = x[:_N_TRAIN], y[:_N_TRAIN], x[_N_TRAIN:]

    oof, leaked, selections = np.empty(_N_TRAIN), np.empty(_N_TRAIN), set()
    folds = list(KFold(3).split(x_train))
    for train, validation in folds:
        (oof[validation],), kept = _fit_predict(name, x_train[train], y_train[train], [x_train[validation]])
        (leaked[validation],), _ = _fit_predict(name, x_train[train], y_train[train], [x_train[validation]], (x_train, y_train))
        selections.add(kept)
    (expected,), _ = _fit_predict(name, x_train, y_train, [x_test])
    assert len(selections) > 1, "the folds must keep different wavelengths for this check to mean anything"

    pipeline = [_selector(name), roles.Resampler(target_wavelengths=_TARGETS), KFold(3), {"model": Ridge()}]
    with nirs4all.run(pipeline, dataset, engine="dag-ml", workspace_path=tmp_path / "ws", save_charts=False, verbose=0) as result:
        rows = result.predictions.filter_predictions(load_arrays=True)
        for fold, (_, validation) in enumerate(folds):
            (row,) = [row for row in rows if row["partition"] == "val" and str(row["fold_id"]) == str(fold)]
            assert sorted(row["sample_indices"]) == validation.tolist()
            np.testing.assert_allclose(np.ravel(row["y_pred"]), oof[row["sample_indices"]], rtol=1e-4, atol=1e-4)
        score, leaked_score = (float(np.sqrt(np.mean((points - y_train) ** 2))) for points in (oof, leaked))
        assert result.cv_best_score == pytest.approx(score, abs=1e-4)
        assert abs(score - leaked_score) > 1e-3
        (final,) = [row for row in rows if row["partition"] == "test" and row["fold_id"] == "final"]
        np.testing.assert_allclose(np.ravel(final["y_pred"]), expected, rtol=1e-4, atol=1e-4)
        archive = result.export(tmp_path / "selected.n4a")
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, x_test).y_pred), expected, rtol=1e-4, atol=1e-4)
