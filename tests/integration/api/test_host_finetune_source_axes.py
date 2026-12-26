"""Real source coordinates survive fresh native inner HPO preprocessing."""

from __future__ import annotations

import copy
import shutil
from pathlib import Path
from typing import Any

import dag_ml
import numpy as np
import optuna
import pytest
from n4m import roles
from nirs4all_core import N4mRolePipeline
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data import SpectroDataset


def _spectral_data(*, unit: str = "cm-1", dense: bool = False, shift: float = 0.0) -> tuple[SpectroDataset, list[np.ndarray], list[np.ndarray]]:
    rng = np.random.default_rng(918)
    widths = [12, 9] if dense else [12]
    axes = [np.linspace(1000.125, 1200.875, widths[0]) + shift]
    if dense:
        axes.append(np.linspace(800.375, 1600.625, widths[1]) + shift)
    values = [rng.normal(size=(24, width)) for width in widths]
    for index, block in enumerate(values):
        block[:, 0] = np.arange(len(block)) + index * 100
    y = 2.0 * values[0][:, 1] - values[0][:, 3]
    if dense:
        y = y + 0.7 * values[1][:, 2]
    headers = [[str(value) for value in (axis if unit == "cm-1" else 10_000_000 / axis)] for axis in axes]
    dataset = SpectroDataset("native_inner_source_axes")
    for rows, partition in ((slice(0, 18), "train"), (slice(18, 24), "test")):
        samples = [block[rows] for block in values]
        dataset.add_samples(samples if dense else samples[0], {"partition": partition},
                            headers=headers if dense else headers[0], header_unit=[unit] * len(widths) if dense else unit)
        dataset.add_targets(y[rows])
    return dataset, values, axes


def _run(pipeline: list[Any], dataset: SpectroDataset, workspace: Path) -> Any:
    return nirs4all.run(pipeline, dataset, workspace_path=workspace,
                        save_charts=False, verbose=0, refit=True, save_artifacts=True)


def test_native_prefix_before_channel_join_fits_each_source_per_fold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset, _, _ = _spectral_data(dense=True)
    shapes = set()
    fit = N4mRolePipeline.fit_recipe

    def capture(recipe: dict[str, Any], X: np.ndarray, *args: Any, **kwargs: Any) -> Any:
        if recipe["pipeline"][0]["class"] == f"n4m:{roles.Detrend._method_id}":
            shapes.add(X.shape)
        return fit(recipe, X, *args, **kwargs)

    monkeypatch.setattr(N4mRolePipeline, "fit_recipe", staticmethod(capture))
    pipeline = [roles.Detrend(), {"concat_transform": [roles.Gaussian(order=1, sigma=2)]}, KFold(3), Ridge()]
    result = _run(pipeline, dataset, tmp_path / "workspace")
    try:
        assert np.isfinite(result.cv_best_score)
        assert shapes == {(rows, width) for rows in (12, 18) for width in (12, 9)}
    finally:
        result.close()
