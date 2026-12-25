"""PLSRegression with more components than its spectra have. The expected values are those of NumPy and scikit-learn."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold, cross_val_predict

import nirs4all

pytestmark = pytest.mark.sklearn


def _data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 5)).cumsum(axis=1) + 5
    return X, 2 * X[:, 4] - X[:, 2] + rng.normal(scale=0.1, size=40) + 10


def _run(steps: list[Any], tmp_path: Path) -> tuple[float, list[str]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with nirs4all.run([KFold(4), *steps], _data(), workspace_path=tmp_path / "ws", save_charts=False, verbose=0) as result:
            score = result.cv_best_score
    return score, [str(item.message) for item in caught if "finds only" in str(item.message)]


def test_the_component_that_snv_removes_is_named(tmp_path: Path) -> None:
    X, y = _data()
    snv = (X - X.mean(axis=1, keepdims=True)) / X.std(axis=1, keepdims=True)
    assert np.linalg.matrix_rank(snv - snv.mean(axis=0)) == 4
    _, found = _run([roles.SNV(), PLSRegression(5)], tmp_path / "five")
    assert found
    assert all(text.startswith("PLSRegression(n_components=5) finds only 4 components") for text in found)
    score, found = _run([roles.SNV(), PLSRegression(4)], tmp_path / "four")
    held_out = cross_val_predict(PLSRegression(4), snv, y, cv=KFold(4)).ravel()
    assert score == pytest.approx(np.sqrt(np.mean((held_out - y) ** 2)), rel=1e-5)
    assert not found


def test_all_components_of_measured_spectra_give_no_warning(tmp_path: Path) -> None:
    X, y = _data()
    score, found = _run([PLSRegression(5)], tmp_path)
    held_out = cross_val_predict(PLSRegression(5), X, y, cv=KFold(4)).ravel()
    assert score == pytest.approx(np.sqrt(np.mean((held_out - y) ** 2)), rel=1e-5)
    assert not found
