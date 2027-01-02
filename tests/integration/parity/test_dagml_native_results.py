"""A run without `results_path` writes no results of its own."""

from __future__ import annotations

from pathlib import Path

import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold

import nirs4all
from nirs4all import Results

pytestmark = [pytest.mark.parity]


from ._datasets import dataset_path  # noqa: E402

_N_SPLITS = 3


def test_public_run_off_is_identical(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A public run() with results_path=None is behaviorally identical (no native dir written)."""
    monkeypatch.delenv("N4A_NATIVE_RESULTS", raising=False)
    monkeypatch.chdir(tmp_path)
    result = nirs4all.run(
        [roles.SNV(), KFold(n_splits=_N_SPLITS), {"model": PLSRegression(n_components=5)}],
        dataset_path("regression"),
    )
    assert isinstance(result, Results)
    assert len(result.models) > 0
    assert not (tmp_path / "nirs4all_results").exists()


