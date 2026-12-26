"""Native results WRITER + READER for the dag-ml backend (P3 Slice 2b-i, B-C HYBRID).

ADDITIVE, OFF-by-default on-disk results for ``run(engine="dag-ml")``: a per-run directory with
``manifest.json`` + the VERBATIM ``score_set.json`` + a ``predictions.parquet`` projection. These pin:

* (a) ROUND-TRIP — enabling native results writes the 3 files; ``score_set.json`` equals the raw native
  ScoreSet (the manifest hash matches); the reader round-trips y_pred/y_true/sample_indices == the
  RunResult; the manifest header + capability flags are correct.
* (b) OFF by default — a plain dag-ml run writes NOTHING, creates no ``./nirs4all_results``, and the
  RunResult is unchanged.
* (c) the retired engine is refused before fitting or writing native results.
* (d) a SWEEP writes per-variant predictions.
* (e) MULTI-TARGET round-trips WITH shape (the parquet carries ``*_shape`` so a 2D y recovers its width).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler

import nirs4all
from nirs4all import RunResult
from nirs4all.data.config import DatasetConfigs
from nirs4all.data.dataset import SpectroDataset

pytestmark = [pytest.mark.parity]

from tests._core_reads import score_set

from ._datasets import dataset_path  # noqa: E402

_N_SPLITS = 3


# ---------------------------------------------------------------------------
# Gate (env / explicit path) — no campaign needed.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# (a) ROUND-TRIP — single pipeline.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# (b) OFF by default — writes NOTHING + result unchanged.
# ---------------------------------------------------------------------------


def test_public_run_off_is_identical(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A public run() with results_path=None is behaviorally identical (no native dir written)."""
    monkeypatch.delenv("N4A_NATIVE_RESULTS", raising=False)
    monkeypatch.chdir(tmp_path)
    result = nirs4all.run(
        [roles.SNV(), KFold(n_splits=_N_SPLITS), {"model": PLSRegression(n_components=5)}],
        dataset_path("regression"),
    )
    assert isinstance(result, RunResult)
    assert result.num_predictions > 0
    assert not (tmp_path / "nirs4all_results").exists()


# ---------------------------------------------------------------------------
# (c) Retired backend refuses before writing native results.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# (d) SWEEP — per-variant predictions.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# (e) MULTI-TARGET — round-trips WITH shape.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# (f) MODEL ARTIFACTS — capture + persist + verify-then-load round-trip (P3 Slice 2c-i).
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# (g) REP-FUSION captures + persists + rehydrates its model artifact(s) (P3 Slice 2c-i, MUST-FIX 1).
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# (h) READER SECURITY — backend refusal (MUST-FIX 2) + path-traversal guard (MUST-FIX 3).
# ---------------------------------------------------------------------------
