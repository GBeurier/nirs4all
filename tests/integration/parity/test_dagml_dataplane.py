"""Parity tests for the nirs4all → dag-ml(-data) data layer (migration phase 2b-i).

Identity + resolver are pure nirs4all (no dag-ml / dag-ml-data import), so these run
unconditionally — they verify the stable-id round-trip and that the resolver serves real
``SpectroDataset`` rows **in the caller's requested order** (the load-bearing
identity-keyed invariant), entirely in-process with no CLI / execution / FFI.
"""

from __future__ import annotations

import json
import re

import numpy as np
import pytest

from nirs4all.data.config import DatasetConfigs

from ._datasets import dataset_path
from ._registry import get

pytestmark = [pytest.mark.parity]


@pytest.fixture(scope="module")
def regression_dataset():
    return DatasetConfigs(dataset_path("regression")).get_dataset_at(0)


# ---------------------------------------------------------------------------
# Observation grain != sample grain: native augmentation data-plane (slice #13)
# ---------------------------------------------------------------------------


def test_x_rows_equals_x_for_base_only_request(regression_dataset) -> None:
    """x_rows must equal the base-keyed x row-for-row when no augmentation is involved — the
    additive accessor changes nothing for existing base-only callers."""
    sample_ints = regression_dataset.index_column("sample", {})[:6]
    via_rows = np.asarray(regression_dataset.x_rows(sample_ints, layout="2d"))
    via_x = np.stack([np.asarray(regression_dataset.x({"sample": [s]}, layout="2d"))[0] for s in sample_ints])
    assert np.array_equal(via_rows, via_x)
