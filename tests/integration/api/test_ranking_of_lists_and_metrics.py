"""Rankings use validation scores only: another metric, and a list where one pipeline has no splitter.

The computed values come from scikit-learn.
"""

import warnings
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all

pytestmark = pytest.mark.sklearn

RNG = np.random.default_rng(8)
X = RNG.normal(size=(60, 8)).astype("f4").astype(float)
Y = X[:, 0] * 2 - X[:, 3] + RNG.normal(size=60) * 0.4
TRAIN, TEST = slice(0, 48), slice(48, 60)
DATA = (X, Y, {"train": 48})


def _run(path: Path, pipeline, data=DATA, **options):
    return nirs4all.run(pipeline, data, workspace_path=path / "workspace", save_charts=False, verbose=0, **options)


def test_lists_that_all_have_a_splitter_give_no_warning(tmp_path: Path) -> None:
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Not ranked")
        _run(tmp_path, [[KFold(3), Ridge()], [KFold(4), Ridge(alpha=9.0)]]).close()
