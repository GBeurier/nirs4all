"""Folds may leave training rows out. The final model then does not learn them, and a warning says so."""

import warnings
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import ShuffleSplit

import nirs4all
from nirs4all.data import SpectroDataset

pytestmark = pytest.mark.sklearn


@pytest.mark.parametrize("test_size", [12, 24], ids=["12-rows-left-out", "every-row-named"])
def test_a_warning_gives_the_number_of_rows_that_no_fold_names(tmp_path: Path, test_size: int) -> None:
    rng = np.random.default_rng(8)
    x = rng.normal(size=(60, 5)).astype(np.float32)
    y = x @ [1.0, -1.0, 0.5, 0.0, 2.0] + rng.normal(size=60) / 3
    data = SpectroDataset("partial-folds")
    data.add_samples(x, {"partition": ["train"] * 48 + ["test"] * 12})
    data.add_targets(y)
    splitter = ShuffleSplit(1, train_size=24, test_size=test_size, random_state=0)
    fit, validation = next(splitter.split(x[:48]))
    named = np.union1d(fit, validation)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = nirs4all.run([splitter, Ridge()], data, workspace_path=tmp_path, save_charts=False, verbose=0)
    messages = [str(warning.message) for warning in caught if "are in no fold" in str(warning.message)]
    assert [message[:32] for message in messages] == (["12 of 48 training rows are in no"] if test_size == 12 else [])
    with result:
        predicted = Ridge().fit(x[named], y[named]).predict(x[48:])
        assert result.best.score(partition="test") == pytest.approx(np.sqrt(np.mean((predicted - y[48:]) ** 2)), abs=1e-6)
