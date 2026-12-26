"""The time, the choices and the error message of each variant of a search."""

import json
import time

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all

X = np.random.default_rng(0).normal(size=(40, 12))
Y = X[:, 0] - X[:, 1]
FOLDS = 3


def _run(path, recipe, **options):
    return nirs4all.run(recipe, (X, Y), workspace_path=path, save_charts=False, verbose=0, **options)


SWEEPS = pytest.mark.parametrize("sweep", [
    lambda *counts: {"model": PLSRegression, "param": "n_components", "_range_": [*counts, counts[1] - counts[0]]},
    lambda *counts: {"model": PLSRegression(), "_grid_": {"n_components": [*counts]}},
], ids=["separate runs", "one run"])


@SWEEPS
def test_the_error_of_a_run_without_a_variant_that_works_names_the_first(tmp_path, sweep):
    with pytest.raises(Exception, match="n_components` upper bound is") as caught:
        _run(tmp_path, [KFold(FOLDS), sweep(30, 40)])
    cause, last = str(caught.value).rstrip().rsplit("\n", 1)
    assert "Got 30 instead" in cause
    assert last.startswith("This error occurred in variant ")
    assert "n_components=30" in last
