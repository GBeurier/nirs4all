"""What the filters of `tag` and `exclude` learn from, and the groups that they leave, against fits of scikit-learn."""

import os

import numpy as np
import pytest

pytest.importorskip("sklearn")
from nirs4all_core._dataset import dataset
from nirs4all_core._native_pipeline import run_pipeline
from nirs4all_core._sklearn_host import SklearnHost
from sklearn.base import BaseEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

pytestmark = pytest.mark.skipif(not os.environ.get("N4M_LIBRARY_PATH"), reason="needs the Methods library")

RNG = np.random.default_rng(23)
X = RNG.normal(size=(30, 4)) + 3
Y = X @ [1.0, -2.0, 0.5, 3.0] + RNG.normal(size=30) / 10
sites = np.array(["A", "B", "C"] * 10)
NAMES = [f"r{row}" for row in range(30)]
SEEN = []


class Highest(BaseEstimator):
    """Keeps the rows up to the highest first value of the rows that it learns from."""

    def fit(self, X, y=None):
        self.limit_ = X[:, 0].max()
        SEEN.append((X.copy(), y.copy()))
        return self

    def get_mask(self, X, y=None):
        return X[:, 0] <= self.limit_


class Faulty(BaseEstimator):
    """Keeps the rows without a remark."""

    reads_metadata_only = True

    def fit(self, X, y=None):
        return self

    def get_mask(self, X, y=None, metadata=None):
        return np.asarray(metadata["remark"]) != "faulty"


class Broken(BaseEstimator):
    def fit(self, X, y=None):
        raise ValueError("insufficient data")

    def get_mask(self, X, y=None):
        return np.ones(len(X), dtype=bool)


class Recorded(Ridge):
    def fit(self, X, y, sample_weight=None):
        SEEN.append("model")
        return super().fit(X, y, sample_weight)


def held_out(result):
    blocks = [entry["predictions"] for entry in result.outcome["oof_averages"]]
    block = next(block for block in blocks if block["fold_id"] == "avg")
    return {unit["id"]: value[0] for unit, value in zip(block["unit_ids"], block["values"], strict=True)}


@pytest.mark.parametrize("keyword", ["tag", "exclude"])
def test_a_filter_learns_from_the_measured_rows_and_all_their_targets(keyword):
    SEEN.clear()
    targets = np.column_stack([Y, np.arange(30.0)])
    x, y = np.vstack([X, np.full((1, 4), 500.0)]), np.vstack([targets, targets[:1]])
    data = dataset({"spectra": x}, y=y, target_names=["protein", "moisture"], sample_ids=[*NAMES, "copy"], copy_of=[None] * 30 + ["r0"])
    run_pipeline(data.to_dict(), [{keyword: Highest()}, KFold(3), {"model": Ridge()}], host=SklearnHost())
    # The folds, then the final model. The copy of the row `r0` moves no limit.
    fits = [fit for fit, _ in KFold(3).split(X)] + [np.arange(30)]
    for (seen_x, seen_y), rows in zip(SEEN, fits, strict=True):
        np.testing.assert_array_equal(seen_x, X[rows])
        np.testing.assert_array_equal(seen_y, targets[rows])


@pytest.mark.parametrize("values", [None, {"a": ["A"], "b": ["B"], "c": ["C"]}])
def test_a_group_counts_the_rows_that_an_exclusion_leaves(values):
    """`A` has 9 rows left of 10, so its rows take no part. Those of `B` and `C` keep their names."""
    remark = ["faulty" if row == 3 else None for row in range(30)]
    data = dataset({"spectra": X}, y=Y, sample_ids=NAMES, metadata={"site": sites.tolist(), "remark": remark}).to_dict()
    branch = {"by_metadata": "site", "steps": [StandardScaler()], "min_samples": 10, **({"values": values} if values else {})}
    steps = [{"exclude": Faulty()}, KFold(4), {"branch": branch}, {"merge": "concat"}, {"model": Ridge()}]
    result = run_pipeline(data, steps, host=SklearnHost())
    kept, expected = np.flatnonzero(sites != "A"), {}
    for fit, held in KFold(4).split(kept):
        fit, held, scaled = kept[fit], kept[held], np.empty_like(X)
        for site in "BC":
            scaled[sites == site] = StandardScaler().fit(X[fit][sites[fit] == site]).transform(X[sites == site])
        expected |= dict(zip([NAMES[row] for row in held], Ridge().fit(scaled[fit], Y[fit]).predict(scaled[held]), strict=True))
    found = held_out(result)
    assert set(found) == set(expected)
    np.testing.assert_allclose([found[name] for name in expected], list(expected.values()), rtol=0, atol=1e-9)
    # A new training reads the exclusion of the run, and counts in the same way.
    query = X[kept]
    metadata = {"site": sites[kept].tolist(), "remark": [None] * len(kept)}
    new = dataset({"spectra": query}, sample_ids=[f"n{row}" for row in kept], metadata=metadata).to_dict()
    values = [np.ravel(model.predict(dataset=new)["outputs"][0]["predictions"][0]["values"]) for model in (result, result.retrain(data))]
    np.testing.assert_allclose(*values, rtol=0, atol=1e-9)


def test_a_filter_that_fails_stops_the_run_before_the_model():
    SEEN.clear()
    data = dataset({"spectra": X}, y=Y, sample_ids=NAMES).to_dict()
    with pytest.raises(ValueError, match=r"Broken.*insufficient data"):
        run_pipeline(data, [{"exclude": Broken()}, KFold(3), {"model": Recorded()}], host=SklearnHost())
    assert SEEN == []


def test_the_missing_scans_of_a_sample_reach_an_imputer():
    """Ten samples of three scans, and `p0` without its last one."""
    plant = [f"p{row // 3}" for row in range(30)]
    keep = np.arange(30) != 2
    data = dataset({"spectra": X[keep]}, y=np.repeat(Y[::3], 3)[keep], sample_ids=np.array(NAMES)[keep].tolist(), metadata={"plant": np.array(plant)[keep].tolist()})
    steps = [{"rep_to_sources": {"column": "plant", "on_unequal": "pad"}}, KFold(5), SimpleImputer(), {"model": Ridge()}]
    found = held_out(run_pipeline(data.to_dict(), steps, host=SklearnHost()))
    wide = X.reshape(10, 12).copy()
    wide[0, 8:] = np.nan
    for fit, held in KFold(5).split(wide):
        expected = make_pipeline(SimpleImputer(), Ridge()).fit(wide[fit], Y[::3][fit]).predict(wide[held])
        np.testing.assert_allclose([found[f"p{row}"] for row in held], expected, rtol=0, atol=1e-9)
