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
from nirs4all.core.exceptions import FailedVariantWarning
from nirs4all.pipeline.storage import WorkspaceStore

X = np.random.default_rng(0).normal(size=(40, 12))
Y = X[:, 0] - X[:, 1]
FOLDS = 3
SCALERS = ["sklearn.preprocessing._data.StandardScaler", "sklearn.preprocessing._data.MinMaxScaler"]


class SlowRidge(Ridge):
    """A fit lasts 30 ms for each unit of ``alpha``."""

    def fit(self, X, y, sample_weight=None):
        time.sleep(0.03 * self.alpha)
        return super().fit(X, y, sample_weight)


def _run(path, recipe, **options):
    return nirs4all.run(recipe, (X, Y), workspace_path=path, save_charts=False, verbose=0, **options)


def _pipelines(path):
    with WorkspaceStore.open_readonly(path) as store:
        return [{**row, "generator_choices": json.loads(row["generator_choices"])} for row in store.list_pipelines().to_dicts()]


@pytest.mark.parametrize("model, splitter, fits", [
    (SlowRidge(), KFold(FOLDS), FOLDS), (SlowRidge(solver="svd"), KFold(FOLDS), FOLDS), (SlowRidge(), ShuffleSplit(1, random_state=0), 1),
], ids=["three folds", "fixed parameter", "one fold"])
def test_the_time_of_a_variant_covers_its_folds_and_its_final_fit(tmp_path, model, splitter, fits):
    started = time.perf_counter()
    with _run(tmp_path, [splitter, {"model": model, "_grid_": {"alpha": [1.0, 4.0]}}]) as result:
        wall = (time.perf_counter() - started) * 1000
        winner = result.final["result_metadata"]["dagml_projection"]["variant_id"]
    rows = _pipelines(tmp_path)
    assert len(rows) == 2
    for row in rows:
        (choice,) = row["generator_choices"]
        assert row["duration_ms"] >= 30 * choice["_grid_"]["alpha"] * (fits + (row["variant_id"] == winner))
    assert {row["generator_choices"][0]["_grid_"]["alpha"] for row in rows} == {1.0, 4.0}
    assert sum(row["duration_ms"] for row in rows) < wall


def test_the_time_of_one_recipe(tmp_path):
    _run(tmp_path, [KFold(FOLDS), SlowRidge(2.0)]).close()
    (row,) = _pipelines(tmp_path)
    assert row["duration_ms"] >= 60 * (FOLDS + 1)
    assert row["generator_choices"] == []


def test_the_time_and_the_choices_of_an_n4m_model(tmp_path):
    """DAG-ML and Methods train it without Python."""
    _run(tmp_path, [KFold(FOLDS), {"model": roles.PLSRegression(), "param": "n_components", "_range_": [1, 3, 1]}]).close()
    rows = _pipelines(tmp_path)
    assert sorted(row["generator_choices"][0]["_range_"] for row in rows) == [1, 2, 3]
    assert all(row["duration_ms"] > 0 for row in rows)


def test_the_time_without_a_final_fit(tmp_path):
    _run(tmp_path, [KFold(FOLDS), {"model": SlowRidge(), "_grid_": {"alpha": [1.0, 2.0]}}], refit=False).close()
    for row in _pipelines(tmp_path):
        assert row["duration_ms"] >= 30 * FOLDS * row["generator_choices"][0]["_grid_"]["alpha"]


def test_choices_of_steps_and_of_a_parameter(tmp_path):
    """Each variant has its own choices, in the order of the recipe."""
    sweep = {"model": PLSRegression(), "param": "n_components", "_range_": [2, 4, 2]}
    _run(tmp_path, [{"_or_": [StandardScaler(), MinMaxScaler()]}, KFold(FOLDS), sweep]).close()
    rows = _pipelines(tmp_path)
    found = [(row["generator_choices"][0]["_or_"], row["generator_choices"][1]["_range_"]) for row in rows]
    assert sorted(found) == sorted((scaler, count) for scaler in SCALERS for count in (2, 4))
    for row, (scaler, count) in zip(rows, found, strict=True):
        assert scaler in row["expanded_config"]
        assert f'"n_components":{count}' in row["expanded_config"]
        assert row["duration_ms"] > 0


def test_choices_of_steps_that_dag_ml_expands(tmp_path):
    _run(tmp_path, [{"_or_": [StandardScaler(), MinMaxScaler()]}, KFold(FOLDS), Ridge()]).close()
    rows = _pipelines(tmp_path)
    assert sorted(row["generator_choices"][0]["_or_"] for row in rows) == sorted(SCALERS)
    for row in rows:
        assert row["generator_choices"][0]["_or_"] in row["expanded_config"]


SWEEPS = pytest.mark.parametrize("sweep", [
    lambda *counts: {"model": PLSRegression, "param": "n_components", "_range_": [*counts, counts[1] - counts[0]]},
    lambda *counts: {"model": PLSRegression(), "_grid_": {"n_components": [*counts]}},
], ids=["separate runs", "one run"])


@SWEEPS
def test_a_failure_names_the_variant_and_its_parameters(tmp_path, sweep):
    with pytest.warns(FailedVariantWarning, match=r"1 of 2 variants .*: n_components=30 \(ValueError: .*Got 30 instead"):
        _run(tmp_path, [KFold(FOLDS), sweep(2, 30)]).close()
    assert sorted((row["status"], row["error"] is None) for row in _pipelines(tmp_path)) == [("completed", True), ("failed", False)]


@SWEEPS
def test_the_error_of_a_run_without_a_variant_that_works_names_the_first(tmp_path, sweep):
    with pytest.raises(Exception, match="n_components` upper bound is") as caught:
        _run(tmp_path, [KFold(FOLDS), sweep(30, 40)])
    cause, last = str(caught.value).rstrip().rsplit("\n", 1)
    assert "Got 30 instead" in cause
    assert last.startswith("This error occurred in variant ")
    assert "n_components=30" in last
