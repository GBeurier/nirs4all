"""Results kept in a folder or in one file, and opened again."""

from __future__ import annotations

import csv
import os

import numpy as np
import pytest
from nirs4all_core._native_pipeline import run_pipeline
from nirs4all_core._predictions import predictions
from nirs4all_core._results import open_results
from reads import everything
from test_run_result import RIDGE, data

pytestmark = pytest.mark.skipif(not os.environ.get("N4M_LIBRARY_PATH"), reason="needs the Methods library")

TEST = ["s5", "s11", "s17", "s23"]


@pytest.fixture(scope="module")
def results():
    """A run beside two models of another program, which are wrong by 0.4 and by 0.2 on each test row."""
    run = run_pipeline(data(), [{"model": {"class": RIDGE}}], run_id="run:saved")
    values = np.array(data()["dataset"]["y"]["values"])[[5, 11, 17, 23]]
    for name, error in (("one", [0.4, -0.4, 0.4, 0.4]), ("two", [0.2, 0.2, -0.2, 0.2])):
        run = run.add(predictions(values + error, TEST), name=name)
    return run


@pytest.mark.parametrize("name", ["folder", "file.zip"])
def test_opened_results_keep_the_scores_and_the_names_of_the_samples(results, tmp_path, name):
    opened = open_results(results.save(tmp_path / name))
    given = opened.models.filter(name=["one", "two"]).sort("test.rmse")
    assert [model.name for model in given] == ["two", "one"]
    assert [model.score("test.rmse") for model in given] == pytest.approx([0.2, 0.4])
    for model in given:
        assert sorted(model.predictions("test").sample_ids.tolist()) == sorted(TEST)
    with pytest.warns(UserWarning, match="There is no score `cv.rmse`"):
        assert np.isnan(given[0].score("cv.rmse"))
    np.testing.assert_equal(everything(opened), everything(results))
    x = np.eye(5)
    np.testing.assert_array_equal(opened.models.filter(name="ridge")[0].predict(x).predicted, results.models.filter(name="ridge")[0].predict(x).predicted)
    with pytest.raises(ValueError, match="these results have no fitted model for it"):
        given[0].predict(x)


def test_a_page_has_the_report(results, tmp_path):
    page = results.save(tmp_path / "results.html").read_text(encoding="utf-8")
    assert all(name in page for name in ("ridge", "one", "two", "<svg"))


def test_a_changed_table_changes_no_result_and_a_written_one_has_the_same_numbers(results, tmp_path):
    table = results.models.table(columns=["name", "test.rmse"])
    table.loc[:, "test.rmse"] = 999.0
    (one,) = results.models.filter(name="one")
    assert one.score("test.rmse") == pytest.approx(0.4)
    path = results.models.filter(name="two").save(tmp_path / "scores.csv", "table", columns=["name", "test.rmse"])
    with path.open(encoding="utf-8", newline="") as file:
        (line,) = csv.DictReader(file)
    assert line["name"] == "two" and float(line["test.rmse"]) == pytest.approx(0.2)
    with pytest.raises(ValueError, match="no model has the id `missing`"):
        results.models.get("missing").score()


def test_a_folder_of_something_else_stays(results, tmp_path):
    (tmp_path / "notes.txt").write_text("mine")
    with pytest.raises(ValueError, match="exists and holds no results"):
        results.save(tmp_path)
    assert [path.name for path in tmp_path.iterdir()] == ["notes.txt"]
