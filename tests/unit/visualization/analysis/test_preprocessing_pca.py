"""The tables and charts of ``compare_preprocessings``."""

import numpy as np
import pandas as pd
import pytest

from nirs4all import chart, compare_preprocessings


def test_two_datasets_that_a_centering_joins():
    source = np.random.default_rng(7).normal(size=(60, 4))
    raw = {"A": source, "B": source + 5}
    centered = {name: values - values.mean(axis=0) for name, values in raw.items()}
    tenth = {name: values / 10 for name, values in raw.items()}
    answer = compare_preprocessings(raw, {"tenth": tenth, "centered": centered}, components=4, neighbors=5)

    pair = pd.DataFrame(answer["pairs"])
    assert pair["centroid_dist_raw"].tolist() == pytest.approx([10.0, 10.0])
    assert pair["centroid_dist_pp"].tolist() == pytest.approx([1.0, 0.0], abs=1e-10)
    assert pair["centroid_improvement"].tolist() == pytest.approx([0.9, 1.0])
    assert pd.DataFrame(answer["summary"])["preprocessing"].tolist() == ["centered", "tenth"]
    measures = pd.DataFrame(answer["measures"])
    assert measures[["dataset", "preprocessing"]].to_numpy().tolist() == [["A", "tenth"], ["B", "tenth"], ["A", "centered"], ["B", "centered"]]
    np.testing.assert_allclose(measures[["explained_raw", "explained_preprocessed", "cka", "trustworthiness"]], 1, atol=1e-9)

    titles = [panel["title"] for panel in chart("preprocessing_planes", answer).description["panels"]]
    assert titles == ["raw", "tenth", "centered"]
    assert len(chart("preprocessing_measures", answer).description["panels"]) == 2
    assert chart("dataset_distances", answer).svg().startswith("<svg")


def test_a_summary_needs_two_datasets():
    x = np.random.default_rng(1).normal(size=(30, 6))
    answer = compare_preprocessings({"A": pd.DataFrame(x)}, {"same": {"A": x}}, components=3, neighbors=5)
    assert answer["pairs"] == answer["summary"] == []
    with pytest.raises(ValueError, match="needs two datasets"):
        chart("dataset_distances", answer)


def test_a_comparison_of_spreads_repeats_and_leaves_the_random_numbers_of_the_user():
    rng = np.random.default_rng(2)
    raw = {"A": rng.normal(size=(150, 5)), "B": 2 * rng.normal(size=(160, 5))}
    np.random.seed(11)
    before = np.random.get_state()

    def spread(names, rows=None):
        data = {name: raw[name][:rows] for name in names}
        return compare_preprocessings(data, {"same": data}, components=3, neighbors=5)["pairs"][0]["spread_dist_raw"]

    assert spread("AB") == spread("AB") > 1
    assert spread("AB", 20) == pytest.approx(spread("BA", 20), rel=1e-12)
    after = np.random.get_state()
    assert before[0] == after[0] and before[2:] == after[2:]
    np.testing.assert_array_equal(before[1], after[1])
