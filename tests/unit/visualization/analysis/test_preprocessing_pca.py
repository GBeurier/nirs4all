"""The tables of ``PreprocPCAEvaluator``. The numbers are tested in Core, ``bindings/rust/nirs4all/tests/charts.rs``."""

import numpy as np
import pytest

from nirs4all.visualization import chart
from nirs4all.visualization.analysis import PreprocPCAEvaluator


def test_two_datasets_that_a_centering_joins():
    source = np.random.default_rng(7).normal(size=(60, 4))
    raw = {"A": source, "B": source + 5}
    centered = {name: values - values.mean(axis=0) for name, values in raw.items()}
    tenth = {name: values / 10 for name, values in raw.items()}
    evaluator = PreprocPCAEvaluator(r_components=4, knn=5).fit(raw, {"tenth": tenth, "centered": centered})

    pair = evaluator.cross_dataset_df_.set_index("preproc")
    assert pair["centroid_dist_raw"].tolist() == pytest.approx([10.0, 10.0])
    assert pair["centroid_dist_pp"].tolist() == pytest.approx([1.0, 0.0], abs=1e-10)
    assert pair["centroid_improvement"].tolist() == pytest.approx([0.9, 1.0])
    assert evaluator.get_cross_dataset_summary()["preproc"].tolist() == ["centered", "tenth"]
    assert evaluator.df_[["dataset", "preproc"]].to_numpy().tolist() == [["A", "tenth"], ["B", "tenth"], ["A", "centered"], ["B", "centered"]]
    np.testing.assert_allclose(evaluator.df_[["evr_raw", "evr_pre", "cka", "trustworthiness"]], 1, atol=1e-9)

    titles = [panel["title"] for panel in chart("preprocessing_planes", evaluator).description["panels"]]
    assert titles == ["raw", "tenth", "centered"]
    assert chart("dataset_distances", evaluator).svg().startswith("<svg")


def test_a_summary_needs_two_datasets():
    x = np.random.default_rng(1).normal(size=(30, 6))
    evaluator = PreprocPCAEvaluator(r_components=3, knn=5).fit({"A": x}, {"same": {"A": x}})
    with pytest.raises(ValueError, match="needs two datasets"):
        evaluator.get_cross_dataset_summary()
