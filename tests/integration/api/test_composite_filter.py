"""A composite filter gives the same run as the list of its filters."""

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data.dataset import SpectroDataset
from nirs4all.operators.filters import CompositeFilter, MetadataFilter
from tests._core_reads import lines

rng = np.random.default_rng(0)
X = rng.normal(size=(50, 12))
y = X[:, 0] * 2 + X[:, 3] + rng.normal(size=50) * 0.3 + 0.123
y[5] = 60
X[7] *= 9

FILTERS = {
    "spectra": lambda: roles.XOutlierFilter(method="mahalanobis"),
    "residuals": lambda: roles.XOutlierFilter(method="pca_residual", n_components=3),
    "forest": lambda: roles.XOutlierFilter(method="isolation_forest", contamination=0.1),
    "metadata": lambda: MetadataFilter(column="site", values_to_exclude=["b"]),
    "target": lambda: roles.YOutlierFilter(method="iqr"),
}


def _score(step, tmp_path):
    dataset = SpectroDataset("filters")
    dataset.add_samples(X, {"partition": "train"})
    dataset.add_targets(y)
    dataset.add_metadata(np.array([["a" if row % 7 else "b"] for row in range(50)], dtype=object), headers=["site"])
    return nirs4all.run([step, KFold(3), PLSRegression(3)], dataset, workspace_path=tmp_path, verbose=0, random_state=1).best.score()


@pytest.mark.parametrize("mode", ["any", "all"])
@pytest.mark.parametrize("name", ["spectra", "residuals", "forest", "metadata"])
def test_exclude_with_a_composite_equals_the_list(tmp_path, name, mode):
    members = [FILTERS[name](), FILTERS["target"]()]
    composite = _score({"exclude": CompositeFilter(members, mode=mode)}, tmp_path / "a")
    assert composite == pytest.approx(_score({"exclude": members, "mode": mode}, tmp_path / "b"), rel=1e-12)


@pytest.mark.parametrize("name", ["spectra", "metadata"])
def test_a_composite_of_one_filter_equals_the_filter(tmp_path, name):
    composite = _score({"exclude": CompositeFilter([FILTERS[name]()])}, tmp_path / "a")
    assert composite == pytest.approx(_score({"exclude": FILTERS[name]()}, tmp_path / "b"), rel=1e-7)


@pytest.mark.parametrize("composite", [False, True])
def test_a_rule_on_the_metadata_removes_its_rows_before_the_folds(composite):
    """The run is the one of the dataset without these rows. The test rows stay."""
    sites = np.array(["b" if row % 7 == 0 else "a" for row in range(50)])

    def run(steps, train):
        dataset = SpectroDataset("filters")
        for partition, rows in (("train", train), ("test", np.arange(40, 50))):
            dataset.add_samples(X[rows], {"partition": partition})
            dataset.add_targets(y[rows])
            dataset.add_metadata(sites[rows, None].astype(object), headers=["site"])
        result = nirs4all.run([*steps, KFold(3), PLSRegression(3)], dataset, verbose=0, random_state=1, save_artifacts=False)
        return result, [lines(result, partition=part, fold=fold)[0] for part, fold in (("cv", "folds"), ("test", "refit"))]

    rule = FILTERS["metadata"]()
    kept = np.flatnonzero(sites[:40] == "a")
    result, rows = run([{"exclude": CompositeFilter([rule, rule]) if composite else rule}], np.arange(40))
    _, expected = run([], kept)
    assert [len(row["predicted"]) for row in rows] == [len(kept), 10]
    for row, other in zip(rows, expected, strict=True):
        np.testing.assert_allclose(row["predicted"], other["predicted"], rtol=1e-10)
        np.testing.assert_array_equal(row["measured"], other["measured"])
    assert any("6 of 40 training rows take no part in the run" in text and "`exclude` removes by their metadata" in text for text in result.warnings)


def test_a_tag_with_a_composite_and_a_dictionary_in_a_list(tmp_path):
    members = [FILTERS["spectra"](), FILTERS["metadata"]()]
    plain = _score({"tag": FILTERS["target"]()}, tmp_path / "a")
    assert _score({"tag": CompositeFilter(members)}, tmp_path / "b") == plain
    as_dict = {"class": "n4m.roles.XOutlierFilter", "params": {"method": "mahalanobis"}}
    assert _score({"exclude": [as_dict]}, tmp_path / "c") == pytest.approx(_score({"exclude": FILTERS["spectra"]()}, tmp_path / "d"), rel=1e-7)
    with pytest.raises(ValueError, match="is a dictionary. Write an instance"):
        _score({"exclude": CompositeFilter([as_dict])}, tmp_path)


def test_a_class_is_no_filter(tmp_path):
    with pytest.raises(ValueError, match="Write an instance"):
        _score({"exclude": CompositeFilter([roles.XOutlierFilter])}, tmp_path)
