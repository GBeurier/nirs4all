"""Numerical regression witnesses for VIZ-05–08, VIZ-24/25 and VIZ-28."""

from dataclasses import replace

import numpy as np
import pytest
from matplotlib import pyplot as plt
from n4m import roles
from sklearn.decomposition import PCA
from sklearn.manifold import trustworthiness
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, StandardScaler

from nirs4all.api.catalog import procedure_outputs
from nirs4all.visualization.analysis.transfer import PreprocPCAEvaluator


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


def test_cross_dataset_pca_evaluator_reports_real_centroid_reduction():
    source = np.random.default_rng(7).normal(size=(60, 4))
    raw = {'A': source, 'B': source + 5}
    centered = {name: values - values.mean(axis=0) for name, values in raw.items()}
    evaluator = PreprocPCAEvaluator(r_components=4, knn=5).fit(raw, {'centered': centered})
    row = evaluator.cross_dataset_df_.iloc[0]
    assert row['centroid_dist_raw'] == pytest.approx(10.)
    assert row['centroid_dist_pp'] == pytest.approx(0., abs=1e-10)
    assert row['centroid_improvement'] == pytest.approx(1.)


@pytest.mark.parametrize('noise', [0.3, 1., 5.])
def test_trustworthiness_matches_sklearn_for_distinct_distances(noise):
    rng = np.random.default_rng(15)
    reference = rng.normal(size=(60, 8))
    embedded = reference[:, :3] + rng.normal(scale=noise, size=(60, 3))
    expected = trustworthiness(reference, embedded, n_neighbors=5)
    ids = [f"sample-{i}" for i in range(len(reference))]
    role = roles.TransferMetrics(n_components=8, k_neighbors=5, paired=True)
    paired = procedure_outputs(role, reference, sample_ids=ids, target=np.pad(embedded[::-1], ((0, 0), (0, 5))), target_ids=ids[::-1])
    # Methods compares independent PCA scores at the smaller retained rank.
    projected = PCA(n_components=3, svd_solver="full").fit_transform(reference)
    assert paired["trustworthiness"] == pytest.approx(trustworthiness(projected, embedded, n_neighbors=5))
    assert PreprocPCAEvaluator()._trust(reference, embedded, 5) == pytest.approx(expected)


@pytest.mark.parametrize('sizes', [(20, 20), (150, 160)])
def test_spread_is_reproducible_without_mutating_global_random_state(sizes):
    rng = np.random.default_rng(91)
    source, target = [rng.normal(size=(size, 3)) for size in sizes]
    def spread(first, second):
        raw = {"A": first, "B": second}
        evaluator = PreprocPCAEvaluator(r_components=3, knn=5).fit(raw, {"identity": raw})
        return evaluator.cross_dataset_df_.iloc[0]["spread_dist_pp"]

    np.random.seed(34)
    expected_state = np.random.get_state()
    values = [spread(source, target) for _ in range(3)]
    assert values == [values[0]] * 3
    actual_state = np.random.get_state()
    np.testing.assert_array_equal(actual_state[1], expected_state[1])
    assert actual_state[2:] == expected_state[2:]
    if sizes == (20, 20):
        assert spread(target, source) == pytest.approx(values[0])
