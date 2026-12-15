"""Direct and identified PLAN results for the generated splitters."""

import numpy as np
import pytest
from n4m import N4MError, roles

from nirs4all.pipeline.dagml.methods_operands import plan_split


@pytest.mark.parametrize("aggregation", ["mean", "median"])
@pytest.mark.parametrize("metric", ["euclidean", "manhattan", "cosine"])
@pytest.mark.parametrize("holdout", [False, True])
def test_spxy_uses_whole_physical_groups(aggregation, metric, holdout):
    rng = np.random.default_rng(42)
    groups = rng.permutation(np.repeat(np.arange(20), 3))
    x = rng.normal(size=(len(groups), 8))
    y = groups / 10
    role = roles.SPXYGroupFold(aggregation=aggregation, metric=metric, n_splits=4, pca_components=3, test_size=.25 if holdout else 0.)
    direct = list(role.split(x, y, groups))
    ids = [f"sample-{i*11}" for i in range(len(x))]
    planned = plan_split(role, x, y, ids, groups)
    assert len(planned) == (1 if holdout else 4)
    for (train, test), (expected_train, expected_test) in zip(planned, direct, strict=True):
        assert set(train) == set(expected_train)
        assert set(test) == set(expected_test)
        assert not set(groups[train]).intersection(groups[test])
        assert sorted(train + test) == list(range(len(x)))
        assert len(test) == 15
    if not holdout:
        assert sorted(i for _, val in planned for i in val) == list(range(len(x)))


@pytest.mark.parametrize("metric", ["euclidean", "x_only", "hamming"])
@pytest.mark.parametrize("components", [0, 3])
def test_spxy_fold_balanced_reproducible(metric, components):
    x = np.random.default_rng(7).normal(size=(50, 8))
    y = np.arange(len(x)) % 3
    role = roles.SPXYFold(n_splits=5, y_metric=metric, pca_components=components)
    folds = list(role.split(x, y))
    assert role.get_n_splits(x, y) == len(folds) == 5
    assert sorted(i for _, val in folds for i in val) == list(range(len(x)))
    for (train, val), (again, probe) in zip(folds, role.split(x, y), strict=True):
        assert len(train) == 40 and len(val) == 10
        assert set(train).isdisjoint(val)
        np.testing.assert_array_equal(train, again)
        np.testing.assert_array_equal(val, probe)
        if metric == "hamming":
            assert len(np.unique(y[train])) == 3


@pytest.mark.parametrize("role", [
    roles.SPXYFold(n_splits=1), roles.SPXYFold(n_splits=21),
    roles.SPXYGroupFold(n_splits=11), roles.SPXYGroupFold(aggregation="unknown"),
])
def test_invalid_fold_requests_fail(role):
    x = np.arange(60.).reshape(20, 3)
    groups = np.arange(20) // 2 if isinstance(role, roles.SPXYGroupFold) else None
    with pytest.raises((N4MError, ValueError)):
        list(role.split(x, x[:, 0], groups))


def test_grouped_split_requires_groups():
    with pytest.raises((ValueError, N4MError)):
        list(roles.SPXYGroupFold().split(np.ones((10, 4)), np.arange(10)))


@pytest.mark.parametrize("strategy", ["quantile", "kmeans"])
def test_binned_group_folds_keep_each_specimen_intact(strategy):
    groups = np.random.default_rng(42).permutation(np.repeat(np.arange(25), 2))
    X = np.arange(150.0).reshape(50, 3)
    y = groups / 10
    role = roles.BinnedStratifiedGroupKFold(n_splits=5, n_bins=5, strategy=strategy, shuffle=False)
    folds = plan_split(role, X, y, [f"measurement-{i}" for i in range(len(X))], groups)
    direct = list(role.split(X, y, groups))
    assert len(folds) == 5
    for (train, test), (expected_train, expected_test) in zip(folds, direct, strict=True):
        assert set(train) == set(expected_train)
        assert set(test) == set(expected_test)
        assert not set(groups[train]).intersection(groups[test])
    assert sorted(i for _, validation in folds for i in validation) == list(range(len(X)))
