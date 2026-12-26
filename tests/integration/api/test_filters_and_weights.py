"""Regression witnesses for DGC-01/02 and DGB-01/03 at helper and public boundaries."""

import json

import numpy as np
import polars as pl
import pytest
from n4m import roles
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression

from nirs4all.data import SpectroDataset
from nirs4all.operators.filters.metadata import MetadataFilter
from tests._core_reads import score_set


def _metadata_dataset():
    dataset = SpectroDataset("metadata-filter")
    dataset.add_samples(np.arange(24, dtype=float).reshape(6, 4), {"partition": "train"})
    dataset.add_samples(np.ones((2, 4)), {"partition": "test"})
    dataset.add_targets(np.arange(8, dtype=float))
    dataset.add_metadata(np.array(["good", "bad", "good", "bad", "good", "bad", "bad", "bad"])[:, None], headers=["batch"])
    return dataset


@pytest.mark.parametrize("keyword", ["exclude", "tag"])
def test_public_dag_run_accepts_metadata_filters(keyword, tmp_path):
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold

    import nirs4all

    dataset = _metadata_dataset()
    pipeline = [{keyword: MetadataFilter("batch", values_to_exclude=["bad"])}, KFold(3), Ridge()]
    result = nirs4all.run(pipeline, dataset, workspace_path=tmp_path,
                          save_charts=False, save_artifacts=False, verbose=0)
    try:
        assert np.isfinite(result.cv_best_score)
        assert score_set(result) is not None
    finally:
        result.close()


def test_public_dag_run_accepts_integer_class_weights(tmp_path):
    from sklearn.model_selection import StratifiedKFold

    import nirs4all

    X = np.random.default_rng(5).normal(size=(40, 5))
    y = (X[:, 0] - X[:, 1] > 0).astype(int)
    model = LogisticRegression(class_weight={0: 1.0, 1: 5.0}, random_state=42)
    result = nirs4all.run([StratifiedKFold(3), model], (X, y), workspace_path=tmp_path,
                          save_charts=False, save_artifacts=False, verbose=0)
    try:
        assert np.isfinite(result.cv_best_score)
        assert model.class_weight == {0: 1.0, 1: 5.0}
    finally:
        result.close()
