"""Metadata rows are paired with the samples by position, so a missing row must not move the others."""

import numpy as np
import pandas as pd
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GroupKFold

import nirs4all
from nirs4all.data import DatasetConfigs
from nirs4all.data.dataset import SpectroDataset

X = np.random.default_rng(0).normal(size=(30, 5))


def _dataset(train_rows: int, test_rows: int) -> SpectroDataset:
    dataset = SpectroDataset("rows")
    for partition, samples, rows in (("train", X[:20], range(train_rows)), ("test", X[20:], range(20, 20 + test_rows))):
        dataset.add_samples(samples, {"partition": partition})
        dataset.add_targets(samples[:, 0])
        if len(rows):
            dataset.add_metadata(pd.DataFrame({"row": list(rows), "plant": [f"p{row // 2}" for row in rows]}))
    return dataset


@pytest.mark.parametrize(("train_rows", "test_rows", "total"), [(20, 9, 29), (20, 11, 31), (0, 10, 10), (19, 10, 29), (21, 10, 31), (10, 0, 10)])
def test_a_run_refuses_metadata_that_do_not_cover_a_partition(train_rows, test_rows, total, tmp_path):
    dataset = _dataset(train_rows, test_rows)
    for data in (dataset, DatasetConfigs.from_spectrodataset(dataset)):
        with pytest.raises(ValueError, match=rf"metadata have {total} rows for 20 \+ 10 samples"):
            nirs4all.run([{"split": GroupKFold(3), "group_by": "plant"}, PLSRegression(2)], data, workspace_path=tmp_path, verbose=0)


@pytest.mark.parametrize("rows", [19, 21])
def test_a_run_refuses_targets_that_do_not_cover_the_samples(rows, tmp_path):
    dataset = SpectroDataset("rows")
    dataset.add_samples(X[:20], {"partition": "train"})
    dataset.add_targets(X[:rows, 0])
    with pytest.raises(ValueError, match=f"targets have {rows} rows for 20 samples"):
        nirs4all.run([PLSRegression(2)], dataset, workspace_path=tmp_path, verbose=0)


def test_rows_of_several_batches_can_come_together(tmp_path):
    """Samples and rows, two batches of samples, then the rows of both, as SDK 1.10.0 took them."""
    dataset = SpectroDataset("rows")
    for samples, rows in ((X[:10], range(10)), (X[10:20], []), (X[20:], range(10, 30))):
        dataset.add_samples(samples, {"partition": "train"})
        if len(rows):
            dataset.add_targets(X[rows, 0])
            dataset.add_metadata(pd.DataFrame({"row": list(rows)}))

    dataset.check_row_counts()

    assert dataset.metadata({"partition": "train"})["row"].to_list() == list(range(30))
    np.testing.assert_allclose(np.ravel(dataset.y({"partition": "train"})), X[:, 0])


@pytest.mark.parametrize("order", ["by partition", "samples first", "metadata first", "training only"])
def test_each_sample_keeps_its_metadata(order):
    if order in ("by partition", "training only"):
        dataset = _dataset(20, 10 if order == "by partition" else 0)
    else:
        dataset, metadata = SpectroDataset("rows"), pd.DataFrame({"row": range(30)})
        if order == "metadata first":
            dataset.add_metadata(metadata)
        dataset.add_samples(X[:20], {"partition": "train"})
        dataset.add_samples(X[20:], {"partition": "test"})
        if order == "samples first":
            dataset.add_metadata(metadata)

    dataset.check_row_counts()

    assert dataset.metadata({"partition": "train"})["row"].to_list() == list(range(20))
    assert dataset.metadata({"partition": "test"})["row"].to_list() == ([None] * 10 if order == "training only" else list(range(20, 30)))


def test_several_batches_can_have_no_metadata_and_no_targets(tmp_path):
    """New samples in two batches, as SDK 1.10.0 took them."""
    dataset = _dataset(20, 0)
    for start in (0, 5):
        dataset.add_samples(X[start:start + 5], {"partition": "predict"})

    result = nirs4all.run([{"split": GroupKFold(3), "group_by": "plant"}, PLSRegression(2)], dataset, workspace_path=tmp_path, verbose=0)

    assert result.num_predictions
    assert dataset.metadata({"partition": "predict"})["row"].to_list() == [None] * 10


def test_rows_of_a_later_partition_warn_when_an_earlier_one_has_none():
    dataset = SpectroDataset("rows")
    dataset.add_samples(X[:20], {"partition": "train"})
    dataset.add_metadata(pd.DataFrame({"row": range(20)}))
    dataset.add_samples(X[20:25], {"partition": "val"})
    dataset.add_samples(X[25:], {"partition": "test"})
    with pytest.warns(UserWarning, match="5 rows of metadata belong to the partition 'val', which had samples without metadata, and not to 'test'"):
        dataset.add_metadata(pd.DataFrame({"row": range(5)}))


def test_augmented_samples_have_no_metadata_rows():
    dataset = _dataset(20, 10)
    dataset.add_samples(X[:2], {"partition": "train", "origin": [0, 1], "augmentation": "noise"})
    dataset.add_samples(X[2:4], {"partition": "train", "origin": [2, 3], "augmentation": "noise"})
    dataset.check_row_counts()
    assert dataset.metadata({"partition": "train"})["row"].to_list()[-4:] == [0, 1, 2, 3]
