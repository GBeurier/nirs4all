"""DT1-19: failed late appends preserve every source and the indexer."""

import numpy as np
import pytest

from nirs4all.data.dataset import SpectroDataset


def _snapshot(dataset):
    return ([a.copy() for a in dataset.x({}, layout="3d", concat_source=False)], dataset._indexer.df.clone(),
            [dataset.headers(i)[:] for i in range(2)], [dataset.header_unit(i) for i in range(2)])


@pytest.mark.parametrize("failure", ["second_dtype", "second_processing_count", "second_row_count"])
def test_late_batch_append_failure_is_transactional(failure):
    dataset = SpectroDataset()
    dataset.add_samples([np.ones((4, 3)), np.ones((4, 2))], headers=[["1", "2", "3"], ["4", "5"]])
    before = _snapshot(dataset)
    arrays = [np.ones((2, 1, 3)), np.ones((2, 1, 2))]
    if failure == "second_dtype":
        arrays[1] = np.full((2, 1, 2), "bad dtype")
    elif failure == "second_processing_count":
        arrays[1] = np.ones((2, 2, 2))
    else:
        arrays[1] = np.ones((1, 1, 2))
    with pytest.raises(ValueError):
        dataset.add_samples_batch(arrays, [{"origin": 0}, {"origin": 1}])
    after = _snapshot(dataset)
    assert after[1].equals(before[1])
    assert after[2:] == before[2:]
    for old, new in zip(before[0], after[0], strict=True):
        np.testing.assert_array_equal(old, new)


def test_failed_first_append_leaves_empty_dataset():
    dataset = SpectroDataset()
    with pytest.raises(ValueError):
        dataset.add_samples([np.ones((2, 3)), np.full((2, 2), "bad")])
    assert dataset.n_sources == dataset.num_samples == dataset._indexer.df.height == 0
