"""Tests for SharedBlocks copy-on-write wrapper and block-based ArrayStorage."""

import copy

import numpy as np
import pytest

from nirs4all.data._features.array_storage import ArrayStorage


class TestArrayStorageBlockBased:
    """Tests for block-based ArrayStorage internals."""

    def _make_storage(self, n_samples=10, n_features=5) -> ArrayStorage:
        storage = ArrayStorage()
        storage.initialize_with_data(
            np.random.rand(n_samples, n_features).astype(np.float32)
        )
        return storage


    def test_add_processing_appends_block_without_copy(self):
        storage = self._make_storage(10, 5)
        block0_id = id(storage._blocks[0])

        new_data = np.random.rand(10, 5).astype(np.float32)
        storage.add_processing(new_data)

        assert len(storage._blocks) == 2
        assert storage.num_processings == 2
        # Original block should be the same object (no copy needed)
        assert id(storage._blocks[0]) == block0_id


    def test_remove_processing(self):
        storage = self._make_storage(10, 5)
        proc1 = np.random.rand(10, 5).astype(np.float32)
        proc2 = np.random.rand(10, 5).astype(np.float32)
        storage.add_processing(proc1)
        storage.add_processing(proc2)
        assert storage.num_processings == 3

        storage.remove_processing(1)
        assert storage.num_processings == 2
        np.testing.assert_array_almost_equal(storage._blocks[1], proc2, decimal=5)

    def test_lazy_3d_build(self):
        storage = self._make_storage(10, 5)
        assert np.shares_memory(storage.array, storage._blocks[0])  # one processing needs no copy

        storage.add_processing(np.random.rand(10, 5))
        assert storage._cached_3d is None
        arr = storage.array
        assert arr.shape == (10, 2, 5)
        assert storage._cached_3d is not None
        assert storage._cached_3d is arr

    def test_3d_cache_invalidated_on_mutation(self):
        storage = self._make_storage(10, 5)
        storage.add_processing(np.random.rand(10, 5))
        _ = storage.array  # populate cache
        assert storage._cached_3d is not None

        storage.add_processing(np.random.rand(10, 5).astype(np.float32))
        assert storage._cached_3d is None

    def test_array_matches_stacked_blocks(self):
        storage = self._make_storage(10, 5)
        proc1 = np.random.rand(10, 5).astype(np.float32)
        storage.add_processing(proc1)

        arr = storage.array
        assert arr.shape == (10, 2, 5)
        np.testing.assert_array_equal(arr[:, 0, :], storage._blocks[0])
        np.testing.assert_array_equal(arr[:, 1, :], storage._blocks[1])

    def test_nbytes_sums_blocks(self):
        storage = self._make_storage(10, 5)
        expected = 10 * 5 * 8  # float64 = 8 bytes
        assert storage.nbytes == expected

        storage.add_processing(np.random.rand(10, 5).astype(np.float32))
        assert storage.nbytes == 2 * expected

    def test_update_processing_replaces_block(self):
        storage = self._make_storage(10, 5)
        new_data = np.ones((10, 5), dtype=np.float32) * 42.0
        storage.update_processing(0, new_data)
        np.testing.assert_array_equal(storage._blocks[0], new_data)

    def test_resize_features(self):
        storage = self._make_storage(10, 5)
        storage.add_processing(np.random.rand(10, 5).astype(np.float32))
        storage.resize_features(3)
        assert storage.num_features == 3
        for block in storage._blocks:
            assert block.shape == (10, 3)

    def test_add_samples(self):
        storage = self._make_storage(10, 5)
        new_samples = np.random.rand(3, 5).astype(np.float32)
        storage.add_samples(new_samples)
        assert storage.num_samples == 13

    def test_add_samples_batch_3d(self):
        storage = self._make_storage(10, 5)
        storage.add_processing(np.random.rand(10, 5).astype(np.float32))
        batch = np.random.rand(3, 2, 5).astype(np.float32)
        storage.add_samples_batch(batch)
        assert storage.num_samples == 13

    def test_reset_data(self):
        storage = self._make_storage(10, 5)
        new_data = np.random.rand(10, 2, 5).astype(np.float32)
        storage.reset_data(new_data)
        assert len(storage._blocks) == 2
        assert storage.num_processings == 2
        np.testing.assert_array_almost_equal(storage.array, new_data, decimal=5)

    def test_get_data(self):
        storage = self._make_storage(10, 5)
        result = storage.get_data(np.array([0, 3, 7]))
        assert result.shape == (3, 1, 5)

    def test_get_data_empty_indices(self):
        storage = self._make_storage(10, 5)
        result = storage.get_data(np.array([], dtype=int))
        assert result.shape == (0, 1, 5)


class TestArrayStorageAugmentation:
    """Tests for sample augmentation with block-based storage."""

    def _make_storage(self, n_samples=10, n_features=5) -> ArrayStorage:
        storage = ArrayStorage()
        storage.initialize_with_data(
            np.arange(n_samples * n_features, dtype=np.float32).reshape(n_samples, n_features)
        )
        return storage

    def test_augment_duplicates_rows(self):
        storage = self._make_storage(10, 5)
        storage.augment_samples(
            sample_indices=[0, 2],
            count_list=[1, 2],
        )
        assert storage.num_samples == 13
        # First augmented row should match sample 0
        np.testing.assert_array_equal(
            storage._blocks[0][10, :], storage._blocks[0][0, :]
        )
        # Second and third augmented rows should match sample 2
        np.testing.assert_array_equal(
            storage._blocks[0][11, :], storage._blocks[0][2, :]
        )
        np.testing.assert_array_equal(
            storage._blocks[0][12, :], storage._blocks[0][2, :]
        )

    def test_augment_with_new_processing(self):
        storage = self._make_storage(10, 5)
        new_proc_data = np.ones((3, 5), dtype=np.float32) * 99.0
        storage.augment_samples(
            sample_indices=[0, 1],
            count_list=[2, 1],
            new_proc_data=new_proc_data,
        )
        assert storage.num_samples == 13
        assert storage.num_processings == 2
        # New processing block: augmented rows should have 99.0, others pad_value (0.0)
        new_block = storage._blocks[1]
        np.testing.assert_array_equal(new_block[10, :], np.full(5, 99.0))
        np.testing.assert_array_equal(new_block[0, :], np.full(5, 0.0))

    def test_augment_preserves_multiple_processings(self):
        storage = self._make_storage(10, 5)
        proc1 = np.random.rand(10, 5).astype(np.float32)
        storage.add_processing(proc1)
        assert storage.num_processings == 2

        storage.augment_samples(
            sample_indices=[3],
            count_list=[2],
        )
        assert storage.num_samples == 12
        assert storage.num_processings == 2
        # Both blocks should have 12 samples
        for block in storage._blocks:
            assert block.shape[0] == 12
