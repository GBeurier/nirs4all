"""Tests for nirs4all.utils.memory module."""

import numpy as np
import pytest

from nirs4all.utils.memory import (
    estimate_dataset_bytes,
    format_bytes,
    get_process_rss_mb,
)


class TestEstimateDatasetBytes:
    """Test estimate_dataset_bytes against manual nbytes sums."""

    def test_single_source_dataset(self):
        from nirs4all.data.dataset import SpectroDataset

        dataset = SpectroDataset("test")
        data = np.random.rand(100, 50).astype(np.float32)
        dataset.add_samples(data, {"partition": "train"})
        dataset.add_targets(np.random.rand(100).astype(np.float64))

        estimated = estimate_dataset_bytes(dataset)

        # Feature: 100 samples x 1 processing x 50 features x 8 bytes = 40000
        expected_features = 100 * 1 * 50 * 8
        # Targets: "raw" (float64, 100 * 8) + "numeric" (float64, 100 * 8)
        expected_targets = sum(
            arr.nbytes for arr in dataset._targets._data.values()
        )

        assert estimated == expected_features + expected_targets

    def test_multi_source_dataset(self):
        from nirs4all.data.dataset import SpectroDataset

        dataset = SpectroDataset("test")
        data = [
            np.random.rand(50, 30).astype(np.float32),
            np.random.rand(50, 20).astype(np.float32),
        ]
        dataset.add_samples(data, {"partition": "train"})

        estimated = estimate_dataset_bytes(dataset)

        expected = (50 * 1 * 30 * 8) + (50 * 1 * 20 * 8)
        assert estimated == expected

    def test_empty_dataset(self):
        from nirs4all.data.dataset import SpectroDataset

        dataset = SpectroDataset("empty")
        assert estimate_dataset_bytes(dataset) == 0

class TestGetProcessRssMb:
    """Test get_process_rss_mb returns a positive value."""

    def test_returns_positive(self):
        rss = get_process_rss_mb()
        assert rss > 0

    def test_returns_float(self):
        rss = get_process_rss_mb()
        assert isinstance(rss, float)

class TestFormatBytes:
    """Test format_bytes for various scales."""

    def test_bytes(self):
        assert format_bytes(0) == "0 B"
        assert format_bytes(512) == "512 B"
        assert format_bytes(1023) == "1023 B"

    def test_kilobytes(self):
        assert format_bytes(1024) == "1.0 KB"
        assert format_bytes(1536) == "1.5 KB"

    def test_megabytes(self):
        assert format_bytes(1024 ** 2) == "1.0 MB"
        assert format_bytes(int(152.6 * 1024 ** 2)) == "152.6 MB"

    def test_gigabytes(self):
        assert format_bytes(1024 ** 3) == "1.0 GB"
        assert format_bytes(int(2.5 * 1024 ** 3)) == "2.5 GB"

    def test_negative(self):
        assert format_bytes(-1024) == "-1.0 KB"
