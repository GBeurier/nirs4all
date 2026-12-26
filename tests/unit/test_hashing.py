"""Tests for data content hashing utility and SpectroDataset.content_hash()."""

import hashlib
import sys
import types
from unittest.mock import patch

import numpy as np
import pytest

from nirs4all.data.dataset import SpectroDataset


class TestSpectroDatasetContentHash:
    """Tests for SpectroDataset.content_hash()."""

    def _make_dataset(self, X: np.ndarray, name: str = "test") -> SpectroDataset:
        """Helper to create a simple dataset with feature data."""
        ds = SpectroDataset(name)
        ds.add_samples(X, {"partition": "train"})
        return ds

    def test_returns_hex_string(self):
        """content_hash returns a non-empty hex digest."""
        ds = self._make_dataset(np.ones((10, 50)))
        h = ds.content_hash()
        assert isinstance(h, str)
        assert len(h) > 0

    def test_deterministic(self):
        """Same dataset returns the same hash on repeated calls."""
        ds = self._make_dataset(np.ones((10, 50)))
        assert ds.content_hash() == ds.content_hash()

    def test_identical_features_same_hash(self):
        """Two datasets with identical features produce the same hash."""
        X = np.random.RandomState(99).rand(30, 100)
        ds1 = self._make_dataset(X.copy())
        ds2 = self._make_dataset(X.copy())
        assert ds1.content_hash() == ds2.content_hash()

    def test_different_features_different_hash(self):
        """Datasets with different feature data produce different hashes."""
        rng = np.random.RandomState(1)
        ds1 = self._make_dataset(rng.rand(30, 100))
        ds2 = self._make_dataset(rng.rand(30, 100))
        assert ds1.content_hash() != ds2.content_hash()

    def test_cache_invalidated_by_add_samples(self):
        """Adding new samples invalidates the cached hash."""
        ds = self._make_dataset(np.ones((10, 50)))
        h1 = ds.content_hash()
        ds.add_samples(np.zeros((5, 50)), {"partition": "train"})
        h2 = ds.content_hash()
        assert h1 != h2

    def test_cache_invalidated_by_replace_features(self):
        """Replacing features invalidates the cached hash."""
        ds = self._make_dataset(np.ones((10, 50)))
        h1 = ds.content_hash()
        ds.replace_features(["raw"], [np.zeros((10, 50))], ["replaced"], source=0)
        h2 = ds.content_hash()
        assert h1 != h2

    def test_source_index_hash(self):
        """content_hash(source_index=i) hashes only that source."""
        X0 = np.ones((10, 50))
        X1 = np.zeros((10, 30))
        ds = SpectroDataset("multi")
        ds.add_samples([X0, X1], {"partition": "train"})
        h0 = ds.content_hash(source_index=0)
        h1 = ds.content_hash(source_index=1)
        assert h0 != h1

    def test_cache_used(self):
        """Second call returns cached value (same object identity not required, but same value)."""
        ds = self._make_dataset(np.ones((10, 50)))
        h1 = ds.content_hash()
        h2 = ds.content_hash()
        assert h1 == h2
        # Verify the internal cache is set
        assert ds._content_hash_cache is not None

class _FakeXxh128:
    """Stand-in for ``xxhash.xxh128``: a 128-bit (32 hex character) digest."""

    def __init__(self, data: bytes = b"") -> None:
        self._digest = hashlib.md5(data)

    def update(self, data: bytes) -> None:
        self._digest.update(data)

    def hexdigest(self) -> str:
        return self._digest.hexdigest()


@pytest.fixture(params=["xxhash_importable", "xxhash_missing"])
def xxhash_environment(request, monkeypatch):
    """Run a test once with ``xxhash`` importable and once with its import failing."""
    if request.param == "xxhash_importable":
        module = types.ModuleType("xxhash")
        module.xxh128 = _FakeXxh128
        monkeypatch.setitem(sys.modules, "xxhash", module)
    else:
        monkeypatch.setitem(sys.modules, "xxhash", None)
    return request.param


class TestContentIdentityIsEnvironmentIndependent:
    """The persisted dataset identity is SHA-256 whatever optional packages are installed."""


    def test_multi_source_identity_is_sha256_of_concatenated_source_bytes(self, xxhash_environment):
        rng = np.random.default_rng(1)
        ds = SpectroDataset("identity-multi")
        ds.add_samples([rng.normal(size=(6, 5)), rng.normal(size=(6, 3))], {"partition": "train"})
        hasher = hashlib.sha256()
        for source in ds._features.sources:
            hasher.update(np.ascontiguousarray(source._storage.array).tobytes())
        assert ds.content_hash() == hasher.hexdigest()


class TestDatasetMetadataHashing:
    """Tests metadata hashing path for get_dataset_metadata()."""

    def test_get_dataset_metadata_uses_content_hash_without_x_materialization(self):
        """Metadata hash path should not force dataset.x(layout='2d') materialization."""
        ds = SpectroDataset("meta")
        ds.add_samples(np.random.RandomState(123).rand(20, 15), {"partition": "train"})

        expected_hash = ds.content_hash()
        ds._content_hash_cache = None

        with patch.object(ds, "x", side_effect=AssertionError("dataset.x should not be called")):
            meta = ds.get_dataset_metadata(include_y_stats=False)

        assert meta["hash"] == expected_hash
