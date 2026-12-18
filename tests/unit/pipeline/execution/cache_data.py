"""Dataset construction shared by the StepCache contract and copy-on-write tests."""

import numpy as np

from nirs4all.data.dataset import SpectroDataset


def make_dataset(name: str = "test", n_samples: int = 50, n_features: int = 100) -> SpectroDataset:
    """Create a simple SpectroDataset for testing."""
    ds = SpectroDataset(name)
    X = np.random.rand(n_samples, n_features).astype(np.float64)
    ds.add_samples(X, indexes={"partition": "train"})
    y = np.random.rand(n_samples)
    ds.add_targets(y)
    return ds
