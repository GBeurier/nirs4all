"""Small spectral data for tests: a mixture of Gaussian bands with a fixed seed."""

import numpy as np

from nirs4all.data import SpectroDataset

AXIS = np.linspace(1000, 2500, 120)
CENTRES = np.array([1200, 1450, 1730, 1940, 2310])


def spectra(n_samples: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Return absorbance spectra and the concentrations of their five bands."""
    rng = np.random.default_rng(seed)
    concentrations = rng.dirichlet(np.full(len(CENTRES), 2.0), size=n_samples)
    bands = np.exp(-0.5 * ((AXIS - CENTRES[:, None]) / 60) ** 2)
    baseline = rng.normal(0, 0.02, (n_samples, 1)) + rng.normal(0, 0.02, (n_samples, 1)) * np.linspace(-1, 1, len(AXIS))
    return concentrations @ bands + baseline + rng.normal(0, 0.003, (n_samples, len(AXIS))), concentrations


def _dataset(x: np.ndarray, y: np.ndarray, task: str, train_ratio: float) -> SpectroDataset:
    dataset = SpectroDataset(f"spectra_{task}")
    headers = [str(value) for value in AXIS]
    n_train = int(len(x) * train_ratio)
    dataset.add_samples(x[:n_train], {"partition": "train"}, headers=headers, header_unit="nm")
    dataset.add_samples(x[n_train:], {"partition": "test"}, headers=headers, header_unit="nm")
    dataset.add_targets(y)
    return dataset


def regression_dataset(n_samples: int, seed: int = 42, *, n_targets: int = 1, train_ratio: float = 0.8) -> SpectroDataset:
    """Return a dataset whose targets are linear in the first concentrations."""
    x, concentrations = spectra(n_samples, seed)
    y = 10 + 40 * concentrations[:, :n_targets]
    return _dataset(x, y, "regression", train_ratio)


def classification_dataset(n_samples: int, n_classes: int = 2, seed: int = 42, *, train_ratio: float = 0.8) -> SpectroDataset:
    """Return a dataset with balanced classes, from the level of the first concentration."""
    x, concentrations = spectra(n_samples, seed)
    rank = np.argsort(np.argsort(concentrations[:, 0]))
    return _dataset(x, rank * n_classes // n_samples, "classification", train_ratio)
