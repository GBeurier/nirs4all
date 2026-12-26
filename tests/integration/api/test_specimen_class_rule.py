"""Class of a specimen that was scanned several times: the vote of its scans, or their mean probability."""

import json
from pathlib import Path

import numpy as np
import pytest
from n4m import roles
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold, ShuffleSplit
from sklearn.neighbors import KNeighborsClassifier

import nirs4all
from nirs4all.data import SpectroDataset

TRAIN, TEST = slice(0, 88), slice(88, 120)
PLANT = np.repeat(np.arange(30), 4)
_RNG = np.random.default_rng(5)
CLASS = np.r_[_RNG.permutation(np.arange(22) % 3), _RNG.permutation(np.arange(8) % 3)][PLANT]
X = _RNG.normal(size=(120, 8))
X[:, :3] += np.eye(3)[CLASS]


def _dataset(method: str | None) -> SpectroDataset:
    data = SpectroDataset("plants")
    for partition, rows in (("train", TRAIN), ("test", TEST)):
        data.add_samples(X[rows], {"partition": partition})
        data.add_targets(CLASS[rows])
        data.add_metadata(np.array([f"p{plant:02d}" for plant in PLANT[rows]], dtype=object).reshape(-1, 1), headers=["plant"])
    data.set_repetition("plant")
    data.set_aggregate("plant")
    if method:
        data.set_aggregate_method(method)
    return data


def test_the_median_of_class_labels_is_refused(tmp_path: Path) -> None:
    """In 1.10.0 a tie between classes 0 and 1 became 0.5, which is no class."""
    with pytest.raises(ValueError, match="classes have no median; write the method `vote` or `mean`"):
        nirs4all.run([GroupKFold(3), KNeighborsClassifier(3)], _dataset("median"), workspace_path=tmp_path, verbose=0, save_charts=False)
