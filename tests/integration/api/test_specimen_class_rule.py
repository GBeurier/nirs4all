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


def test_the_median_of_class_labels_is_their_vote(tmp_path: Path) -> None:
    """The run keeps its scores. In 1.10.0 a tie between classes 0 and 1 became 0.5, which is no class."""
    recipe = [GroupKFold(3), KNeighborsClassifier(3)]
    with nirs4all.run(recipe, _dataset("mean"), workspace_path=tmp_path / "mean", refit=True, verbose=0, save_charts=False) as result:
        expected = result.predictions.to_dicts()
    with (
        pytest.warns(UserWarning, match="Class labels have no median"),
        nirs4all.run(recipe, _dataset("median"), workspace_path=tmp_path / "median", refit=True, verbose=0, save_charts=False) as result,
    ):
        rows = result.predictions.to_dicts()
    assert any(row["fold_id"] == "final_agg" for row in rows)
    for row, vote in zip(rows, expected, strict=True):
        assert (row["fold_id"], row["partition"]) == (vote["fold_id"], vote["partition"])
        np.testing.assert_array_equal(row["y_pred"], vote["y_pred"])
        assert row["scores"] == vote["scores"]
