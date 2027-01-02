"""Class targets added in parts give the classes of the targets added at once."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

import nirs4all
from nirs4all.data import SpectroDataset
from tests._core_reads import numbers

LEVEL = {"a": 0.0, "b": 2.0, "c": 4.0, "d": 6.0}
SPECTRA = np.random.default_rng(3).normal(size=(60, 5))


def _dataset(parts, test=None):
    dataset, start = SpectroDataset("parts"), 0
    for partition, labels in [*(("train", part) for part in parts), *([("test", test)] if test is not None else [])]:
        labels = np.asarray(labels)
        level = np.array([LEVEL[value] if isinstance(value, str) else value for value in labels.tolist()])
        dataset.add_samples(SPECTRA[start:start + len(labels)] + level[:, None], {"partition": partition})
        dataset.add_targets(labels)
        start += len(labels)
    return dataset


PARTS = {
    "a class number between the first ones": [[1, 3] * 9, [1, 2] * 9],
    "a class name between the first ones": [["a", "c"] * 9, ["a", "b"] * 9],
    "two parts with a new class each": [["a", "b"] * 6, ["c"] * 9, ["d"] * 9],
    "a first part with one class": [["b"] * 9, ["a"] * 9, ["c"] * 9],
    "a first part with one class number": [[5] * 9, [7, 9] * 9],
}


@pytest.mark.parametrize("parts", PARTS.values(), ids=PARTS)
def test_parts_give_the_run_of_one_piece(tmp_path, parts):
    def run(name, pieces):
        dataset = _dataset(pieces)
        path = tmp_path / name
        with nirs4all.run([StratifiedKFold(3), {"model": LogisticRegression()}], dataset, verbose=0, save_charts=False, workspace_path=path) as result:
            assert result.best.run
            predicted = nirs4all.predict(result.export(tmp_path / f"{name}.n4a"), dataset.x({})).predicted
            return dataset, result.best.score(), np.ravel(numbers(predicted)).tolist()

    whole, whole_score, whole_labels = run("whole", [np.concatenate(parts)])
    split, score, labels = run("split", parts)
    codes = np.unique(np.concatenate(parts), return_inverse=True)[1]
    np.testing.assert_array_equal(np.ravel(split.y({})), codes)
    np.testing.assert_array_equal(np.ravel(whole.y({})), codes)
    assert split.task_type == whole.task_type and split.num_classes == len(set(codes.tolist()))
    assert (score, labels) == (whole_score, whole_labels)
    assert set(labels) == set(np.concatenate(parts).tolist())


def test_a_class_of_the_test_rows_only_does_not_renumber_the_training_classes():
    dataset = _dataset([["a", "c"] * 6], test=["b", "a", "d", "c"])
    np.testing.assert_array_equal(np.ravel(dataset.y({"partition": "train"})), [0, 1] * 6)
    np.testing.assert_array_equal(np.ravel(dataset.y({"partition": "test"})), [2, 0, 3, 1])


def test_measured_targets_keep_their_values():
    dataset = _dataset([[0.5, 1.25, 3.0], [4.0, 5.0, 6.0]])
    assert dataset.is_regression
    np.testing.assert_array_equal(np.ravel(dataset.y({})), [0.5, 1.25, 3.0, 4.0, 5.0, 6.0])
