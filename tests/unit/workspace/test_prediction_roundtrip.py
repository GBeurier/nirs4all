"""A workspace gives back exactly the rows, the folds and the targets of a run."""

from pathlib import Path

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold

import nirs4all
from nirs4all.data import SpectroDataset
from nirs4all.workspace import open_workspace

N_TRAIN = 30
N_ROWS = 38


def _spectra() -> np.ndarray:
    """Return spectra in float64, the precision a dataset keeps."""
    return np.random.default_rng(71).normal(size=(N_ROWS, 5))


def _problem(name: str):
    """Return targets, splitter, estimator and specimen labels of one profile."""
    x = _spectra()
    signal = 2.0 * x[:, 0].astype(float) - x[:, 3]
    groups = np.array([f"plant-{i // 2:02d}" for i in range(N_ROWS)])
    if name == "regression":
        # A large baseline does not survive a float32 round trip.
        return signal + 123456.789, KFold(3, shuffle=True, random_state=1), Ridge(alpha=0.5), groups
    if name == "multi_target":
        return np.column_stack([signal, 100.0 * x[:, 1], x[:, 2] - 7.0]).astype(float), KFold(3), PLSRegression(2), groups
    if name == "grouped":
        return signal, GroupKFold(3), Ridge(alpha=0.5), groups
    if name == "text_classes":
        labels = np.array(["thé \U0001f33f", "blé dur", "42"])
        return labels[np.digitize(signal, [-1.0, 1.0])], StratifiedKFold(3), LogisticRegression(), groups
    labels = np.array([(1 << 53) - 1, -7], dtype=np.int64)
    return labels[(signal > 0).astype(int)], StratifiedKFold(3), LogisticRegression(), groups


def _dataset(name: str, y: np.ndarray, groups: np.ndarray) -> SpectroDataset:
    x = _spectra()
    dataset = SpectroDataset(name)
    dataset.set_task_type("classification" if name.endswith("classes") else "regression")
    dataset.add_samples(x[:N_TRAIN], {"partition": "train"})
    dataset.add_samples(x[N_TRAIN:], {"partition": "test"})
    dataset.add_targets(y)
    dataset.add_metadata(groups[:, None], headers=["plant"])
    if name == "grouped":
        dataset.set_repetition("plant")
    return dataset


@pytest.mark.parametrize("name", ["regression", "multi_target", "grouped", "text_classes", "large_classes"])
def test_the_workspace_gives_back_the_rows_of_the_run(tmp_path: Path, name: str) -> None:
    y, splitter, estimator, groups = _problem(name)
    steps = [splitter, clone(estimator)]
    result = nirs4all.run(steps, _dataset(name, y, groups), workspace_path=tmp_path, random_state=3, save_charts=False, verbose=0)
    with open_workspace(tmp_path) as workspace:
        stored = workspace.predictions(result.best["run_id"]).to_dicts()
    live = result.predictions.to_dicts()
    assert len(stored) == len(live) > 0
    for kept, row in zip(stored, live, strict=True):
        assert kept["fold_id"] == row["fold_id"] and kept["partition"] == row["partition"]
        np.testing.assert_array_equal(kept["y_pred"], row["y_pred"])
        np.testing.assert_array_equal(kept["y_true"], row["y_true"])
    for number, (_, held_out) in enumerate(splitter.split(y[:N_TRAIN], y[:N_TRAIN], groups[:N_TRAIN])):
        row = next(row for row in stored if row["partition"] == "val" and row["fold_id"] == f"fold{number}")
        order = np.argsort(row["sample_indices"])
        np.testing.assert_array_equal(np.sort(row["sample_indices"]), held_out)
        truth = np.squeeze(np.asarray(row["y_true"])[order])
        if name == "text_classes":  # The rows hold the numbers of the classes.
            truth = np.asarray(row["class_names"])[truth.astype(int)]
        np.testing.assert_array_equal(truth, y[held_out])


def test_training_on_every_row_gives_a_final_model_without_score(tmp_path: Path) -> None:
    x = np.array([[31.0], [30.1], [33.0], [35.0], [36.0], [37.0]])
    result = nirs4all.run([KFold(2), {"model": PLSRegression(1), "name": "identity"}], (x, x.ravel()), workspace_path=tmp_path, save_charts=False, verbose=0)
    (final,) = result.filter(fold_id="final")
    assert final["partition"] == "train"
    assert result.final["model_name"] == final["model_name"] == "identity"
    assert np.isnan(result.final_score)
