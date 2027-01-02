"""One file cannot give the targets of the training rows and of the test rows."""
import numpy as np
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

import nirs4all


def _write(path, values):
    np.savetxt(path, values, delimiter=";", header=";".join(str(column) for column in range(values.shape[1])), comments="")
    return str(path)


def _run(folder, extra):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 4))
    y = X[:, :1] * 3 + X[:, 1:2]
    train, test = slice(0, 30), slice(30, 60)
    source = {"name": "nir", "train_x": _write(folder / "x_train.csv", X[train]), "test_x": _write(folder / "x_test.csv", X[test])}
    files = {"train": _write(folder / "y_train.csv", y[train]), "test": _write(folder / "y_test.csv", y[test])}
    data = {"sources": [source], **extra(files)}
    with nirs4all.run([KFold(3), {"model": LinearRegression()}], data, workspace_path=folder / "ws", save_charts=False, verbose=0) as result:
        return result.best.score(partition="test")


def _by_partition(files):
    return [{"path": path, "partition": partition} for partition, path in files.items()]


def test_test_rows_do_not_get_the_targets_of_the_training_rows(tmp_path):
    assert _run(tmp_path, lambda files: {"targets": _by_partition(files)}) == pytest.approx(0, abs=1e-5)
    with pytest.raises(ValueError, match="train_y and test_y are the same file"):
        _run(tmp_path, lambda files: {"targets": {"path": files["train"]}})
    with pytest.raises(ValueError, match="train_group and test_group are the same file"):
        _run(tmp_path, lambda files: {"targets": _by_partition(files), "metadata": {"path": files["train"]}})
