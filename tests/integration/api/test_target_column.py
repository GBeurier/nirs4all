"""``target_column`` names the target inside the feature file. The target is never a feature."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data import DatasetConfigs

RNG = np.random.default_rng(7)
X = RNG.normal(size=(30, 6)) + 5
Y = X[:, 0] * 2 + RNG.normal(size=30) * 0.2
AXIS = [str(1000 + 10 * index) for index in range(6)]
QUIET = {"verbose": 0, "save_artifacts": False, "save_charts": False}


def table(folder, name: str = "all.csv", **columns) -> str:
    frame = pd.DataFrame(X, columns=AXIS)
    for column, values in (columns or {"protein": Y}).items():
        frame.insert(3, column, values)
    path = folder / name
    if name.endswith(".csv"):
        frame.to_csv(path, sep=";", index=False)
    elif name.endswith(".xlsx"):
        pytest.importorskip("openpyxl")
        frame.to_excel(path, index=False)
    else:
        pytest.importorskip("pyarrow")
        frame.to_parquet(path)
    return str(path)


@pytest.mark.parametrize("where", ["global_params", "train_x_params", None])
@pytest.mark.parametrize("name", ["all.csv", "all.xlsx", "all.parquet"])
def test_the_named_column_is_the_target(tmp_path, name, where):
    option = {"target_column": "protein"}
    config = {"train_x": table(tmp_path, name), **(option if where is None else {where: option})}
    data = DatasetConfigs(config).get_dataset_at(0)
    np.testing.assert_allclose(data.x({}), X, rtol=1e-6)
    np.testing.assert_allclose(np.ravel(data.y({})), Y, rtol=1e-6)
    assert data.headers(0) == AXIS
    result = nirs4all.run([KFold(5), {"model": Ridge()}], DatasetConfigs(config), **QUIET)
    x = X.astype(np.float32)
    errors = [Y[val] - Ridge().fit(x[train], Y[train]).predict(x[val]) for train, val in KFold(5).split(x)]
    assert result.cv_best_score == pytest.approx(np.sqrt(np.mean(np.concatenate(errors) ** 2)), rel=1e-5)


def test_text_classes_can_be_the_target(tmp_path):
    classes = np.where(Y > np.median(Y), "high", "low")
    data = DatasetConfigs({"train_x": table(tmp_path, variety=classes), "global_params": {"target_column": "variety"}}).get_dataset_at(0)
    codes = np.ravel(data.y({}))
    np.testing.assert_array_equal(codes == codes[0], classes == classes[0])
    assert data.x({}).shape == (30, 6)


def test_the_target_is_not_a_feature_of_any_source_or_of_the_same_file(tmp_path):
    path = table(tmp_path)
    option = {"global_params": {"target_column": "protein"}}
    assert DatasetConfigs({"train_x": path, "train_y": path, **option}).get_dataset_at(0).x({}).shape == (30, 6)
    assert DatasetConfigs({"train_x": [path, path], **option}).get_dataset_at(0).x({}).shape == (30, 12)


def test_one_column_of_a_separate_target_file(tmp_path):
    pd.DataFrame({"fat": Y * 3, "protein": Y}).to_csv(tmp_path / "y.csv", sep=";", index=False)
    pd.DataFrame(X, columns=AXIS).to_csv(tmp_path / "x.csv", sep=";", index=False)
    config = {"train_x": str(tmp_path / "x.csv"), "train_y": str(tmp_path / "y.csv"), "global_params": {"target_column": "protein"}}
    np.testing.assert_allclose(np.ravel(DatasetConfigs(config).get_dataset_at(0).y({})), Y, rtol=1e-6)


def test_an_unknown_name_is_refused_with_the_names_of_the_file(tmp_path):
    with pytest.raises(ValueError, match=r"target_column 'fat' is not in .*protein"):
        DatasetConfigs({"train_x": table(tmp_path), "global_params": {"target_column": "fat"}}).get_dataset_at(0)
    with pytest.raises(ValueError, match="not with both"):
        DatasetConfigs({"train_x": table(tmp_path), "train_y_filter": [0], "global_params": {"target_column": "protein"}}).get_dataset_at(0)


def test_an_array_without_names_warns_and_keeps_its_columns(tmp_path):
    np.savez(tmp_path / "x.npz", X)
    with pytest.warns(UserWarning, match="has no column names"):
        data = DatasetConfigs({"train_x": str(tmp_path / "x.npz"), "global_params": {"target_column": "protein"}}).get_dataset_at(0)
    assert data.x({}).shape == (30, 6)


def test_a_run_on_a_file_without_a_declared_target_says_what_to_declare(tmp_path):
    with pytest.raises(ValueError, match="target_column"):
        nirs4all.run([KFold(5), {"model": Ridge()}], table(tmp_path), **QUIET)
