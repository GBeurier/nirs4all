"""The table that the root of a dataset configuration declares is the one that is read for the features."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data import DatasetConfigs

RNG = np.random.default_rng(5)
X = RNG.normal(size=(24, 6)) + 5
Y = X[:, 0] * 2 + RNG.normal(size=24) * 0.2
OTHER = RNG.normal(size=(24, 6))


def table(folder, name: str) -> str:
    path = folder / name
    frames = {"other": pd.DataFrame(OTHER), "spectra": pd.DataFrame(X)}
    if name.endswith(".npz"):
        np.savez(path, other=OTHER, spectra=X)
    elif name.endswith(".mat"):
        from scipy.io import savemat

        savemat(path, {"other": OTHER, "reflectance": X})
    elif name.endswith(".xlsx"):
        pytest.importorskip("openpyxl")
        with pd.ExcelWriter(path) as book:
            for sheet, frame in frames.items():
                frame.to_excel(book, sheet_name=sheet, index=False)
    else:
        import zipfile

        with zipfile.ZipFile(path, "w") as archive:
            for member, frame in frames.items():
                archive.writestr(f"{member}.csv", frame.to_csv(sep=";", index=False))
    return str(path)


@pytest.mark.parametrize(("name", "option", "value"), [
    ("a.npz", "key", "spectra"), ("a.mat", "variable", "reflectance"), ("a.xlsx", "sheet_name", "spectra"), ("a.zip", "member", "spectra.csv"),
])
def test_the_declared_table_is_read(tmp_path, name, option, value):
    pd.DataFrame({"protein": Y}).to_csv(tmp_path / "y.csv", index=False)
    config = {"train_x": table(tmp_path, name), "train_y": str(tmp_path / "y.csv"), option: value}
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        data = DatasetConfigs(config).get_dataset_at(0)
    np.testing.assert_allclose(data.x({}), X, rtol=1e-6)
    result = nirs4all.run([KFold(4), {"model": Ridge()}], DatasetConfigs(config), verbose=0, save_artifacts=False, save_charts=False)
    x = X.astype(np.float32)
    errors = [Y[val] - Ridge().fit(x[train], Y[train]).predict(x[val]) for train, val in KFold(4).split(x)]
    assert result.cv_best_score == pytest.approx(np.sqrt(np.mean(np.concatenate(errors) ** 2)), rel=1e-5)


def test_a_setting_of_the_file_wins_and_other_formats_ignore_the_option(tmp_path):
    archive = table(tmp_path, "a.npz")
    data = DatasetConfigs({"train_x": archive, "train_y": Y, "key": "other", "train_x_params": {"key": "spectra"}}).get_dataset_at(0)
    np.testing.assert_allclose(data.x({}), X, rtol=1e-6)
    pd.DataFrame(X).to_csv(tmp_path / "x.csv", sep=";", index=False)
    data = DatasetConfigs({"train_x": [archive, str(tmp_path / "x.csv")], "train_y": Y, "key": "spectra"}).get_dataset_at(0)
    for source in data.x({}, concat_source=False):
        np.testing.assert_allclose(source, X, rtol=1e-6)


def test_the_target_file_declares_its_own_table(tmp_path):
    np.savez(tmp_path / "y.npz", protein=Y)
    config = {"train_x": table(tmp_path, "a.npz"), "train_y": str(tmp_path / "y.npz"), "key": "spectra"}
    data = DatasetConfigs(config).get_dataset_at(0)
    np.testing.assert_allclose(data.x({}), X, rtol=1e-6)
    np.testing.assert_allclose(np.ravel(data.y({})), Y, rtol=1e-6)
    # One file for both: `key` names the spectra, which are never the targets.
    np.savez(tmp_path / "all.npz", protein=Y, spectra=X)
    config |= {"train_x": str(tmp_path / "all.npz"), "train_y": str(tmp_path / "all.npz")}
    with pytest.raises(ValueError, match="several arrays: protein, spectra"):
        DatasetConfigs(config).get_dataset_at(0)
    data = DatasetConfigs({**config, "train_y_params": {"key": "protein"}}).get_dataset_at(0)
    np.testing.assert_allclose(np.ravel(data.y({})), Y, rtol=1e-6)


def test_a_sheet_holds_the_spectra_and_the_targets(tmp_path):
    pytest.importorskip("openpyxl")
    with pd.ExcelWriter(tmp_path / "all.xlsx") as book:
        pd.DataFrame(OTHER).to_excel(book, sheet_name="other", index=False)
        pd.DataFrame(np.c_[Y, X]).to_excel(book, sheet_name="lab", index=False)
    file = str(tmp_path / "all.xlsx")
    data = DatasetConfigs({"train_x": file, "train_x_filter": list(range(1, 7)), "train_y": file, "train_y_filter": [0], "sheet_name": "lab"}).get_dataset_at(0)
    np.testing.assert_allclose(data.x({}), X, rtol=1e-6)
    np.testing.assert_allclose(np.ravel(data.y({})), Y, rtol=1e-6)
