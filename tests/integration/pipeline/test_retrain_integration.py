"""Train, export, predict and train again, from folders of files."""

import zipfile

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import ShuffleSplit
from sklearn.preprocessing import MinMaxScaler

import nirs4all
from nirs4all.data import DatasetConfigs
from tests.fixtures.data_generators import TestDataManager

SPLIT = ShuffleSplit(n_splits=2, test_size=0.25, random_state=42)
SMOOTH = roles.SavitzkyGolay(window_length=11, polyorder=3, mode="interp")


@pytest.fixture
def folders():
    """Two datasets of the same kind: one to train, one to train again."""
    manager = TestDataManager()
    manager.create_regression_dataset("train")
    manager.create_regression_dataset("again")
    yield {name: str(manager.get_temp_directory() / name) for name in ("train", "again")}
    manager.cleanup()


@pytest.fixture
def trained(folders):
    recipe = [MinMaxScaler(), {"y_processing": MinMaxScaler()}, roles.SNV(), SPLIT, {"model": PLSRegression(n_components=5), "name": "PLS_5"}]
    return nirs4all.run(recipe, DatasetConfigs(folders["train"]), verbose=0)


def _new_rows(folder: str) -> DatasetConfigs:
    return DatasetConfigs({"test_x": f"{folder}/Xval.csv.gz"})


def test_full_retrain(folders, trained):
    again = nirs4all.retrain(trained, DatasetConfigs(folders["again"]), mode="full")
    assert again.num_predictions > 0
    assert 0 < again.top(n=1)[0]["val_score"] < np.inf


def test_transfer_keeps_the_preprocessing(folders, trained):
    moved = nirs4all.retrain(trained, DatasetConfigs(folders["again"]), mode="transfer")
    assert np.isfinite(nirs4all.predict(moved, _new_rows(folders["train"])).values).all()


def test_transfer_with_a_new_model(folders, trained):
    moved = nirs4all.retrain(trained, DatasetConfigs(folders["again"]), mode="transfer", new_model=RandomForestRegressor(n_estimators=10, random_state=42))
    rows = _new_rows(folders["train"])
    assert not np.allclose(nirs4all.predict(moved, rows).values, nirs4all.predict(trained, rows).values)


def test_full_retrain_from_a_file(folders, trained, tmp_path):
    path = trained.export(tmp_path / "model.n4a")
    assert nirs4all.retrain(path, DatasetConfigs(folders["again"])).num_predictions > 0


def test_transfer_from_a_file(folders, trained, tmp_path):
    path = trained.export(tmp_path / "model.n4a")
    moved = nirs4all.retrain(path, DatasetConfigs(folders["again"]), mode="transfer")
    assert np.isfinite(nirs4all.predict(moved, _new_rows(folders["train"])).values).all()


def test_retrain_with_feature_augmentation(folders):
    recipe = [MinMaxScaler(), {"feature_augmentation": [roles.SNV(), SMOOTH]}, SPLIT, {"model": PLSRegression(n_components=5)}]
    result = nirs4all.run(recipe, DatasetConfigs(folders["train"]), verbose=0)
    assert nirs4all.retrain(result, DatasetConfigs(folders["again"]), mode="full").num_predictions > 0


def test_the_file_is_a_zip_archive(trained, tmp_path):
    path = trained.export(tmp_path / "model.n4a")
    assert path.suffix == ".n4a"
    assert zipfile.is_zipfile(path)


@pytest.mark.parametrize("steps", [
    [{"y_processing": MinMaxScaler()}, SMOOTH],
    [{"feature_augmentation": [roles.SNV(), SMOOTH]}],
    [{"y_processing": MinMaxScaler()}, {"feature_augmentation": [roles.SNV(), SMOOTH]}],
], ids=["scaled target", "feature augmentation", "both"])
def test_the_file_predicts_as_the_result(folders, tmp_path, steps):
    """The scaling of the target once went to the spectra when a file predicted."""
    result = nirs4all.run([MinMaxScaler(), *steps, SPLIT, {"model": PLSRegression(n_components=5)}], DatasetConfigs(folders["train"]), verbose=0)
    rows = _new_rows(folders["train"])
    from_file = nirs4all.predict(result.export(tmp_path / "model.n4a"), rows).values
    assert len(from_file) and np.isfinite(from_file).all()
    np.testing.assert_allclose(from_file, nirs4all.predict(result, rows).values, rtol=1e-9)
