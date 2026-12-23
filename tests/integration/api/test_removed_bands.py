"""A model never reads other bands than those it was trained on after ``na_policy='remove_feature'``.

The target is a known sum of band values, and the expected predictions come from scikit-learn on
columns selected by band name.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data import DatasetConfigs
from nirs4all.data.dataset import SpectroDataset

COEFFICIENTS = {"1000": 100.0, "1100": 400.0, "1200": -250.0, "1300": 0.0, "1400": 150.0}
REMOVE = {"na_policy": "remove_feature"}
REFUSED = r"does not hold the bands of the model in source 0.*training: 1300; new: 1100.*Column 2 is 1100 in the training data and 1200 in the new data"

pytestmark = pytest.mark.filterwarnings("ignore:remove_feature policy removed")


def _cohort(rows, seed):
    """Spectra near band / 1000, and their target."""
    noise = np.random.default_rng(seed).uniform(-0.02, 0.02, (rows, len(COEFFICIENTS)))
    frame = pd.DataFrame(np.array([float(band) for band in COEFFICIENTS]) / 1000 + noise, columns=list(COEFFICIENTS))
    return frame, sum(value * frame[band] for band, value in COEFFICIENTS.items()).to_numpy()


TRAIN, TRAIN_Y = _cohort(24, 1)
NEW, NEW_Y = _cohort(8, 2)


def _file(path, frame, gap=None):
    frame = frame.copy()
    if gap is not None:
        frame.loc[[1, 4], gap] = np.nan
    frame.to_csv(path, sep=";", index=False)
    return str(path)


def _data(folder, partition, frame, y=None, gap=None):
    config = {f"{partition}_x": _file(folder / f"{partition}_{gap}_x.csv", frame, gap)}
    if y is not None:
        config[f"{partition}_y"] = _file(folder / f"{partition}_y.csv", pd.DataFrame({"y": y}))
    return config


def _new(folder, gap=None, frame=NEW):
    return {**_data(folder, "test", frame, gap=gap), "global_params": REMOVE}


def _expected(without, estimator=None):
    """An independent fit on the bands that remain, selected by name."""
    bands = [band for band in COEFFICIENTS if band != without]
    model = (estimator or LinearRegression()).fit(TRAIN[bands].to_numpy(), TRAIN_Y)
    return model.predict(NEW[bands].to_numpy())


def _run(dataset, folder, **options):
    pipeline = [StandardScaler(), KFold(3), {"model": LinearRegression()}]
    return nirs4all.run(pipeline, dataset, workspace_path=folder / "workspace", save_charts=False, verbose=0, **options)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """A model whose training file has a gap in band 1300: the live result and its archive."""
    folder = tmp_path_factory.mktemp("trained")
    result = _run({**_data(folder, "train", TRAIN, TRAIN_Y, "1300"), "global_params": REMOVE}, folder)
    yield result, str(result.export(folder / "model.n4a"))
    result.close()


def test_run_refuses_a_test_file_that_lost_another_band(tmp_path):
    dataset = {**_data(tmp_path, "train", TRAIN, TRAIN_Y, "1300"), **_data(tmp_path, "test", NEW, NEW_Y, "1100"), "global_params": REMOVE}
    with pytest.raises(ValueError, match=r"different bands in the train and test data.*train: 1300; test: 1100"):
        _run(dataset, tmp_path)


def test_run_with_the_same_gap_in_both_files_predicts_from_the_remaining_bands(tmp_path):
    dataset = {**_data(tmp_path, "train", TRAIN, TRAIN_Y, "1300"), **_data(tmp_path, "test", NEW, NEW_Y, "1300"), "global_params": REMOVE}
    with _run(dataset, tmp_path) as result:
        final = [row for row in result.predictions.filter_predictions(partition="test", load_arrays=True) if row["fold_id"] == "final"]
        np.testing.assert_allclose(np.ravel(final[0]["y_pred"]), _expected("1300"), atol=1e-3)
    np.testing.assert_allclose(_expected("1300"), NEW_Y, atol=1e-6)


@pytest.mark.parametrize("source", ["archive", "row", "chain"])
def test_predict_reads_the_training_bands_or_refuses(trained, tmp_path, source):
    result, archive = trained
    model = {
        "archive": {"model": archive}, "row": {"model": result.best},
        "chain": {"chain_id": result.best["chain_id"], "workspace_path": Path(archive).parent / "workspace"},
    }[source]
    predicted = nirs4all.predict(data=_new(tmp_path, "1300"), **model)
    np.testing.assert_allclose(np.ravel(predicted.y_pred), _expected("1300"), atol=1e-3)
    with pytest.raises(ValueError, match=REFUSED):
        nirs4all.predict(data=_new(tmp_path, "1100"), **model)


def test_predict_compares_the_bands_and_not_the_way_they_were_removed(trained, tmp_path):
    _, archive = trained
    without = nirs4all.predict(archive, _new(tmp_path, frame=NEW.drop(columns="1300")))
    np.testing.assert_allclose(np.ravel(without.y_pred), _expected("1300"), atol=1e-3)
    with pytest.raises(ValueError, match="training: 1300; new: none.*training data keeps 4 columns and the new data 5"):
        nirs4all.predict(archive, _new(tmp_path))


def test_predict_with_an_array_without_band_names_warns(trained):
    _, archive = trained
    with pytest.warns(UserWarning, match="cannot check the bands of source 0"):
        predicted = nirs4all.predict(archive, NEW.drop(columns="1300").to_numpy())
    np.testing.assert_allclose(np.ravel(predicted.y_pred), _expected("1300"), atol=1e-3)


def test_a_model_trained_on_a_file_without_a_band_checks_new_gaps(tmp_path):
    """The training file never held band 1300, so nothing was removed from it."""
    with _run({**_data(tmp_path, "train", TRAIN.drop(columns="1300"), TRAIN_Y), "global_params": REMOVE}, tmp_path) as result:
        archive = str(result.export(tmp_path / "model.n4a"))
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, _new(tmp_path, "1300")).y_pred), _expected("1300"), atol=1e-3)
    with pytest.raises(ValueError, match="training: none; new: 1100"):
        nirs4all.predict(archive, _new(tmp_path, "1100"))


def test_an_archive_without_recorded_bands_warns(trained, tmp_path, monkeypatch):
    """Archives of nirs4all 1.10.0 hold no training bands."""
    from nirs4all.pipeline.dagml import general_archive

    _, archive = trained
    load = general_archive.load_general_archive

    def load_earlier(*args, **kwargs):
        loaded = load(*args, **kwargs)
        assert loaded["manifest"]["training_bands"][0]["removed"] == [[3, "1300"]]
        return {**loaded, "manifest": {key: value for key, value in loaded["manifest"].items() if key != "training_bands"}}

    monkeypatch.setattr(general_archive, "load_general_archive", load_earlier)
    with pytest.warns(UserWarning, match=r"removed bands from the new data \(1300\).*are not recorded"):
        predicted = nirs4all.predict(archive, _new(tmp_path, "1300"))
    np.testing.assert_allclose(np.ravel(predicted.y_pred), _expected("1300"), atol=1e-3)


@pytest.mark.filterwarnings("ignore:.*first row holds only numbers")
def test_files_without_a_header_are_matched_by_the_removed_position(tmp_path):
    """The first row is read as column names, but its values name no band: the same gap keeps predicting."""
    def shuffled(folder, partition, frame, y=None, gap=None):
        # Bands in an order that rules out a spectral axis, and a first row of numbers.
        folder.mkdir()
        config = _data(folder, partition, frame[["1200", "1000", "1400", "1300", "1100"]], y, gap)
        path = Path(config[f"{partition}_x"])
        path.write_text("".join(path.read_text().splitlines(keepends=True)[1:]))
        return {**config, "global_params": REMOVE}

    # The row lost as column names has its target removed too.
    with _run(shuffled(tmp_path / "train", "train", TRAIN, TRAIN_Y[1:], "1300"), tmp_path) as result:
        archive = str(result.export(tmp_path / "model.n4a"))
    bands = ["1200", "1000", "1400", "1100"]
    expected = LinearRegression().fit(TRAIN[bands][1:], TRAIN_Y[1:]).predict(NEW[bands][1:])
    predicted = nirs4all.predict(archive, shuffled(tmp_path / "same", "test", NEW, gap="1300"))
    np.testing.assert_allclose(np.ravel(predicted.y_pred), expected, atol=1e-3)
    with pytest.raises(ValueError, match="does not hold the bands of the model"):
        nirs4all.predict(archive, shuffled(tmp_path / "other", "test", NEW, gap="1100"))


def test_session_predict_checks_the_bands(tmp_path):
    with nirs4all.session(pipeline=[KFold(3), {"model": LinearRegression()}], name="bands", workspace_path=tmp_path / "workspace", verbose=0) as session:
        session.run({**_data(tmp_path, "train", TRAIN, TRAIN_Y, "1300"), "global_params": REMOVE})
        np.testing.assert_allclose(np.ravel(session.predict(_new(tmp_path, "1300")).y_pred), _expected("1300"), atol=1e-3)
        with pytest.raises(ValueError, match=REFUSED):
            session.predict(_new(tmp_path, "1100"))


def test_explain_checks_the_bands(trained, tmp_path):
    with pytest.raises(ValueError, match=REFUSED):
        nirs4all.explain(trained[1], _new(tmp_path, "1100"), n_samples=4, verbose=0)


def test_transfer_checks_the_bands_of_the_frozen_preprocessing(trained, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    target = {gap: {**_data(tmp_path, "train", NEW, NEW_Y, gap), "global_params": REMOVE} for gap in ("1300", "1100")}
    with pytest.raises(ValueError, match=REFUSED):
        nirs4all.retrain(trained[1], target["1100"], mode="transfer", engine="dag-ml")
    nirs4all.retrain(trained[1], target["1300"], mode="transfer", engine="dag-ml").close()
    # A full retraining fits every step again, so it may use other bands.
    nirs4all.retrain(trained[1], target["1100"], mode="full", engine="dag-ml").close()


@pytest.mark.parametrize("source", ["predictor_bundle", "predictor_result"])
def test_calibration_checks_the_bands(trained, tmp_path, source):
    result, archive = trained
    calibration = {"dataset": {**_data(tmp_path, "train", NEW, NEW_Y, "1100"), "global_params": REMOVE}, "selector": {}, "sample_ids": [f"s{row}" for row in range(8)]}
    with pytest.raises(ValueError, match=REFUSED):
        nirs4all.calibrate({**calibration, source: archive if source == "predictor_bundle" else result}, y_pred=[0.0], prediction_sample_ids=["new"], coverage=0.8)


def _tune(folder, score_gap):
    def cohort(name, frame, y, gap):
        (folder / name).mkdir()
        return {"dataset": {**_data(folder / name, "train", frame, y, gap), "global_params": REMOVE}, "selector": {"partition": "train"}}

    return nirs4all.run(
        [{"model": Ridge()}], cohort("fit", TRAIN, TRAIN_Y, "1300"), engine="dag-ml", verbose=0,
        tuning={
            "engine": "optuna", "space": {"alpha": [1e-6, 1.0]}, "sampler": "grid", "n_trials": 2, "metric": "rmse", "direction": "minimize",
            "score_data": cohort("score", NEW, NEW_Y, score_gap),
        },
    )


def test_tuning_checks_the_bands_of_the_score_data(tmp_path):
    pytest.importorskip("optuna")
    (tmp_path / "same").mkdir()
    (tmp_path / "other").mkdir()
    result = _tune(tmp_path / "same", "1300")
    expected = np.sqrt(np.mean((_expected("1300", Ridge(alpha=1e-6)) - NEW_Y) ** 2))
    assert result.tuning_best_value == pytest.approx(expected, abs=1e-3)
    with pytest.raises(ValueError, match=REFUSED):
        _tune(tmp_path / "other", "1100")


def test_complete_files_store_their_bands_without_a_warning(tmp_path):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with _run(_data(tmp_path, "train", TRAIN, TRAIN_Y), tmp_path) as result:
            predicted = nirs4all.predict(str(result.export(tmp_path / "model.n4a")), _new(tmp_path))
    np.testing.assert_allclose(np.ravel(predicted.y_pred), _expected(None), atol=1e-3)
    assert not [item for item in caught if "matched by position" in str(item.message)]


def test_loaded_dataset_keeps_its_bands_through_predict(trained, tmp_path):
    dataset = DatasetConfigs(_new(tmp_path, "1100")).get_dataset_at(0)
    assert isinstance(dataset, SpectroDataset)
    with pytest.raises(ValueError, match=REFUSED):
        nirs4all.predict(trained[1], dataset)
