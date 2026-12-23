"""A model reads the bands that it was trained on, whatever order the new data has, or refuses the data.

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


def _train(folder, frame, gap="1300", **options):
    """Train on ``frame`` and return the archive of the model."""
    folder.mkdir(exist_ok=True)
    with _run({**_data(folder, "train", frame, TRAIN_Y, gap), "global_params": REMOVE, **options}, folder) as result:
        return str(result.export(folder / "model.n4a"))


def _named(frame, names):
    return frame.set_axis(names, axis=1)


def _position_warnings(caught):
    return [str(item.message) for item in caught if "matched by position" in str(item.message)]


# Two sources whose second one lost band 2300 in training. Each target is a sum over the bands of one source.
SECOND = ["2000", "2100", "2200", "2300", "2400"]


@pytest.fixture(scope="module")
def one_source_models(tmp_path_factory):
    """The archives of a model for each source, and the spectra of the second source."""
    folder = tmp_path_factory.mktemp("by_source")
    second, second_new = _named(_cohort(24, 5)[0], SECOND), _named(_cohort(8, 6)[0], SECOND)
    dataset = {
        "train_x": [_file(folder / "x0.csv", TRAIN), _file(folder / "x1.csv", second, "2300")],
        "train_y": _file(folder / "y.csv", pd.DataFrame({"y": TRAIN_Y})), "global_params": REMOVE,
    }
    steps = {"source_0": [{"model": LinearRegression()}], "source_1": [{"model": Ridge(1e-3)}]}
    pipeline = [KFold(3), {"branch": {"by_source": True, "steps": steps}}, {"merge": "auto"}]
    archives = []
    with nirs4all.run(pipeline, dataset, workspace_path=folder / "workspace", save_charts=False, verbose=0) as result:
        rows = [row for row in result.predictions.filter_predictions(load_arrays=True) if row["fold_id"] == "final"]
        for source in (0, 1):
            row = next(row for row in rows if row["branch_id"] == source)
            archives.append(str(result.export(folder / f"source_{source}.n4a", source=row)))
    kept = [band for band in SECOND if band != "2300"]
    expected = [_expected(None), Ridge(1e-3).fit(second[kept].to_numpy(), TRAIN_Y).predict(second_new[kept].to_numpy())]
    return archives, second_new, expected


@pytest.mark.parametrize("source", [0, 1])
def test_a_model_of_one_source_checks_that_source_only(one_source_models, tmp_path, source):
    """D1: the gap of the second source is no reason to refuse data for the first one."""
    archives, second_new, expected = one_source_models
    frame, gap = ((NEW, None), (second_new, "2300"))[source]

    def predict(first, second=None):
        paths = [_file(tmp_path / f"{index}.csv", *item) for index, item in enumerate((first, second)) if item is not None]
        return nirs4all.predict(archives[source], {"test_x": paths if second else paths[0], "global_params": REMOVE}).y_pred

    def right(predicted):
        np.testing.assert_allclose(np.ravel(predicted), expected[source], atol=1e-3)

    right(predict((frame, gap)))
    right(predict((NEW, None), (second_new, "2300")))
    joined = pd.concat([NEW, second_new], axis=1)
    right(predict((joined, "2300")))
    right(nirs4all.predict(archives[source], frame.drop(columns=[gap] if gap else []).to_numpy()).y_pred)
    nirs4all.explain(archives[source], {"test_x": _file(tmp_path / "own.csv", frame, gap), "global_params": REMOVE}, n_samples=4, verbose=0, visualizations=[])
    if source == 0:
        right(predict((NEW, None), (second_new, "2100")))
    else:
        for data in (((second_new, "2100"),), ((NEW, None), (second_new, "2100")), ((joined, "2100"),)):
            with pytest.raises(ValueError, match="does not hold the bands of the model"):
                predict(*data)


@pytest.mark.parametrize(("training", "new"), [("nm", None), (None, "nm"), ("nm", "cm-1")])
def test_an_undeclared_unit_converts_no_band_names(tmp_path, training, new):
    """D2: the unit that the loader assumes is not a declared one. Units that contradict each other only warn."""
    declared = {part: {} if unit is None else {f"{part}_x_params": {"header_unit": unit}} for part, unit in (("train", training), ("test", new))}
    archive = _train(tmp_path / "train", TRAIN, **declared["train"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        predicted = nirs4all.predict(archive, {**_new(tmp_path, "1300"), **declared["test"]})
    np.testing.assert_allclose(np.ravel(predicted.y_pred), _expected("1300"), atol=1e-3)
    messages = _position_warnings(caught)
    if training and new:
        assert "4 of 4 columns: 1000 nm / 1000 cm-1" in messages[0]
    else:
        assert not messages
    with pytest.raises(ValueError, match="does not hold the bands of the model"):
        nirs4all.predict(archive, {**_new(tmp_path, "1100"), **declared["test"]})


EXACT = ["1000.37", "1100.42", "1200.46", "1300.51", "1400.55"]


@pytest.mark.parametrize(("training", "new", "warns"), [
    (EXACT, ["1000.4", "1100.4", "1200.5", "1300.5", "1400.6"], False),
    (EXACT, ["1000", "1100", "1200", "1301", "1401"], False),
    (list(COEFFICIENTS), [f"X{band}" for band in COEFFICIENTS], True),
    (list(COEFFICIENTS), [f"{band} nm" for band in COEFFICIENTS], True),
])
@pytest.mark.parametrize("never_held", [False, True])
def test_the_same_bands_under_other_names_are_accepted(tmp_path, training, new, warns, never_held):
    """D3: other names are no other bands, whether the new file lost the band or never held it."""
    archive = _train(tmp_path / "train", _named(TRAIN, training), training[3])
    frame = _named(NEW, new)
    data = _new(tmp_path, frame=frame.drop(columns=new[3])) if never_held else _new(tmp_path, new[3], frame)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        predicted = nirs4all.predict(archive, data)
    np.testing.assert_allclose(np.ravel(predicted.y_pred), _expected("1300"), atol=1e-3)
    messages = _position_warnings(caught)
    assert len(messages) == warns and all("The column names of the new data differ" in message for message in messages)
    with pytest.raises(ValueError, match="does not hold the bands of the model"):
        nirs4all.predict(archive, _new(tmp_path, new[1], frame))


def test_a_first_row_that_looks_like_an_axis_refuses_no_equal_gap(tmp_path):
    """D3: without a header row, the values of the first sample rise with the band and are taken for names."""
    def headerless(config, partition):
        path = Path(config[f"{partition}_x"])
        path.write_text("".join(path.read_text().splitlines(keepends=True)[1:]))
        return {**config, "global_params": REMOVE}

    training = headerless(_data(tmp_path, "train", TRAIN, TRAIN_Y[1:], "1300"), "train")
    with _run(training, tmp_path) as result:
        archive = str(result.export(tmp_path / "model.n4a"))
    bands = ["1000", "1100", "1200", "1400"]
    expected = LinearRegression().fit(TRAIN[bands].to_numpy()[1:], TRAIN_Y[1:]).predict(NEW[bands].to_numpy()[1:])
    predicted = nirs4all.predict(archive, headerless(_new(tmp_path, "1300"), "test"))
    np.testing.assert_allclose(np.ravel(predicted.y_pred), expected, atol=1e-3)
    with pytest.raises(ValueError, match="does not hold the bands of the model"):
        nirs4all.predict(archive, headerless(_new(tmp_path, "1100"), "test"))


def test_a_model_of_unnamed_data_reads_a_named_file_with_a_warning(tmp_path):
    """D4: without names on one side nothing can be checked, and nothing shows another band."""
    training = TRAIN.to_numpy(copy=True)
    training[1, 3] = np.nan
    with _run({"train_x": training, "train_y": TRAIN_Y, "global_params": REMOVE}, tmp_path) as result:
        archive = str(result.export(tmp_path / "model.n4a"))
    with pytest.warns(UserWarning, match="cannot check the bands of source 0"):
        predicted = nirs4all.predict(archive, _new(tmp_path, frame=NEW.drop(columns="1300")))
    np.testing.assert_allclose(np.ravel(predicted.y_pred), _expected("1300"), atol=1e-3)
    with pytest.raises(ValueError, match="does not hold the bands of the model"):
        nirs4all.predict(archive, _new(tmp_path, "1100"))


@pytest.mark.parametrize("bands", [["1000.000", "1000.005", "1000.010", "1000.015", "1000.020"], ["200000", "200001", "200002", "200003", "200004"]])
def test_close_bands_are_different_bands(tmp_path, bands):
    """D5: the distance between bands sets the tolerance, not their value."""
    archive = _train(tmp_path / "train", _named(TRAIN, bands), bands[3])
    new = _named(NEW, bands)
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, _new(tmp_path, bands[3], new)).y_pred), _expected("1300"), atol=1e-3)
    with pytest.raises(ValueError, match="does not hold the bands of the model"):
        nirs4all.predict(archive, _new(tmp_path, bands[1], new))


def test_other_bands_without_a_recorded_removal_are_refused(tmp_path):
    """D5: ``from_io`` and files that never held a band record no removal. Only the names can show the difference."""
    pytest.importorskip("nirs4all_io")
    training = DatasetConfigs.from_io({**_data(tmp_path, "train", TRAIN, TRAIN_Y, "1300"), "global_params": REMOVE})
    with _run(training, tmp_path) as result:
        archive = str(result.export(tmp_path / "model.n4a"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        predicted = nirs4all.predict(archive, DatasetConfigs.from_io(_new(tmp_path, "1300")).get_dataset_at(0))
    np.testing.assert_allclose(np.ravel(predicted.y_pred), _expected("1300"), atol=1e-3)
    assert not _position_warnings(caught)
    other = "Column 2 is 1100 in the training data and 1200 in the new data.*training: 1100; new: 1300"
    for data in (DatasetConfigs.from_io(_new(tmp_path, "1100")).get_dataset_at(0), _new(tmp_path, frame=NEW.drop(columns="1100"))):
        with pytest.raises(ValueError, match=other):
            nirs4all.predict(archive, data)
        with pytest.raises(ValueError, match=other):
            nirs4all.explain(archive, data, n_samples=4, verbose=0, visualizations=[])


def test_transfer_accepts_the_same_bands_under_other_names(tmp_path, monkeypatch):
    """The checks of a transfer follow the rule of ``predict``."""
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "train"
    folder.mkdir()
    with _run({**_data(folder, "train", TRAIN, TRAIN_Y, "1300"), "global_params": REMOVE}, folder) as result:
        archive = str(result.export(folder / "model.n4a"))
    renamed = _named(NEW, [f"X{band}" for band in NEW])
    with pytest.warns(UserWarning, match="1000 / X1000"):
        nirs4all.retrain(archive, {**_data(tmp_path, "train", renamed, NEW_Y, "X1300"), "global_params": REMOVE}, mode="transfer", engine="dag-ml").close()
    with pytest.raises(ValueError, match="does not hold the bands of the model"):
        nirs4all.retrain(archive, {**_data(tmp_path, "train", renamed, NEW_Y, "X1100"), "global_params": REMOVE}, mode="transfer", engine="dag-ml")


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


REVERSED = NEW[NEW.columns[::-1]]
OTHER = NEW.rename(columns={"1200": "1250"})
OTHER_BANDS = r"Column 3 is 1200 in the training data and 1250 in the new data"


@pytest.fixture(scope="module")
def complete(tmp_path_factory):
    """A model of complete files: the live result and its archive."""
    folder = tmp_path_factory.mktemp("complete")
    result = _run(_data(folder, "train", TRAIN, TRAIN_Y), folder)
    yield result, str(result.export(folder / "model.n4a"))
    result.close()


def test_run_scores_a_reversed_test_file_by_band_name(tmp_path):
    """nirs4all 1.10.0 gave an RMSE of 60.48 for the reversed file and 24.25 for four other bands."""
    with _run({**_data(tmp_path, "train", TRAIN, TRAIN_Y), **_data(tmp_path, "test", REVERSED, NEW_Y)}, tmp_path) as result:
        final = [row for row in result.predictions.filter_predictions(partition="test", load_arrays=True) if row["fold_id"] == "final"]
        np.testing.assert_allclose(np.ravel(final[0]["y_pred"]), _expected(None), atol=1e-3)
        assert final[0]["test_score"] == pytest.approx(np.sqrt(np.mean((_expected(None) - NEW_Y) ** 2)), abs=1e-3)
    with pytest.raises(ValueError, match="different bands in the train and test data of source 0. Column 2 is 1100 in the train data and 1200 in the test data"):
        _run({**_data(tmp_path, "train", TRAIN.drop(columns="1300"), TRAIN_Y), **_data(tmp_path, "test", NEW.drop(columns="1100"), NEW_Y)}, tmp_path)


@pytest.mark.parametrize("source", ["archive", "row", "chain"])
def test_predict_reads_a_reordered_file_by_band_name(complete, tmp_path, source):
    result, archive = complete
    model = {
        "archive": {"model": archive}, "row": {"model": result.best},
        "chain": {"chain_id": result.best["chain_id"], "workspace_path": Path(archive).parent / "workspace"},
    }[source]
    data = DatasetConfigs(_new(tmp_path, frame=REVERSED)).get_dataset_at(0)
    for _ in range(2):  # The dataset of the caller keeps its own order.
        np.testing.assert_allclose(np.ravel(nirs4all.predict(data=data, **model).y_pred), _expected(None), atol=1e-3)
        assert data.headers(0) == list(REVERSED.columns)
        np.testing.assert_array_equal(data.x({}, layout="2d"), REVERSED.to_numpy(np.float32))
    by_position = nirs4all.predict(data=REVERSED.to_numpy(), **model)
    np.testing.assert_allclose(np.ravel(by_position.y_pred), LinearRegression().fit(TRAIN.to_numpy(), TRAIN_Y).predict(REVERSED.to_numpy()), atol=1e-3)
    with pytest.raises(ValueError, match=OTHER_BANDS):
        nirs4all.predict(data=_new(tmp_path, frame=OTHER), **model)


def test_predict_orders_cm_1_against_nm(tmp_path):
    """Both files rise, one in nm and the other one in cm-1."""
    archive = _train(tmp_path / "train", TRAIN, None, train_x_params={"header_unit": "nm"})
    data = {**_new(tmp_path, frame=_named(REVERSED, [f"{1e7 / float(band):.1f}" for band in REVERSED])), "test_x_params": {"header_unit": "cm-1"}}
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, data).y_pred), _expected(None), atol=1e-3)


def test_predict_orders_removed_bands(trained, tmp_path):
    predicted = nirs4all.predict(trained[1], _new(tmp_path, "1300", REVERSED))
    np.testing.assert_allclose(np.ravel(predicted.y_pred), _expected("1300"), atol=1e-3)


def test_a_session_orders_the_bands(tmp_path):
    with nirs4all.session(pipeline=[KFold(3), {"model": LinearRegression()}], name="order", workspace_path=tmp_path / "workspace", verbose=0) as session:
        session.run(_data(tmp_path, "train", TRAIN, TRAIN_Y))
        np.testing.assert_allclose(np.ravel(session.predict(_new(tmp_path, frame=REVERSED)).y_pred), _expected(None), atol=1e-3)
        with pytest.raises(ValueError, match=OTHER_BANDS):
            session.predict(_new(tmp_path, frame=OTHER))


def test_explain_orders_the_bands_with_their_values(complete, tmp_path):
    """The attributions of a linear model are coefficient times centred value, band by band."""
    ordered, moved = (nirs4all.explain(complete[1], _new(tmp_path, frame=frame), n_samples=8, verbose=0, visualizations=[]) for frame in (NEW, REVERSED))
    assert list(moved.feature_names) == list(ordered.feature_names) == list(COEFFICIENTS)
    np.testing.assert_allclose(moved.shap_values, ordered.shap_values, atol=1e-3)
    centred = NEW - NEW.mean()
    np.testing.assert_allclose(moved.shap_values, centred.to_numpy() * list(COEFFICIENTS.values()), atol=0.05)
    with pytest.raises(ValueError, match=OTHER_BANDS):
        nirs4all.explain(complete[1], _new(tmp_path, frame=OTHER), n_samples=4, verbose=0)


@pytest.mark.parametrize("source", ["predictor_bundle", "predictor_result"])
def test_calibration_orders_the_bands(complete, tmp_path, source):
    """The interval half-width is the largest residual, which is near 0 only for the right bands."""
    result, archive = complete

    def calibrate(frame):
        dataset = _data(tmp_path, "train", frame, NEW_Y)
        calibration = {"dataset": dataset, "selector": {}, "sample_ids": [f"s{row}" for row in range(8)], source: archive if source == "predictor_bundle" else result}
        return nirs4all.calibrate(calibration, y_pred=[0.0], prediction_sample_ids=["new"], coverage=0.8)

    np.testing.assert_allclose(calibrate(REVERSED).prediction.interval(0.8).upper, 0.0, atol=1e-2)
    with pytest.raises(ValueError, match=OTHER_BANDS):
        calibrate(OTHER)


def test_transfer_orders_the_bands_of_the_new_training_data(complete, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with nirs4all.retrain(complete[1], _data(tmp_path, "train", REVERSED, NEW_Y), mode="transfer", engine="dag-ml") as result:
        archive = str(result.export(tmp_path / "transferred.n4a"))
    scaler = StandardScaler().fit(TRAIN.to_numpy())
    model = LinearRegression().fit(scaler.transform(NEW.to_numpy()), NEW_Y)
    for frame in (TRAIN, TRAIN[TRAIN.columns[::-1]]):
        np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, _new(tmp_path, frame=frame)).y_pred), model.predict(scaler.transform(TRAIN.to_numpy())), atol=1e-2)
    with pytest.raises(ValueError, match=OTHER_BANDS):
        nirs4all.retrain(complete[1], _data(tmp_path, "train", OTHER, NEW_Y), mode="transfer", engine="dag-ml")


def test_tuning_orders_the_bands_of_the_score_data(tmp_path):
    pytest.importorskip("optuna")

    def tune(name, frame):
        folder = tmp_path / name
        folder.mkdir()
        cohorts = [{"dataset": _data(folder, *cohort), "selector": {"partition": cohort[0]}} for cohort in (("train", TRAIN, TRAIN_Y), ("test", frame, NEW_Y))]
        return nirs4all.run([{"model": Ridge()}], cohorts[0], engine="dag-ml", verbose=0, tuning={
            "engine": "optuna", "space": {"alpha": [1e-6, 1.0]}, "sampler": "grid", "n_trials": 2, "metric": "rmse", "direction": "minimize", "score_data": cohorts[1],
        })

    expected = np.sqrt(np.mean((_expected(None, Ridge(alpha=1e-6)) - NEW_Y) ** 2))
    assert tune("reversed", REVERSED).tuning_best_value == pytest.approx(expected, abs=1e-3)
    with pytest.raises(ValueError, match=OTHER_BANDS):
        tune("other", OTHER)


@pytest.mark.parametrize("source", [0, 1])
def test_a_model_of_one_source_reads_that_source_by_band_name(one_source_models, tmp_path, source):
    archives, second_new, expected = one_source_models
    kept = second_new.drop(columns="2300")
    frames = [NEW[NEW.columns[::-1]], kept[["2400", "2000", "2200", "2100"]]]
    paths = [_file(tmp_path / f"{index}.csv", frame) for index, frame in enumerate(frames)]
    joined = _file(tmp_path / "joined.csv", pd.concat([kept, NEW], axis=1))
    for data in (paths, paths[source], joined):
        np.testing.assert_allclose(np.ravel(nirs4all.predict(archives[source], {"test_x": data}).y_pred), expected[source], atol=1e-3)
