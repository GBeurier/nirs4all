"""Every entry point reads the bands that the model was trained on, or refuses the data.

The target is a known sum of band values, and the expected values come from scikit-learn on columns
selected by band name. ``tests/unit/data/test_band_alignment.py`` holds the cases of the rule itself.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data.dataset import SpectroDataset
from tests._core_reads import interval

BANDS = ["1000", "1100", "1200", "1300", "1400"]
COEFFICIENTS = np.array([100.0, 400.0, -250.0, 0.0, 150.0])
KEPT = ["1000", "1100", "1200", "1400"]
REMOVE = {"na_policy": "remove_feature"}
REFUSED = r"lacks 1 band\(s\) of the training data: 1100"
OTHER = r"lacks 1 band\(s\) of the training data: 1200; the nearest band to 1200 is 1250"

pytestmark = pytest.mark.filterwarnings("ignore:remove_feature policy removed")


def _cohort(rows, seed, names=BANDS):
    values = np.arange(1.0, 1.5, 0.1) + np.random.default_rng(seed).uniform(-0.02, 0.02, (rows, 5))
    return pd.DataFrame(values, columns=names), values @ COEFFICIENTS


TRAIN, TRAIN_Y = _cohort(24, 1)
NEW, NEW_Y = _cohort(8, 2)
RENAMED = NEW.rename(columns={"1200": "1250"})


def _file(path, frame, gap=None):
    frame = frame.copy()
    if gap is not None:
        frame.loc[[1, 4], gap] = np.nan
    frame.to_csv(path, sep=";", index=False)
    return str(path)


def _data(folder, partition, frame, y=None, gap=None):
    config = {f"{partition}_x": _file(folder / f"{partition}_x.csv", frame, gap), "global_params": REMOVE}
    return config if y is None else {**config, f"{partition}_y": _file(folder / f"{partition}_y.csv", pd.DataFrame({"y": y}))}


def _expected(estimator=None):
    return (estimator or LinearRegression()).fit(TRAIN[KEPT].to_numpy(), TRAIN_Y).predict(NEW[KEPT].to_numpy())


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """A model whose training file has a gap in band 1300: the live result and its archive."""
    folder = tmp_path_factory.mktemp("trained")
    pipeline = [StandardScaler(), KFold(3), {"model": LinearRegression()}]
    result = nirs4all.run(pipeline, _data(folder, "train", TRAIN, TRAIN_Y, "1300"), workspace_path=folder / "workspace", save_charts=False, verbose=0)
    yield result, str(result.export(folder / "model.n4a"))
    result.close()


@pytest.mark.parametrize("source", ["archive", "row"])
def test_predict(trained, tmp_path, source):
    model = trained[1] if source == "archive" else trained[0].best
    held = SpectroDataset("held")
    held.add_samples(NEW[BANDS[::-1]].to_numpy(), {"partition": "test"}, wavelengths=BANDS[::-1], unit="nm")
    files = [(NEW, "1300"), (NEW, None), (NEW[BANDS[::-1]], "1300"), (NEW[KEPT], None), (NEW.add_prefix("X"), "X1300")]
    for data in (*(_data(tmp_path, "test", frame, gap=gap) for frame, gap in files), held):
        np.testing.assert_allclose(np.ravel(nirs4all.predict(model, data).predicted), _expected(), atol=1e-3)
    assert held.headers(0) == BANDS[::-1]
    with pytest.warns(UserWarning, match=r"1 column\(s\) of the source `spectra` are left out.*: 1300"):
        nirs4all.predict(model, _data(tmp_path, "test", NEW))
    with pytest.warns(UserWarning, match="cannot check the bands"):
        predicted = nirs4all.predict(model, NEW[KEPT].to_numpy())
    np.testing.assert_allclose(np.ravel(predicted.predicted), _expected(), atol=1e-3)
    for frame, gap, refusal in ((NEW, "1100", REFUSED), (RENAMED, None, OTHER)):
        with pytest.raises(ValueError, match=refusal):
            nirs4all.predict(model, _data(tmp_path, "test", frame, gap=gap))
    # A matrix does not say that the band 1300 is still in it.
    with pytest.raises(ValueError, match="4"):
        nirs4all.predict(model, NEW.to_numpy())


def test_explain(trained, tmp_path):
    # The attributions of a linear model are coefficient times centred value, band by band.
    explained = nirs4all.explain(trained[1], _data(tmp_path, "test", NEW[BANDS[::-1]]), n_background=8, verbose=0)
    assert list(explained.feature_names) == KEPT
    np.testing.assert_allclose(explained.values, (NEW - NEW.mean())[KEPT].to_numpy() * COEFFICIENTS[[0, 1, 2, 4]], atol=0.05)
    with pytest.raises(ValueError, match=OTHER):
        nirs4all.explain(trained[1], _data(tmp_path, "test", RENAMED), n_background=4, verbose=0)


@pytest.mark.parametrize("source", ["archive", "result"])
def test_calibration(trained, tmp_path, source):
    """The interval half-width is the largest residual, which is near 0 only for the right bands."""
    def calibrate(frame, gap=None):
        calibration = nirs4all.calibrate(trained[source == "archive"], _data(tmp_path, "train", frame, NEW_Y, gap), coverages=0.8)
        return nirs4all.predict_calibrated(calibration, nirs4all.predictions([0.0], ["new"]))

    np.testing.assert_allclose(interval(calibrate(NEW[BANDS[::-1]]), 0.8).upper, 0.0, atol=1e-2)
    with pytest.raises(ValueError, match=REFUSED):
        calibrate(NEW, "1100")


@pytest.mark.parametrize("source", ["archive", "result"])
def test_robustness_changes_the_columns_in_the_order_of_the_model(trained, tmp_path, source):
    """A slope from -0.15 to 0.15 over the four bands adds 0.15 * (-100 - 400/3 - 250/3 + 150) to each prediction."""
    data = _data(tmp_path, "train", NEW[BANDS[::-1]], NEW_Y)
    report = nirs4all.robustness(trained[source == "archive"], data, scenarios=[{"kind": "spectral_slope", "severity": 0.3}])
    assert report["reference"]["metrics"][0]["metrics"]["rmse"] == pytest.approx(0.0, abs=1e-2)
    assert report["scenarios"][0]["metrics"][0]["metrics"]["rmse"] == pytest.approx(25.0, abs=1e-2)


def test_transfer_reads_the_bands_of_the_frozen_preprocessing(trained, tmp_path):
    scaler = StandardScaler().fit(TRAIN[KEPT].to_numpy())
    expected = LinearRegression().fit(scaler.transform(NEW[KEPT].to_numpy()), NEW_Y).predict(scaler.transform(TRAIN[KEPT].to_numpy()))
    for frame in (NEW, NEW[BANDS[::-1]]):
        with nirs4all.retrain(trained[1], _data(tmp_path, "train", frame, NEW_Y), mode="transfer") as result:
            archive = str(result.export(tmp_path / "transferred.n4a"))
        np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, _data(tmp_path, "test", TRAIN)).predicted), expected, atol=1e-2)
    other = _data(tmp_path, "train", NEW, NEW_Y, "1100")
    with pytest.raises(ValueError, match=REFUSED):
        nirs4all.retrain(trained[1], other, mode="transfer")
    # A full retraining fits every step again, so it may use other bands.
    nirs4all.retrain(trained[1], other, mode="full")


def test_tuning_score_data(tmp_path):
    def tune(name, frame, gap=None):
        (tmp_path / name).mkdir()
        fit, score = (_data(tmp_path / name, *cohort) for cohort in (("train", TRAIN, TRAIN_Y, "1300"), ("test", frame, NEW_Y, gap)))
        return nirs4all.run([{"model": Ridge()}], fit, verbose=0, tuning={
            "space": {"alpha": [1e-6, 1.0]}, "sampler": "grid", "n_trials": 2, "metric": "rmse", "direction": "minimize",
            "score_data": {"dataset": score, "selector": {"partition": "test"}},
        })

    tuned = tune("reversed", NEW[BANDS[::-1]])
    assert tuned.best.search["score"] == pytest.approx(np.sqrt(np.mean((_expected(Ridge(alpha=1e-6)) - NEW_Y) ** 2)), abs=1e-3)
    # The model knows its bands: it reads new files by them.
    new = nirs4all.predict(tuned, _data(tmp_path, "test", NEW[BANDS[::-1]]))
    np.testing.assert_allclose(np.ravel(new.predicted), _expected(Ridge(alpha=1e-6)), atol=1e-3)
    with pytest.raises(ValueError, match=REFUSED):
        tune("other", NEW, "1100")


def test_each_source_has_its_bands(tmp_path):
    names = ["2000", "2100", "2200", "2300", "2400"]
    second, second_new = _cohort(24, 5, names)[0], _cohort(8, 6, names)[0]
    dataset = {**_data(tmp_path, "train", TRAIN, TRAIN_Y), "train_x": [_file(tmp_path / "a.csv", TRAIN), _file(tmp_path / "b.csv", second, "2300")]}
    kept = [band for band in names if band != "2300"]
    expected = Ridge(1e-3).fit(np.hstack([TRAIN, second[kept]]), TRAIN_Y).predict(np.hstack([NEW, second_new[kept]]))
    with nirs4all.run([KFold(3), {"model": Ridge(1e-3)}], dataset, save_charts=False, verbose=0) as result:
        archive = str(result.export(tmp_path / "two.n4a"))

        def predict(model, *files):
            paths = [_file(tmp_path / f"new_{index}.csv", *item) for index, item in enumerate(files)]
            return np.ravel(nirs4all.predict(model, {"test_x": paths, "global_params": REMOVE}).predicted)

        for model in (result, archive):
            for files in (((NEW,), (second_new, "2300")), ((NEW[BANDS[::-1]],), (second_new[names[::-1]],))):
                np.testing.assert_allclose(predict(model, *files), expected, atol=1e-3)
            with pytest.raises(ValueError, match=r"`source_1` lacks 1 band\(s\) of the training data: 2100"):
                predict(model, (NEW,), (second_new, "2100"))


def test_frame_bands_follow_the_model_through_test_and_replay(tmp_path):
    query = NEW.iloc[:, ::-1].copy()
    query.index = [f"row-{i}" for i in range(len(query))]
    pipeline = [StandardScaler(), KFold(3), {"model": LinearRegression()}]
    with nirs4all.run(pipeline, (TRAIN, TRAIN_Y), test_data=(query, NEW_Y), workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        prediction = nirs4all.predict(result, query)
        np.testing.assert_allclose(np.ravel(prediction.predicted), NEW_Y, atol=1e-3)
        assert list(prediction.sample_ids) != query.index.tolist()
        [forward] = nirs4all.transform(result, NEW)
        [reverse] = nirs4all.transform(result, query)
        np.testing.assert_allclose(reverse.values, forward.values)
        explained = nirs4all.explain(result, query, n_background=8, verbose=0)
        np.testing.assert_allclose(explained.values, (NEW - NEW.mean()).to_numpy() * COEFFICIENTS, atol=0.05)
