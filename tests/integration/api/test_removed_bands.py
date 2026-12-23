"""Every entry point reads the bands that the model was trained on, or refuses the data.

The target is a known sum of band values, and the expected values come from scikit-learn on columns
selected by band name. ``tests/unit/data/test_band_alignment.py`` holds the cases of the rule itself.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data.dataset import SpectroDataset

BANDS = ["1000", "1100", "1200", "1300", "1400"]
COEFFICIENTS = np.array([100.0, 400.0, -250.0, 0.0, 150.0])
KEPT = ["1000", "1100", "1200", "1400"]
REMOVE = {"na_policy": "remove_feature"}
REFUSED = "new data of source 0 lacks bands of the training data.*: 1100"
OTHER = "new data of source 0 holds other bands than the training data: column 3 is 1250 and not 1200"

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


def _model(trained, source):
    result, archive = trained
    return {
        "archive": {"model": archive}, "row": {"model": result.best},
        "chain": {"chain_id": result.best["chain_id"], "workspace_path": Path(archive).parent / "workspace"},
    }[source]


@pytest.mark.parametrize("source", ["archive", "row", "chain"])
def test_predict(trained, tmp_path, source):
    model = _model(trained, source)
    held = SpectroDataset("held")
    held.add_samples(NEW[BANDS[::-1]].to_numpy(), {"partition": "test"}, headers=BANDS[::-1], header_unit="nm")
    files = [(NEW, "1300"), (NEW, None), (NEW[BANDS[::-1]], "1300"), (NEW[KEPT], None), (NEW.add_prefix("X"), "X1300")]
    for data in (*(_data(tmp_path, "test", frame, gap=gap) for frame, gap in files), held, NEW.to_numpy()):
        np.testing.assert_allclose(np.ravel(nirs4all.predict(data=data, **model).y_pred), _expected(), atol=1e-3)
    assert held.headers(0) == BANDS[::-1]
    with pytest.warns(UserWarning, match="cannot check the bands"):
        predicted = nirs4all.predict(data=NEW[KEPT].to_numpy(), **model)
    np.testing.assert_allclose(np.ravel(predicted.y_pred), _expected(), atol=1e-3)
    for frame, gap, refusal in ((NEW, "1100", REFUSED), (RENAMED, None, OTHER)):
        with pytest.raises(ValueError, match=refusal):
            nirs4all.predict(data=_data(tmp_path, "test", frame, gap=gap), **model)


def test_session_and_explain(trained, tmp_path):
    with nirs4all.session(pipeline=[KFold(3), {"model": LinearRegression()}], name="bands", workspace_path=tmp_path / "workspace", verbose=0) as session:
        session.run(_data(tmp_path, "train", TRAIN, TRAIN_Y, "1300"))
        np.testing.assert_allclose(np.ravel(session.predict(_data(tmp_path, "test", NEW[BANDS[::-1]])).y_pred), _expected(), atol=1e-3)
        with pytest.raises(ValueError, match=REFUSED):
            session.predict(_data(tmp_path, "test", NEW, gap="1100"))
    # The attributions of a linear model are coefficient times centred value, band by band.
    explained = nirs4all.explain(trained[1], _data(tmp_path, "test", NEW[BANDS[::-1]]), n_samples=8, verbose=0, visualizations=[])
    assert list(explained.feature_names) == KEPT
    np.testing.assert_allclose(explained.shap_values, (NEW - NEW.mean())[KEPT].to_numpy() * COEFFICIENTS[[0, 1, 2, 4]], atol=0.05)
    with pytest.raises(ValueError, match=OTHER):
        nirs4all.explain(trained[1], _data(tmp_path, "test", RENAMED), n_samples=4, verbose=0)


@pytest.mark.parametrize("source", ["predictor_bundle", "predictor_result"])
def test_calibration(trained, tmp_path, source):
    """The interval half-width is the largest residual, which is near 0 only for the right bands."""
    def calibrate(frame, gap=None):
        calibration = {"dataset": _data(tmp_path, "train", frame, NEW_Y, gap), "selector": {}, "sample_ids": [f"s{row}" for row in range(8)]}
        calibration[source] = trained[1] if source == "predictor_bundle" else trained[0]
        return nirs4all.calibrate(calibration, y_pred=[0.0], prediction_sample_ids=["new"], coverage=0.8)

    np.testing.assert_allclose(calibrate(NEW[BANDS[::-1]]).prediction.interval(0.8).upper, 0.0, atol=1e-2)
    with pytest.raises(ValueError, match=REFUSED):
        calibrate(NEW, "1100")


def test_transfer_reads_the_bands_of_the_frozen_preprocessing(trained, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    scaler = StandardScaler().fit(TRAIN[KEPT].to_numpy())
    expected = LinearRegression().fit(scaler.transform(NEW[KEPT].to_numpy()), NEW_Y).predict(scaler.transform(TRAIN[KEPT].to_numpy()))
    for frame in (NEW, NEW[BANDS[::-1]]):
        with nirs4all.retrain(trained[1], _data(tmp_path, "train", frame, NEW_Y), mode="transfer", engine="dag-ml") as result:
            archive = str(result.export(tmp_path / "transferred.n4a"))
        np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, _data(tmp_path, "test", TRAIN)).y_pred), expected, atol=1e-2)
    other = _data(tmp_path, "train", NEW, NEW_Y, "1100")
    with pytest.raises(ValueError, match=REFUSED):
        nirs4all.retrain(trained[1], other, mode="transfer", engine="dag-ml")
    # A full retraining fits every step again, so it may use other bands.
    nirs4all.retrain(trained[1], other, mode="full", engine="dag-ml").close()


def test_tuning_score_data(tmp_path):
    pytest.importorskip("optuna")

    def tune(name, frame, gap=None):
        (tmp_path / name).mkdir()
        fit, score = ({"dataset": _data(tmp_path / name, *cohort), "selector": {"partition": cohort[0]}} for cohort in (("train", TRAIN, TRAIN_Y, "1300"), ("test", frame, NEW_Y, gap)))
        return nirs4all.run([{"model": Ridge()}], fit, engine="dag-ml", verbose=0, tuning={
            "engine": "optuna", "space": {"alpha": [1e-6, 1.0]}, "sampler": "grid", "n_trials": 2, "metric": "rmse", "direction": "minimize", "score_data": score,
        }).tuning_best_value

    assert tune("reversed", NEW[BANDS[::-1]]) == pytest.approx(np.sqrt(np.mean((_expected(Ridge(alpha=1e-6)) - NEW_Y) ** 2)), abs=1e-3)
    with pytest.raises(ValueError, match=REFUSED):
        tune("other", NEW, "1100")


def test_an_archive_without_recorded_bands_reads_by_position_with_a_warning(trained, tmp_path, monkeypatch):
    """Archives of nirs4all 1.10.0 hold no training bands."""
    from nirs4all.pipeline.dagml import general_archive

    load = general_archive.load_general_archive

    def load_earlier(*args, **kwargs):
        loaded = load(*args, **kwargs)
        assert loaded["manifest"]["training_bands"] == [{"names": KEPT, "kept": [0, 1, 2, 4], "width": 5, "unit": None, "sample": False}]
        return {**loaded, "manifest": {key: value for key, value in loaded["manifest"].items() if key != "training_bands"}}

    monkeypatch.setattr(general_archive, "load_general_archive", load_earlier)
    with pytest.warns(UserWarning, match="bands of the training data are not recorded"):
        predicted = nirs4all.predict(trained[1], _data(tmp_path, "test", NEW, gap="1300"))
    np.testing.assert_allclose(np.ravel(predicted.y_pred), _expected(), atol=1e-3)


def test_a_model_of_one_source_checks_that_source_only(tmp_path):
    """D1. 1.10.0 read its own source right, alone or beside a source with another gap."""
    names = ["2000", "2100", "2200", "2300", "2400"]
    second, second_new = _cohort(24, 5, names)[0], _cohort(8, 6, names)[0]
    dataset = {**_data(tmp_path, "train", TRAIN, TRAIN_Y), "train_x": [_file(tmp_path / "a.csv", TRAIN), _file(tmp_path / "b.csv", second, "2300")]}
    pipeline = [KFold(3), {"branch": {"by_source": True, "steps": {"source_0": [{"model": LinearRegression()}], "source_1": [{"model": Ridge(1e-3)}]}}}, {"merge": "auto"}]
    with nirs4all.run(pipeline, dataset, workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
        rows = [row for row in result.predictions.filter_predictions(load_arrays=True) if row["fold_id"] == "final"]
        archives = [str(result.export(tmp_path / f"{source}.n4a", source=next(row for row in rows if row["branch_id"] == source))) for source in (0, 1)]
    kept = [band for band in names if band != "2300"]
    expected = [LinearRegression().fit(TRAIN, TRAIN_Y).predict(NEW), Ridge(1e-3).fit(second[kept], TRAIN_Y).predict(second_new[kept])]

    def predict(source, *files):
        paths = [_file(tmp_path / f"new_{index}.csv", *item) for index, item in enumerate(files)]
        predicted = nirs4all.predict(archives[source], {"test_x": paths if len(paths) > 1 else paths[0], "global_params": REMOVE})
        np.testing.assert_allclose(np.ravel(predicted.y_pred), expected[source], atol=1e-3)

    joined, turned = pd.concat([NEW, second_new], axis=1), pd.concat([second_new[kept], NEW], axis=1)
    for source, own in enumerate(((NEW,), (second_new, "2300"))):
        for files in ((own,), ((NEW,), (second_new, "2300")), ((NEW[BANDS[::-1]],), (second_new[names[::-1]],)), ((joined, "2300"),), ((joined,),), ((turned,),)):
            predict(source, *files)
        np.testing.assert_allclose(np.ravel(nirs4all.predict(archives[source], (NEW if source == 0 else second_new[kept]).to_numpy()).y_pred), expected[source], atol=1e-3)
    for files in (((NEW,), (second_new, "2100")), ((joined, "2100"),)):
        predict(0, *files)
        with pytest.raises(ValueError, match="new data of source 1 lacks bands of the training data.*: 2100"):
            predict(1, *files)
