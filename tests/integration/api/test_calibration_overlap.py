"""A calibration on samples that trained the model does not claim its coverage guarantee."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest
from n4m import roles
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data.dataset import SpectroDataset

pytestmark = pytest.mark.sklearn

TRAIN, HELD_OUT, NEW = 80, 80, 4000


@pytest.fixture(scope="module")
def cohorts() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(TRAIN + HELD_OUT + NEW, 60))
    return x, x @ rng.normal(size=60) + rng.normal(size=len(x))


def _dataset(x: np.ndarray, y: np.ndarray, parts: dict[str, int]) -> SpectroDataset:
    dataset, start = SpectroDataset("cohorts"), 0
    for partition, count in parts.items():
        dataset.add_samples(x[start:start + count], {"partition": partition})
        start += count
    dataset.add_targets(y[:start])
    dataset.add_metadata(np.array([f"sample_{row}" for row in range(start)], dtype=object)[:, None], headers=["Sample_ID"])
    return dataset


@pytest.fixture(scope="module")
def trained(cohorts, tmp_path_factory) -> Any:
    x, y = cohorts
    workspace = tmp_path_factory.mktemp("overlap") / "workspace"
    dataset = _dataset(x, y, {"train": TRAIN, "test": HELD_OUT})
    with nirs4all.run([KFold(4), {"model": Ridge(1e-3)}], dataset, engine="dag-ml", workspace_path=workspace, save_charts=False, verbose=0) as result:
        yield result, dataset, workspace


def _source(kind: str, trained: Any) -> dict[str, Any]:
    result, _, workspace = trained
    return {
        "run result": {"predictor_result": result},
        "prediction row": {"predictor_result": result.best, "workspace_path": workspace},
        "workspace chain": {"predictor_chain_id": result.best["chain_id"], "workspace_path": workspace},
    }[kind]


def _calibrate(dataset: SpectroDataset, partition: Any, source: dict[str, Any], cohorts: Any) -> Any:
    x, y = cohorts
    points = Ridge(1e-3).fit(x[:TRAIN], y[:TRAIN]).predict(x[-NEW:])
    return nirs4all.calibrate(
        {"dataset": dataset, "selector": {"partition": partition}, "sample_id_column": "Sample_ID", **source},
        y_pred=points, prediction_sample_ids=[f"new_{row}" for row in range(NEW)], coverage=0.9,
    )


@pytest.mark.parametrize("kind", ["run result", "prediction row", "workspace chain"])
@pytest.mark.parametrize("partition", ["train", ["train", "test"]], ids=["training", "mixture"])
def test_training_samples_invalidate_the_guarantee(kind, partition, trained, cohorts, tmp_path) -> None:
    with pytest.warns(UserWarning, match=r"80 of (80|160) calibration samples were used to train or select this model: sample_0, sample_1"):
        calibrated = _calibrate(trained[1], partition, _source(kind, trained), cohorts)
    status = calibrated.conformal_guarantee_status
    assert status["status"] == "invalidated"
    assert status["invalidation_reasons"]
    assert nirs4all.conformal_metrics(calibrated, y_true=cohorts[1][-NEW:])[0.9].observed_coverage < 0.8

    nirs4all.save_workspace_calibrated_result(tmp_path / "workspace", calibrated, conformal_id="overlap")
    stored = nirs4all.load_workspace_calibrated_result(tmp_path / "workspace", "overlap")
    applied = nirs4all.predict_calibrated(stored, y_pred=[0.0], prediction_sample_ids=["later"], as_predict_result=False)
    assert applied.conformal_guarantee_status["status"] == "invalidated"


@pytest.mark.parametrize("kind", ["estimator", "archive"])
def test_a_predictor_without_training_samples_says_that_the_overlap_is_unknown(kind, trained, cohorts, tmp_path) -> None:
    x, y = cohorts
    model = Ridge(1e-3).fit(x[:TRAIN], y[:TRAIN])
    source = {"predictor": model} if kind == "estimator" else {"predictor_bundle": trained[0].export(tmp_path / "model.n4a")}
    with pytest.warns(UserWarning, match="cannot check whether the calibration samples were used to train") as caught:
        calibrated = _calibrate(trained[1], "test", source, cohorts)
    assert sum("cannot check whether" in str(entry.message) for entry in caught) == 1
    errors = np.sort(np.abs(y[TRAIN:TRAIN + HELD_OUT] - model.predict(x[TRAIN:TRAIN + HELD_OUT])))
    np.testing.assert_allclose(calibrated.prediction.interval(0.9).qhat, errors[72], rtol=1e-4)  # rank ceil(81 * 0.9) = 73

    nirs4all.export_calibrated_result(calibrated, tmp_path / "calibrated.n4a")
    applied = nirs4all.predict_calibrated(tmp_path / "calibrated.n4a", y_pred=[0.0], prediction_sample_ids=["later"])
    for status in (calibrated.conformal_guarantee_status, applied.conformal_guarantee_status):
        assert status["status"] == "active"
        assert status["training_overlap"].startswith("not checked")


def test_a_training_row_as_calibration_data_invalidates_the_guarantee(trained, cohorts) -> None:
    result = trained[0]
    row, = [row for row in result.predictions.filter_predictions(fold_id="final", load_arrays=True) if row["partition"] == "train"]
    with pytest.warns(UserWarning, match="80 of 80 calibration samples were used to train or select this model"):
        calibrated = nirs4all.calibrate(row, y_pred=[0.0], prediction_sample_ids=["new"], coverage=0.9)
    assert calibrated.conformal_guarantee_status["status"] == "invalidated"


@pytest.mark.parametrize("kind", ["run result", "prediction row", "workspace chain"])
@pytest.mark.parametrize("own_dataset", [False, True], ids=["same-dataset", "own-dataset"])
def test_unseen_samples_keep_the_guarantee(kind, own_dataset, trained, cohorts) -> None:
    x, y = cohorts
    held_out = slice(TRAIN, TRAIN + HELD_OUT)
    dataset, partition = (_dataset(x[held_out], y[held_out], {"train": HELD_OUT}), "train") if own_dataset else (trained[1], "test")
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*calibration samples were used")
        calibrated = _calibrate(dataset, partition, _source(kind, trained), cohorts)
    assert calibrated.conformal_guarantee_status["status"] == "active"
    assert "training_overlap" not in calibrated.conformal_guarantee_status
    assert nirs4all.conformal_metrics(calibrated, y_true=y[-NEW:])[0.9].observed_coverage > 0.85


AUGMENTATION = {"sample_augmentation": {"transformers": [roles.GaussianNoise(sigma=0.05)], "count": 1, "random_state": 1}}


@pytest.mark.parametrize("steps", [[KFold(4), AUGMENTATION], [AUGMENTATION, KFold(4)], [AUGMENTATION]], ids=["after the folds", "before the folds", "no folds"])
def test_training_samples_of_an_augmented_recipe_invalidate_the_guarantee(steps, cohorts, tmp_path) -> None:
    dataset = _dataset(*cohorts, {"train": TRAIN, "test": HELD_OUT})
    with nirs4all.run([*steps, {"model": Ridge(1e-3)}], dataset, engine="dag-ml", workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        with pytest.warns(UserWarning, match="80 of 80 calibration samples were used to train or select this model: sample_0, sample_1"):
            trained_on = _calibrate(dataset, "train", {"predictor_result": result}, cohorts)
        held_out = _calibrate(dataset, "test", {"predictor_result": result}, cohorts)
    assert [trained_on.conformal_guarantee_status["status"], held_out.conformal_guarantee_status["status"]] == ["invalidated", "active"]
    coverages = [nirs4all.conformal_metrics(calibrated, y_true=cohorts[1][-NEW:])[0.9].observed_coverage for calibrated in (trained_on, held_out)]
    assert coverages[0] < 0.8 and coverages[1] > 0.85


@pytest.mark.parametrize("kind", ["run result", "workspace chain"])
def test_test_rows_calibrate_the_only_model_of_a_run_without_folds(kind, cohorts, tmp_path) -> None:
    """The run also stores these rows as ``val``, but it fits on the training rows and has nothing to choose."""
    x, y = cohorts
    dataset = _dataset(x, y, {"train": TRAIN, "test": HELD_OUT})
    with nirs4all.run([{"model": Ridge(1e-3)}], dataset, engine="dag-ml", workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        source = _source(kind, (result, dataset, tmp_path))
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*calibration samples were used")
            calibrated = _calibrate(dataset, "test", source, cohorts)
        with pytest.warns(UserWarning, match="80 of 80 calibration samples were used"):
            assert _calibrate(dataset, "train", source, cohorts).conformal_guarantee_status["status"] == "invalidated"
    assert calibrated.conformal_guarantee_status["status"] == "active"
    errors = np.sort(np.abs(y[TRAIN:TRAIN + HELD_OUT] - Ridge(1e-3).fit(x[:TRAIN], y[:TRAIN]).predict(x[TRAIN:TRAIN + HELD_OUT])))
    np.testing.assert_allclose(calibrated.prediction.interval(0.9).qhat, errors[72], rtol=1e-4)  # rank ceil(81 * 0.9) = 73
    assert nirs4all.conformal_metrics(calibrated, y_true=y[-NEW:])[0.9].observed_coverage > 0.85


@pytest.mark.parametrize("pipeline", [
    [{"model": Ridge(), "_grid_": {"alpha": [1e-3, 100.0]}}],
    [[Ridge(1e-3)], [Ridge(100.0)]],
    [{"model": Ridge(1e-3)}, {"model": Ridge(100.0)}],
    [{"branch": [[{"model": Ridge(1e-3)}], [{"model": Ridge(100.0)}]]}],
    [{"model": Ridge(1e-3)}, AUGMENTATION, {"model": Ridge(100.0)}],
    [{"preprocessing": StandardScaler(), "fit_on_all": True}, {"model": Ridge(1e-3)}],
], ids=["grid", "two pipelines", "two models", "two branches", "a model before the augmentation", "scaler fitted on the test rows"])
def test_test_rows_that_can_choose_or_fit_do_not_calibrate_without_folds(pipeline, cohorts, tmp_path) -> None:
    """Without folds, only the scores on the test rows can compare the models of a run."""
    dataset = _dataset(*cohorts, {"train": TRAIN, "test": HELD_OUT})
    with nirs4all.run(pipeline, dataset, engine="dag-ml", workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        rows = [result.best] if result.best else result.predictions.filter_predictions(partition="test", fold_id="final")
        for row in rows:
            with pytest.warns(UserWarning, match="80 of 80 calibration samples were used"):
                calibrated = _calibrate(dataset, "test", {"predictor_result": row, "workspace_path": tmp_path}, cohorts)
            assert calibrated.conformal_guarantee_status["status"] == "invalidated"
    assert rows


def _tune_and_calibrate(cohorts, workspace, score, winner, *, ids=True, metric="rmse", **score_options) -> tuple[Any, Ridge]:
    """Search ``alpha`` on the score rows, and calibrate the best model on the winner rows. Scikit-learn does the same search."""
    x, y = cohorts
    names = np.array([f"sample_{row}" for row in range(len(x))])
    fitted = [Ridge(alpha).fit(x[:TRAIN], y[:TRAIN]) for alpha in (1e-3, 1e4)]
    best = min(fitted, key=lambda model: np.mean((model.predict(x[score]) - y[score]) ** 2))

    def named(rows):
        return {"sample_ids": names[rows].tolist()} if ids else {}

    result = nirs4all.run(
        [{"model": Ridge()}], (x[:TRAIN], y[:TRAIN], names[:TRAIN].tolist(), None, None) if ids else (x[:TRAIN], y[:TRAIN]),
        engine="dag-ml", workspace_path=workspace, verbose=0,
        tuning={"engine": "optuna", "sampler": "grid", "n_trials": 2, "space": {"alpha": [1e-3, 1e4]}, "metric": metric, "direction": "minimize",
                "score_data": {"X": x[score], "y": y[score], **named(score), **score_options},
                "winner": {"X": x[winner], "y_true": y[winner], "score": float(np.sqrt(np.mean((best.predict(x[winner]) - y[winner]) ** 2))),
                           "metric": "rmse", **named(winner)}},
        calibration={"y_pred": best.predict(x[-NEW:]), "prediction_sample_ids": [f"new_{row}" for row in range(NEW)], "coverage": 0.9,
                     "as_predict_result": False, **({} if ids else {"calibration_sample_ids": names[winner].tolist()})},
    )
    assert result.run.tuning_best_params == {"alpha": best.alpha}
    return result.calibrated, best


SCORE, WINNER = np.arange(80, 120), np.arange(120, 160)


@pytest.mark.parametrize("ids", [True, False], ids=["sample IDs", "equal spectra"])
@pytest.mark.parametrize(("winner", "known"), [
    (np.arange(80), 80), (SCORE, 40), (np.r_[np.arange(60, 80), np.arange(110, 150)], 30), (WINNER, 0),
], ids=["training rows", "score rows", "mixture", "separate rows"])
def test_rows_that_trained_or_chose_a_tuned_model_invalidate_its_guarantee(winner, known, ids, cohorts, tmp_path) -> None:
    x, y = cohorts
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        calibrated, best = _tune_and_calibrate(cohorts, tmp_path, SCORE, winner, ids=ids)
    messages = [str(entry.message) for entry in caught if "calibration samples were used" in str(entry.message)]
    status = calibrated.conformal_guarantee_status
    if known:
        first = winner[np.isin(winner, np.arange(120))][0]
        assert len(messages) == 1
        assert messages[0].startswith(f"{known} of {len(winner)} calibration samples were used to train or select this model: sample_{first}, ")
        assert (status["status"], status["invalidation_reasons"]) == ("invalidated", ["calibration samples were used to train or select the model"])
    else:
        assert not messages and status["status"] == "active"
    errors = np.sort(np.abs(best.predict(x[winner]) - y[winner]))
    radius = errors[int(np.ceil((len(winner) + 1) * 0.9)) - 1]
    np.testing.assert_allclose(calibrated.prediction.interval(0.9).qhat, radius, rtol=1e-6)
    covered = float(np.mean(np.abs(best.predict(x[-NEW:]) - y[-NEW:]) <= radius))
    assert nirs4all.conformal_metrics(calibrated, y_true=y[-NEW:])[0.9].observed_coverage == pytest.approx(covered)
    assert covered < 0.5 if known == 80 else covered > 0.75


def test_rows_that_calibrated_the_trials_also_chose_the_model(cohorts, tmp_path) -> None:
    """With a conformal metric, a second cohort takes part in the score of each trial."""
    x, y = cohorts
    trials = {"X": x[WINNER], "y": y[WINNER], "sample_ids": [f"sample_{row}" for row in WINNER]}
    with pytest.warns(UserWarning, match="40 of 40 calibration samples were used to train or select this model: sample_120"):
        calibrated, _ = _tune_and_calibrate(cohorts, tmp_path, SCORE, WINNER, metric="conformal_mean_width", conformal_calibration=trials)
    assert calibrated.conformal_guarantee_status["status"] == "invalidated"
