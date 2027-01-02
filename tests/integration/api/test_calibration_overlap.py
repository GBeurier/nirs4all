"""A calibration on samples that trained the model does not claim its coverage guarantee."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest
from n4m import roles
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data.dataset import SpectroDataset
from tests._core_reads import interval

pytestmark = pytest.mark.sklearn

TRAIN, HELD_OUT, NEW = 80, 80, 4000


@pytest.fixture(scope="module")
def cohorts() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(TRAIN + HELD_OUT + NEW, 60))
    return x, x @ rng.normal(size=60) + rng.normal(size=len(x))


def _dataset(x: np.ndarray, y: np.ndarray, parts: dict[str, int], first: int = 0) -> SpectroDataset:
    dataset, start = SpectroDataset("cohorts"), 0
    for partition, count in parts.items():
        dataset.add_samples(x[start:start + count], {"partition": partition})
        start += count
    dataset.add_targets(y[:start])
    dataset.add_metadata(np.array([f"sample_{first + row}" for row in range(start)], dtype=object)[:, None], headers=["Sample_ID"])
    dataset.set_identity_columns(sample_id="Sample_ID")
    return dataset


@pytest.fixture(scope="module")
def trained(cohorts, tmp_path_factory) -> Any:
    x, y = cohorts
    workspace = tmp_path_factory.mktemp("overlap") / "workspace"
    dataset = _dataset(x, y, {"train": TRAIN, "test": HELD_OUT})
    with nirs4all.run([KFold(4), {"model": Ridge(1e-3)}], dataset, workspace_path=workspace, save_charts=False, verbose=0) as result:
        yield result, dataset, workspace


def _source(kind: str, trained: Any) -> dict[str, Any]:
    result, _, workspace = trained
    if kind == "archive" and not (workspace / "model.n4a").exists():
        result.export(workspace / "model.n4a", contents="results")  # With the names of the samples.
    return {"model": {"run result": result, "prediction row": result.best, "archive": workspace / "model.n4a"}[kind]}


def _calibrate(dataset: SpectroDataset, partition: Any, source: dict[str, Any], cohorts: Any) -> dict[str, Any]:
    return nirs4all.calibrate(data=dataset, selector={"partition": partition}, coverages=0.9, **source)


def _new(calibrated: dict[str, Any], cohorts: Any) -> nirs4all.Predictions:
    x, y = cohorts
    points = Ridge(1e-3).fit(x[:TRAIN], y[:TRAIN]).predict(x[-NEW:])
    return nirs4all.predict_calibrated(calibrated, nirs4all.predictions(points, [f"new_{row}" for row in range(NEW)]))


def _later(calibrated: dict[str, Any]) -> nirs4all.Predictions:
    return nirs4all.predict_calibrated(calibrated, nirs4all.predictions([0.0], ["later"]))


def _coverage(calibrated: Any, cohorts: Any) -> float:
    [result] = nirs4all.conformal_metrics(_new(calibrated, cohorts), cohorts[1][-NEW:])
    return result["unit_coverage"]


def _half_width(calibrated: dict[str, Any]) -> np.ndarray:
    limits = interval(_later(calibrated), 0.9)
    return (limits.upper - limits.lower) / 2


@pytest.mark.parametrize("kind", ["run result", "prediction row", "archive"])
@pytest.mark.parametrize("partition", ["train", ["train", "test"]], ids=["training", "mixture"])
def test_training_samples_invalidate_the_guarantee(kind, partition, trained, cohorts, tmp_path) -> None:
    with pytest.warns(UserWarning, match=r"80 of (80|160) calibration samples were used to train or select this model") as caught:
        calibrated = _calibrate(trained[1], partition, _source(kind, trained), cohorts)
    assert any("the model knows already are sample_0, sample_1, " in str(entry.message) for entry in caught)
    assert calibrated["guarantee"] == "invalidated"
    assert _coverage(calibrated, cohorts) < 0.8

    nirs4all.save_workspace_calibrated_result(tmp_path / "workspace", calibrated, conformal_id="overlap")
    stored = nirs4all.load_workspace_calibrated_result(tmp_path / "workspace", "overlap")
    assert list(_later(stored).intervals["guarantee"]) == ["invalidated"]


def test_a_predictor_without_training_samples_says_that_the_overlap_is_unknown(trained, cohorts) -> None:
    x, y = cohorts
    model = Ridge(1e-3).fit(x[:TRAIN], y[:TRAIN])
    with pytest.warns(UserWarning, match="nobody could check whether the calibration samples trained this model") as caught:
        calibrated = _calibrate(trained[1], "test", {"model": model}, cohorts)
    assert sum("nobody could check" in str(entry.message) for entry in caught) == 1
    errors = np.sort(np.abs(y[TRAIN:TRAIN + HELD_OUT] - model.predict(x[TRAIN:TRAIN + HELD_OUT])))
    np.testing.assert_allclose(_half_width(calibrated), errors[72], rtol=1e-4)  # rank ceil(81 * 0.9) = 73

    assert (calibrated["guarantee"], calibrated["training_overlap"]) == ("active", "not checked")
    assert list(_later(calibrated).intervals["guarantee"]) == ["active"]


def test_a_file_without_the_names_of_the_samples_says_that_the_overlap_is_unknown(trained, cohorts, tmp_path) -> None:
    """A file holds no data of the laboratory unless the user asks for it. The names that the user gives are then compared."""
    path = trained[0].export(tmp_path / "model.n4a")
    with pytest.warns(UserWarning, match="nobody could check whether the calibration samples trained this model"):
        unknown = _calibrate(trained[1], "train", {"model": path}, cohorts)
    assert unknown["training_overlap"] == "not checked"
    with pytest.warns(UserWarning, match="80 of 80 calibration samples were used to train or select this model"):
        told = _calibrate(trained[1], "train", {"model": path, "training_ids": [f"sample_{row}" for row in range(TRAIN)]}, cohorts)
    assert told["guarantee"] == "invalidated"


@pytest.mark.parametrize("kind", ["run result", "prediction row", "archive"])
@pytest.mark.parametrize("own_dataset", [False, True], ids=["same-dataset", "own-dataset"])
def test_unseen_samples_keep_the_guarantee(kind, own_dataset, trained, cohorts) -> None:
    x, y = cohorts
    held_out = slice(TRAIN, TRAIN + HELD_OUT)
    dataset, partition = (_dataset(x[held_out], y[held_out], {"train": HELD_OUT}, first=TRAIN), "train") if own_dataset else (trained[1], "test")
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*calibration samples")
        calibrated = _calibrate(dataset, partition, _source(kind, trained), cohorts)
    assert calibrated["guarantee"] == "active"
    assert calibrated["training_overlap"] == "none"
    assert _coverage(calibrated, cohorts) > 0.85


AUGMENTATION = {"sample_augmentation": {"transformers": [roles.GaussianNoise(sigma=0.05)], "count": 1, "random_state": 1}}


@pytest.mark.parametrize("steps", [[KFold(4), AUGMENTATION], [AUGMENTATION, KFold(4)], [AUGMENTATION]], ids=["after the folds", "before the folds", "no folds"])
def test_training_samples_of_an_augmented_recipe_invalidate_the_guarantee(steps, cohorts, tmp_path) -> None:
    dataset = _dataset(*cohorts, {"train": TRAIN, "test": HELD_OUT})
    with nirs4all.run([*steps, {"model": Ridge(1e-3)}], dataset, workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        with pytest.warns(UserWarning, match="80 of 80 calibration samples were used to train or select this model") as caught:
            trained_on = _calibrate(dataset, "train", {"model": result}, cohorts)
        held_out = _calibrate(dataset, "test", {"model": result}, cohorts)
    assert any("the model knows already are sample_0, sample_1, " in str(entry.message) for entry in caught)
    assert [trained_on["guarantee"], held_out["guarantee"]] == ["invalidated", "active"]
    coverages = [_coverage(calibrated, cohorts) for calibrated in (trained_on, held_out)]
    assert coverages[0] < 0.8 and coverages[1] > 0.85


@pytest.mark.parametrize("kind", ["run result", "archive"])
def test_test_rows_calibrate_the_only_model_of_a_run_without_folds(kind, cohorts, tmp_path) -> None:
    """The run also stores these rows as ``val``, but it fits on the training rows and has nothing to choose."""
    x, y = cohorts
    dataset = _dataset(x, y, {"train": TRAIN, "test": HELD_OUT})
    with nirs4all.run([{"model": Ridge(1e-3)}], dataset, workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        source = _source(kind, (result, dataset, tmp_path))
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*calibration samples")
            calibrated = _calibrate(dataset, "test", source, cohorts)
        with pytest.warns(UserWarning, match="80 of 80 calibration samples were used"):
            assert _calibrate(dataset, "train", source, cohorts)["guarantee"] == "invalidated"
    assert calibrated["guarantee"] == "active"
    errors = np.sort(np.abs(y[TRAIN:TRAIN + HELD_OUT] - Ridge(1e-3).fit(x[:TRAIN], y[:TRAIN]).predict(x[TRAIN:TRAIN + HELD_OUT])))
    np.testing.assert_allclose(_half_width(calibrated), errors[72], rtol=1e-4)  # rank ceil(81 * 0.9) = 73
    assert _coverage(calibrated, cohorts) > 0.85


@pytest.mark.parametrize("pipeline", [
    [{"model": Ridge(), "_grid_": {"alpha": [1e-3, 100.0]}}],
    [[Ridge(1e-3)], [Ridge(100.0)]],
    [{"model": Ridge(1e-3)}, {"model": Ridge(100.0)}],
    [{"branch": [[{"model": Ridge(1e-3)}], [{"model": Ridge(100.0)}]]}],
    [{"model": Ridge(1e-3)}, AUGMENTATION, {"model": Ridge(100.0)}],
], ids=["grid", "two pipelines", "two models", "two branches", "a model before the augmentation"])
def test_test_rows_calibrate_the_chosen_model_of_a_run_without_folds(pipeline, cohorts, tmp_path) -> None:
    """Core compares the models on folds of the training rows, and the test rows only measure the chosen one."""
    dataset = _dataset(*cohorts, {"train": TRAIN, "test": HELD_OUT})
    with nirs4all.run(pipeline, dataset, workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*calibration samples")
            calibrated = _calibrate(dataset, "test", {"model": result.best}, cohorts)
        with pytest.warns(UserWarning, match="80 of 80 calibration samples were used"):
            assert _calibrate(dataset, "train", {"model": result.best}, cohorts)["guarantee"] == "invalidated"
        points = np.ravel(nirs4all.predict(result, cohorts[0][-NEW:]).predicted)
    assert calibrated["guarantee"] == "active"
    assert np.mean(np.abs(points - cohorts[1][-NEW:]) <= _half_width(calibrated)[0]) > 0.85


SCORE, WINNER = np.arange(80, 120), np.arange(120, 160)
