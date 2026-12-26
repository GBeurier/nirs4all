"""Declared folds, tags, filters, generators, classification and tuning against direct scikit-learn fits.

Replaces 1.10.0 integration tests that checked file names, private column names or finite scores.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from n4m import roles
from n4m.roles import FirstDerivative, Gaussian
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestClassifier, StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import balanced_accuracy_score, root_mean_squared_error
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.data import SpectroDataset

pytestmark = pytest.mark.sklearn

TRAIN, TOTAL = 50, 70
TOLERANCE = 5e-6
SHUFFLE = ShuffleSplit(n_splits=2, test_size=0.25, random_state=42)


@pytest.fixture(scope="module")
def cohort() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(TOTAL, 20)) + 4
    return x, x[:, :4].sum(axis=1) + 0.3 * x[:, 5] ** 2 + rng.normal(scale=0.2, size=TOTAL)


def _run(steps: list[Any], x: Any, y: np.ndarray, tmp_path: Path, **options: Any) -> Any:
    return nirs4all.run(steps, (x, y, {"train": TRAIN}), workspace_path=tmp_path, save_charts=False, verbose=0, **options)


def _rows(result: Any, **filters: Any) -> dict[tuple[str, str], dict[str, Any]]:
    rows = result.predictions.filter_predictions(**filters)
    scoped = {(row["partition"], str(row["fold_id"])): row for row in rows}
    assert len(scoped) == len(rows)
    return scoped


def _check(rows: dict[tuple[str, str], dict[str, Any]], model: Any, folds: Any, x: np.ndarray, y: np.ndarray, kept: np.ndarray | None = None) -> float:
    """Every fold and the REFIT equal ``model`` fitted on the declared rows. Return the pooled validation RMSE."""
    kept = np.arange(TRAIN) if kept is None else kept
    pooled: dict[int, list[float]] = {}
    for fold, (fit, validation) in enumerate(folds):
        fitted = clone(model).fit(x[fit], y[fit])
        for partition, ids in [("train", fit), ("val", validation)]:
            row = rows[partition, f"fold{fold}"]
            indices = np.asarray(row["sample_indices"])
            assert sorted(indices) == sorted(ids)
            np.testing.assert_allclose(np.ravel(row["y_pred"]), np.ravel(fitted.predict(x[indices])), rtol=TOLERANCE, atol=TOLERANCE)
        for index, value in zip(indices, np.ravel(row["y_pred"]), strict=True):
            pooled.setdefault(int(index), []).append(value)
    final = rows["test", "final"]
    refit = clone(model).fit(x[kept], y[kept])
    assert sorted(rows["train", "final"]["sample_indices"]) == sorted(kept)
    np.testing.assert_allclose(np.ravel(final["y_pred"]), np.ravel(refit.predict(x[final["sample_indices"]])), rtol=TOLERANCE, atol=TOLERANCE)
    measured = sorted(pooled)
    score = root_mean_squared_error(y[measured], [np.mean(pooled[index]) for index in measured])
    assert final["val_score"] == pytest.approx(score, abs=TOLERANCE)
    return score


# --- Declared folds ---------------------------------------------------------------------------------

LISTED = [(list(range(35)), list(range(35, 50))), (list(range(15, 50)), list(range(15)))]


def _records(path: Path, dump: Callable[[Any], str], folds: Any = LISTED) -> Any:
    path.write_text(dump([{"train": fit, "val": validation} for fit, validation in folds]))
    return folds


def _csv(path: Path) -> Any:
    """A column lists the training rows of one fold; its validation rows are the others."""
    path.write_text("fold_0,fold_1\n" + "".join(f"{index},{index + 25}\n" for index in range(25)))
    halves = list(range(25)), list(range(25, 50))
    return [halves, halves[::-1]]


@pytest.mark.parametrize("name, write", [
    ("folds.json", lambda path: _records(path, json.dumps)), ("folds.yaml", lambda path: _records(path, yaml.dump)), ("folds.csv", _csv),
    ("one.json", lambda path: _records(path, json.dumps, [(list(range(40)), list(range(40, 50)))])),
])
def test_fold_file_membership_drives_every_fit_and_replays(name: str, write: Any, cohort: Any, tmp_path: Path) -> None:
    x, y = cohort
    folds = write(tmp_path / name)
    model = make_pipeline(MinMaxScaler(), PLSRegression(5))
    with _run([MinMaxScaler(), {"split": str(tmp_path / name)}, PLSRegression(5)], x, y, tmp_path / "workspace") as result:
        _check(_rows(result), model, folds, x, y)
        archive = result.export(tmp_path / "model.n4a")
    (tmp_path / name).unlink()  # Prediction needs the fitted model, never the fold file.
    replay = nirs4all.predict(archive, x[TRAIN:])
    np.testing.assert_allclose(np.ravel(replay.y_pred), np.ravel(model.fit(x[:TRAIN], y[:TRAIN]).predict(x[TRAIN:])), rtol=TOLERANCE, atol=TOLERANCE)


def test_fold_file_written_from_public_rows_reproduces_the_splitter(cohort: Any, tmp_path: Path) -> None:
    x, y = cohort
    observed = []
    path = tmp_path / "folds.json"
    for number, split in enumerate([KFold(3, shuffle=True, random_state=42), {"split": str(path)}]):
        with _run([MinMaxScaler(), split, PLSRegression(5)], x, y, tmp_path / f"run-{number}") as result:
            rows = _rows(result)
        folds = [([int(i) for i in rows["train", f"fold{f}"]["sample_indices"]], [int(i) for i in rows["val", f"fold{f}"]["sample_indices"]]) for f in range(3)]
        _records(path, json.dumps, folds)
        observed.append({key: dict(zip(row["sample_indices"], np.ravel(row["y_pred"]), strict=True)) for key, row in rows.items()})
    assert observed[0].keys() == observed[1].keys()
    for key, points in observed[0].items():
        assert points == pytest.approx(observed[1][key], rel=1e-12)


# --- Tags and exclusions ----------------------------------------------------------------------------

def _outlying(cohort: Any) -> tuple[np.ndarray, np.ndarray, list[int]]:
    x, y = cohort
    y = y.copy()
    y[[3, 17, 44]] = [900.0, -900.0, 950.0]
    low, high = np.quantile(y[:TRAIN], [0.25, 0.75])
    outliers = np.flatnonzero((y[:TRAIN] < low - 1.5 * (high - low)) | (y[:TRAIN] > high + 1.5 * (high - low)))
    assert {3, 17, 44} <= set(outliers)
    return x, y, outliers.tolist()


def _iqr() -> roles.YOutlierFilter:
    return roles.YOutlierFilter(method="iqr", threshold=1.5)


@pytest.mark.parametrize("tag", [
    {"tag": _iqr()}, {"tag": {"y_outliers": _iqr(), "x_outliers": roles.HighLeverageFilter(method="pca", n_components=5)}},
    {"tag": [_iqr(), roles.YOutlierFilter(method="zscore")]},
], ids=["one", "named", "listed"])
def test_tagging_alone_never_removes_a_row(tag: Any, cohort: Any, tmp_path: Path) -> None:
    x, y, _ = _outlying(cohort)
    with _run([tag, MinMaxScaler(), SHUFFLE, PLSRegression(5)], x, y, tmp_path) as result:
        _check(_rows(result), make_pipeline(MinMaxScaler(), PLSRegression(5)), SHUFFLE.split(x[:TRAIN]), x, y)


def test_exclusion_after_a_tag_removes_the_outliers_from_every_fit(cohort: Any, tmp_path: Path) -> None:
    """The replaced tests used the ``sample_filter`` keyword, which published 1.10.0 already refused."""
    x, y, outliers = _outlying(cohort)
    with _run([{"tag": {"y_outliers": _iqr()}}, {"exclude": _iqr()}, MinMaxScaler(), SHUFFLE, PLSRegression(5)], x, y, tmp_path) as result:
        rows = _rows(result)
    for fold, (fit, _) in enumerate(SHUFFLE.split(x[:TRAIN])):
        used = np.setdiff1d(fit, outliers)
        assert sorted(rows["train", f"fold{fold}"]["sample_indices"]) == sorted(used)
        validation = rows["val", f"fold{fold}"]
        points = make_pipeline(MinMaxScaler(), PLSRegression(5)).fit(x[used], y[used]).predict(x[validation["sample_indices"]])
        np.testing.assert_allclose(np.ravel(validation["y_pred"]), np.ravel(points), rtol=TOLERANCE, atol=TOLERANCE)
    kept = np.setdiff1d(np.arange(TRAIN), outliers)
    final = rows["test", "final"]
    model = make_pipeline(MinMaxScaler(), PLSRegression(5)).fit(x[kept], y[kept])
    np.testing.assert_allclose(np.ravel(final["y_pred"]), np.ravel(model.predict(x[final["sample_indices"]])), rtol=TOLERANCE, atol=TOLERANCE)


# --- Generators, resampling and recommended preprocessing -------------------------------------------


@pytest.mark.parametrize("n_sources", [1, 2])
@pytest.mark.parametrize("save_artifacts", [False, True])
def test_resampling_interpolates_each_source_and_writes_no_spectra_file(n_sources: int, save_artifacts: bool, tmp_path: Path) -> None:
    grid, target = np.array([1000.0, 1250.0, 1500.0, 1750.0, 2000.0]), np.array([1125.0, 1375.0, 1625.0, 1875.0])
    rng = np.random.default_rng(313)
    sources = [rng.normal(size=(24, 5)) for _ in range(n_sources)]
    y = 2 * sources[0][:, 0] - sources[0][:, 1]
    dataset = SpectroDataset("resampling")
    for partition, rows in (("train", slice(0, 18)), ("test", slice(18, 24))):
        headers = {"headers": [grid.tolist()] * n_sources, "header_unit": "cm-1"} if partition == "train" else {}
        dataset.add_samples([block[rows] for block in sources] if n_sources > 1 else sources[0][rows], {"partition": partition}, **headers)
    dataset.add_targets(y)
    with nirs4all.run([roles.Resampler(target_wavelengths=target, method="linear"), KFold(2), Ridge()], dataset,
                      workspace_path=tmp_path, save_artifacts=save_artifacts, save_charts=False, verbose=0) as result:
        rows = _rows(result)
    x = np.hstack([np.stack([np.interp(target, grid, spectrum) for spectrum in block]) for block in sources])
    for key, fit in [*((("val", f"fold{i}"), fit) for i, (fit, _) in enumerate(KFold(2).split(x[:18]))), (("test", "final"), np.arange(18))]:
        np.testing.assert_allclose(np.ravel(rows[key]["y_pred"]), Ridge().fit(x[fit], y[fit]).predict(x[rows[key]["sample_indices"]]), atol=1e-5)
    assert not list(tmp_path.rglob("*.csv"))


# --- Classification ---------------------------------------------------------------------------------

def _forest(max_depth: int = 5) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=15, max_depth=max_depth, random_state=42)


def _views(*steps: Any) -> FeatureUnion:
    return FeatureUnion([("raw", FunctionTransformer()), *((type(step).__name__, step) for step in steps)])


@pytest.mark.parametrize("steps, model", [
    pytest.param([StandardScaler(), SHUFFLE, _forest()], make_pipeline(StandardScaler(), _forest()), id="scaled"),
    pytest.param([{"feature_augmentation": [Gaussian(), roles.SNV()]}, SHUFFLE, _forest()],
                 make_pipeline(_views(Gaussian(), roles.SNV()), _forest()), id="augmented-features"),
    pytest.param([{"feature_augmentation": [Gaussian(), FirstDerivative()]}, StandardScaler(), SHUFFLE, _forest()],
                 make_pipeline(_views(Gaussian(), FirstDerivative()), StandardScaler(), _forest()), id="augmented-then-scaled"),
])
def test_classifier_labels_probabilities_and_scores_match_direct_fits(steps: list[Any], model: Any, cohort: Any, tmp_path: Path) -> None:
    x, continuous = cohort
    y = np.digitize(continuous, np.quantile(continuous, [0.35, 0.7]))
    with _run(steps, x, y, tmp_path) as result:
        rows = _rows(result)
        assert result.cv_best_score == rows["val", "avg"]["val_score"]
    scopes = [(("val", f"fold{i}"), fit, ids) for i, (fit, ids) in enumerate(SHUFFLE.split(x[:TRAIN]))]
    repeated: dict[int, list[np.ndarray]] = {}
    for key, fit, ids in [*scopes, (("test", "final"), np.arange(TRAIN), np.arange(TRAIN, TOTAL))]:
        row = rows[key]
        indices = np.asarray(row["sample_indices"])
        assert sorted(indices) == sorted(ids)
        fitted = clone(model).fit(x[fit], y[fit])
        np.testing.assert_array_equal(np.ravel(row["y_pred"]), fitted.predict(x[indices]))
        np.testing.assert_allclose(row["y_proba"], fitted.predict_proba(x[indices]), atol=TOLERANCE)
        assert row[f"{key[0]}_score"] == pytest.approx(balanced_accuracy_score(y[indices], fitted.predict(x[indices])), abs=1e-9)
        if key[0] == "val":
            for index, values in zip(indices, fitted.predict_proba(x[indices]), strict=True):
                repeated.setdefault(int(index), []).append(values)
    measured = sorted(repeated)  # A row that several folds validate has the best class of its mean probabilities.
    labels = [int(np.mean(repeated[index], axis=0).argmax()) for index in measured]
    assert rows["val", "avg"]["val_score"] == pytest.approx(balanced_accuracy_score(y[measured], labels), abs=1e-9)


def test_spxy_holds_out_its_own_rows_for_a_classifier(cohort: Any, tmp_path: Path) -> None:
    """SPXY is a deterministic hold-out: the validated classifier never sees the rows it reserves."""
    x, continuous = cohort
    y = (continuous > np.median(continuous)).astype(int)
    splitter = roles.SPXY(test_size=0.25)
    fit, held_out = next(iter(splitter.split(x[:TRAIN], y[:TRAIN])))
    assert not set(fit) & set(held_out) and len(fit) + len(held_out) == TRAIN
    with _run([splitter, _forest()], x, y, tmp_path) as result:
        rows = _rows(result)
    validation, train = rows["val", "fold0"], rows["train", "fold0"]
    assert sorted(validation["sample_indices"]) == sorted(held_out) and sorted(train["sample_indices"]) == sorted(fit)
    fitted = _forest().fit(x[fit], y[fit])
    np.testing.assert_array_equal(np.ravel(validation["y_pred"]), fitted.predict(x[validation["sample_indices"]]))


@pytest.mark.xfail(raises=ValueError, strict=True, reason="a splitter after another splitter is refused by published 1.10.0 and by the current engine")
def test_folds_after_a_declared_split_are_kept(cohort: Any, tmp_path: Path) -> None:
    """The private engine of the 1.10.0 test suite trained on the last splitter. Published 1.10.0 refuses the pair."""
    x, continuous = cohort
    y = (continuous > np.median(continuous)).astype(int)
    with _run([roles.SPXY(test_size=0.25), SHUFFLE, _forest()], x, y, tmp_path) as result:
        rows = _rows(result)
    for fold, (fit, validation) in enumerate(SHUFFLE.split(x[:TRAIN])):
        row = rows["val", f"fold{fold}"]
        assert sorted(row["sample_indices"]) == sorted(validation)
        np.testing.assert_array_equal(np.ravel(row["y_pred"]), _forest().fit(x[fit], y[fit]).predict(x[row["sample_indices"]]))


# --- Tuning -----------------------------------------------------------------------------------------
