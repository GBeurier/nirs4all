"""Classes, sites and sample names of unusual kinds. SDK 1.10.0 ran the cases of the first six tests."""

from __future__ import annotations

import datetime
import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_predict

import nirs4all
from nirs4all.data import DatasetConfigs

pytestmark = pytest.mark.sklearn

RNG = np.random.default_rng(0)
N = 45
SAMPLE = np.repeat(np.arange(15), 3)
X = np.repeat(RNG.normal(size=(15, 6)), 3, axis=0) + 0.05 * RNG.normal(size=(N, 6))
Y = X @ np.arange(1.0, 7.0) + np.repeat(RNG.normal(size=15), 3)
CLASS = np.digitize(X[:, 0], np.quantile(X[:, 0], [1 / 3, 2 / 3]))
NEW = RNG.normal(size=(8, 6))


def _run(steps: list[Any], data: Any, folder: Path) -> Any:
    return nirs4all.run(steps, data, workspace_path=folder / "ws", save_charts=False, verbose=0)


def _table(metadata: dict[str, Any], **options: Any) -> DatasetConfigs:
    return DatasetConfigs({"train_x": X, "train_y": Y, "train_m": pd.DataFrame(metadata)}, **options)


def _rmse(predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.ravel(predicted) - Y) ** 2)))


def test_a_branch_per_site_runs_with_one_site(tmp_path: Path) -> None:
    steps = [KFold(3), {"branch": {"by_metadata": "site", "steps": [Ridge()]}}, {"merge": "concat"}]
    with _run(steps, _table({"site": ["A"] * N}), tmp_path) as result:
        assert result.cv_best_score == pytest.approx(_rmse(cross_val_predict(Ridge(), X, Y, cv=KFold(3))), rel=1e-4)
        file = result.export(tmp_path / "model.n4a")
    predicted = nirs4all.predict(file, {"X": NEW, "metadata": {"site": np.array(["A"] * len(NEW))}}, verbose=0).y_pred
    np.testing.assert_allclose(np.ravel(predicted), Ridge().fit(X, Y).predict(NEW), rtol=1e-3)


@pytest.mark.parametrize("names", [[1, 2, 5], [False, True, True], [datetime.date(2024, 1, 1), datetime.date(2024, 1, 2), datetime.date(2024, 1, 3)]],
                         ids=["whole numbers", "booleans", "dates"])
def test_classes_in_an_object_array(tmp_path: Path, names: list[Any]) -> None:
    classes = np.array([names[index] for index in CLASS], dtype=object)
    codes = np.unique(classes, return_inverse=True)[1]
    with _run([KFold(3), RandomForestClassifier(20, random_state=0)], (X, classes), tmp_path) as result:
        file = result.export(tmp_path / "model.n4a")
    expected = np.unique(classes)[RandomForestClassifier(20, random_state=0).fit(X, codes).predict(NEW)]
    assert np.ravel(nirs4all.predict(file, NEW, verbose=0).y_pred).tolist() == expected.tolist()


def test_a_classifier_that_saw_one_class_predicts_it(tmp_path: Path) -> None:
    with _run([KFold(3), RandomForestClassifier(5, random_state=0)], (X, np.full(N, 3)), tmp_path) as result:
        file = result.export(tmp_path / "model.n4a")
    assert np.ravel(nirs4all.predict(file, NEW, verbose=0).y_pred).tolist() == [3.0] * len(NEW)


def test_sites_that_are_dates_are_found_again_in_predict(tmp_path: Path) -> None:
    days = np.array(["2024-01-01", "2024-01-02"], dtype="datetime64[ns]")
    with _run([KFold(3), {"branch": {"by_metadata": "site", "steps": [Ridge()]}}], _table({"site": days[np.arange(N) % 2]}), tmp_path) as result:
        file = result.export(tmp_path / "model.n4a")
    predicted = np.ravel(nirs4all.predict(file, {"X": NEW, "metadata": {"site": days[np.arange(len(NEW)) % 2]}}, verbose=0).y_pred)
    for site in (0, 1):
        expected = Ridge().fit(X[site::2], Y[site::2]).predict(NEW[site::2])
        np.testing.assert_allclose(predicted[site::2], expected, rtol=1e-3)


def test_an_infinite_sample_name_is_a_name(tmp_path: Path) -> None:
    scores = []
    for name in (99.0, np.inf):
        samples = np.where(SAMPLE == 14, name, SAMPLE.astype(float))
        with _run([KFold(3), Ridge()], _table({"sample": samples}, repetition="sample"), tmp_path / str(name)) as result:
            scores.append(result.cv_best_score)
    assert scores[0] == scores[1]


def test_the_text_nan_is_a_missing_sample_name_for_a_fold_file(tmp_path: Path) -> None:
    """NumPy writes a missing name of a text array as "nan". Rows without a name do not make a fold file wrong."""
    samples = np.array([f"s{index}" for index in SAMPLE], dtype=object)
    samples[[0, 44]] = "nan"
    folds = [{"train": train.tolist(), "val": held_out.tolist()} for train, held_out in KFold(3).split(X)]
    (tmp_path / "folds.json").write_text(json.dumps(folds))
    with pytest.warns(UserWarning, match="2 of 45 training rows have no label in 'sample'"):
        result = _run([{"split": str(tmp_path / "folds.json")}, Ridge()], _table({"sample": samples}, repetition="sample"), tmp_path)
    with result:
        assert result.cv_best_score > 0


@pytest.mark.parametrize("missing", [np.nan, None], ids=["NaN", "None"])
def test_two_group_columns_with_missing_cells_keep_the_unnamed_rows_together(tmp_path: Path, missing: Any) -> None:
    first = np.array([missing if row % 5 == 0 else row // 9 for row in range(N)], dtype=float if missing is not None else object)
    second = np.array(["a", "b", "c"] * 15)
    steps = [{"split": KFold(3), "group_by": ["block", "tray"]}, Ridge()]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = _run(steps, _table({"block": first, "tray": second}), tmp_path)
    with result:
        rows = [row for row in result.predictions.filter_predictions(partition="val", load_arrays=True) if str(row["fold_id"]).isdigit()]
        folds = [set(np.asarray(row["sample_indices"], dtype=int).tolist()) for row in rows]
    assert sorted(row for fold in folds for row in fold) == list(range(N))
    for tray in "abc":
        unnamed = {row for row in range(N) if row % 5 == 0 and second[row] == tray}
        assert sum(bool(unnamed & fold) for fold in folds) == 1


def test_scores_per_sample_with_a_missing_name(tmp_path: Path) -> None:
    samples = SAMPLE.astype(float)
    samples[SAMPLE == 3] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = _run([KFold(3), Ridge()], _table({"sample": samples}, repetition="sample"), tmp_path)
    with result:
        plain = {row["fold_id"]: row for row in result.predictions.filter_predictions(partition="val", load_arrays=True)}
        rows = [row for row in result.top(10, by_repetition="sample", score_scope="folds") if str(row["fold_id"]).isdigit()]
        assert len(rows) == 3
        for row in rows:
            held_out = np.asarray(plain[row["fold_id"]]["sample_indices"], dtype=int)
            fit = np.setdiff1d(np.arange(N), held_out)
            table = pd.DataFrame({"sample": SAMPLE[held_out], "y": Y[held_out], "p": Ridge().fit(X[fit], Y[fit]).predict(X[held_out])}).groupby("sample").mean()
            assert row["val_score"] == pytest.approx(float(np.sqrt(((table["y"] - table["p"]) ** 2).mean())), rel=1e-4)
