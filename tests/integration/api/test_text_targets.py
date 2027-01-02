"""Numbers written as text are numbers for a regressor, and labels for a classifier.

The references are direct scikit-learn fits on the measured values. A cell that
is no number, such as ``<LOD``, is a missing target: its row is left out of the
fits and of the scores, and the run names the cell.
"""

import re
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold

import nirs4all
from nirs4all.data import DatasetConfigs, SpectroDataset
from tests._core_reads import lines, numbers

pytestmark = pytest.mark.sklearn

RNG = np.random.default_rng(3)
X = RNG.normal(size=(200, 6)).astype(np.float32)
PROTEIN = np.round(30 + 5 * X[:, 0] + 2 * X[:, 1] + RNG.normal(0, 0.5, 200), 2)
FAT = np.round(8 + X[:, 2], 3)
GRADE = np.digitize(PROTEIN, [27, 33])
BAD = 4


def _dataset(y: np.ndarray, train: int = 48, test: int = 12, task: str | None = None) -> SpectroDataset:
    dataset = SpectroDataset("text")
    for partition, rows in (("train", slice(0, train)), ("test", slice(train, train + test))):
        dataset.add_samples(X[rows], {"partition": partition})
        dataset.add_targets(y[rows])
    if task is not None:
        dataset.set_task_type(task)
    return dataset


def _files(folder: Path, y: np.ndarray, **options: Any) -> dict[str, Any]:
    header = ";".join(str(1000 + column) for column in range(X.shape[1]))
    for partition, rows in (("train", slice(0, 48)), ("test", slice(48, 60))):
        np.savetxt(folder / f"X{partition}.csv", X[rows], delimiter=";", header=header, comments="")
        (folder / f"Y{partition}.csv").write_text("protein\n" + "\n".join(str(value) for value in y[rows]) + "\n", encoding="utf-8")
    return {f"{partition}_{name.lower()}": str(folder / f"{name}{partition}.csv") for partition in ("train", "test") for name in "XY"} | options


def _with(cell: Any, row: int = BAD, y: np.ndarray = PROTEIN, as_text: bool = True) -> np.ndarray:
    values = (y.astype(str) if as_text else y).astype(object)
    values[row] = cell
    return values


def _check(data: Any, tmp_path: Path, *, y: np.ndarray = PROTEIN, missing: int | None = None, train: int = 48, test: int = 12, model: Any = Ridge) -> None:
    """Folds, score, final model and reloaded archive equal direct fits on ``y``."""
    observed = np.array([row for row in range(train) if row != missing])
    held_out = np.array([row for row in range(train, train + test) if row != missing])
    with nirs4all.run([KFold(3), model()], data, workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
        rows = lines(result)
        validation = {str(row["fold"]): row for row in rows if row["partition"] == "cv"}
        errors = []
        for fold, (fit, held) in enumerate(KFold(3).split(observed)):
            expected = np.squeeze(model().fit(X[observed[fit]], y[observed[fit]]).predict(X[observed[held]]))
            np.testing.assert_array_equal(np.squeeze(validation[f"fold{fold}"]["measured"]), y[observed[held]])
            np.testing.assert_allclose(np.squeeze(validation[f"fold{fold}"]["predicted"]), expected, rtol=1e-4)
            assert validation[f"fold{fold}"]["model"].task == "regression"
            errors.append(y[observed[held]] - expected)
        assert result.best.score() == pytest.approx(np.mean(np.sqrt(np.mean(np.square(np.concatenate(errors)), axis=0))), rel=1e-4)
        final = next(row for row in rows if row["partition"] == "test" and str(row["fold"]) == "refit")
        reference = model().fit(X[observed], y[observed])
        # A test row without a target has a prediction and no score.
        tested, measured = np.arange(train, train + test), np.isin(np.arange(train, train + test), held_out)
        np.testing.assert_array_equal(np.squeeze(final["measured"])[measured], y[held_out])
        assert np.isnan(np.reshape(final["measured"], (test, -1))[~measured]).any(axis=1).all()
        np.testing.assert_allclose(np.squeeze(final["predicted"]), np.squeeze(reference.predict(X[tested])), rtol=1e-4)
        assert result.best.score(partition="test") == pytest.approx(np.mean(np.sqrt(np.mean(np.square(y[held_out] - np.squeeze(reference.predict(X[held_out]))), axis=0))), rel=1e-4)
        archive = result.export(tmp_path / "model.n4a")
    new = X[60:70]
    np.testing.assert_allclose(np.squeeze(nirs4all.predict(archive, new).predicted), np.squeeze(reference.predict(new)), rtol=1e-4)


NUMBERS = {
    "strings": PROTEIN.astype(str),
    "objects": PROTEIN.astype(str).astype(object),
    "with spaces": np.array([f" {value} " for value in PROTEIN]),
    "exponents": np.array([f"{value:.4e}" for value in PROTEIN]),
}


@pytest.mark.parametrize("case", NUMBERS)
def test_a_regressor_learns_numbers_written_as_text(case: str, tmp_path: Path) -> None:
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*not numbers.*")
        _check(_dataset(NUMBERS[case]), tmp_path)


def test_more_than_a_hundred_text_values(tmp_path: Path) -> None:
    assert len(np.unique(PROTEIN[:150])) > 100
    _check(_dataset(PROTEIN.astype(str), train=150, test=30), tmp_path, train=150, test=30)


def test_whole_numbers_as_text(tmp_path: Path) -> None:
    whole = np.round(PROTEIN).astype(int)
    _check(_dataset(whole.astype(str)), tmp_path, y=whole)


def test_two_targets_as_text(tmp_path: Path) -> None:
    both = np.column_stack([PROTEIN, FAT])
    _check(_dataset(both.astype(str)), tmp_path, y=both, model=lambda: PLSRegression(2))


@pytest.mark.parametrize("value", ["<LOD", "n.d.", "1,234.5", "12,5"])
def test_a_text_cell_is_a_missing_target_and_is_named(value: str, tmp_path: Path) -> None:
    with pytest.warns(UserWarning, match=rf"1 cells that are no number, the first one is `{re.escape(value)}` of the sample `s{BAD}`"):
        _check(_dataset(_with(value)), tmp_path, missing=BAD)


@pytest.mark.parametrize("task", [None, "regression"])
@pytest.mark.parametrize("row", [BAD, 50])
def test_a_text_cell_among_float_values(row: int, task: str | None, tmp_path: Path) -> None:
    with pytest.warns(UserWarning, match=f"row {row}: '<LOD'" if task else f"`<LOD` of the sample `s{row}`"):
        _check(_dataset(_with("<LOD", row, as_text=False), task=task), tmp_path, missing=row)


@pytest.mark.parametrize("cell", [None, "", float("nan")])
def test_an_empty_cell_is_a_missing_target(cell: Any, tmp_path: Path) -> None:
    _check(_dataset(_with(cell, as_text=cell == "")), tmp_path, missing=BAD)


def test_a_text_cell_in_one_of_two_targets(tmp_path: Path) -> None:
    both = np.column_stack([PROTEIN, FAT])
    values = both.astype(str).astype(object)
    values[BAD, 1] = "n.d."
    with pytest.warns(UserWarning, match=rf"`y1` has 1 cells that are no number, the first one is `n\.d\.` of the sample `s{BAD}`"):
        _check(_dataset(values), tmp_path, y=both, missing=BAD, model=lambda: PLSRegression(2))


@pytest.mark.parametrize("task", ["auto", "regression"])
@pytest.mark.parametrize("row", [BAD, 50])
def test_a_text_cell_in_a_target_file(row: int, task: str, tmp_path: Path) -> None:
    with pytest.warns(UserWarning, match=f"row {row}: '<LOD'" if task == "regression" else f"`<LOD` of the sample `s{row}`"):
        _check(DatasetConfigs(_files(tmp_path, _with("<LOD", row)), task_type=task), tmp_path, missing=row)


@pytest.mark.parametrize("form", ["{:,.1f}", "comma", "space"])
@pytest.mark.parametrize("source", ["array", "file"])
def test_a_column_of_numbers_with_separators_is_refused(form: str, source: str, tmp_path: Path) -> None:
    """``1,234.5``, ``1234,5`` and ``1 234,5`` are numbers, not labels for a regressor."""
    values = [f"{1000 + 100 * value:,.1f}" for value in PROTEIN]
    if form != "{:,.1f}":
        values = [value.replace(",", " " if form == "space" else "").replace(".", ",") for value in values]
    values[BAD] = ""
    data = _dataset(np.array(values)) if source == "array" else _files(tmp_path, np.array(values))
    advice = f"such as '{values[0]}'.*Write a decimal point and no thousands separator"
    with pytest.raises(ValueError, match="declare params.decimal_separator" if (form, source) == ("comma", "file") else advice):
        nirs4all.run([KFold(3), Ridge()], data, workspace_path=tmp_path / "workspace", save_charts=False, verbose=0)


def test_a_classifier_accepts_labels_with_commas(tmp_path: Path) -> None:
    labels = np.array(["1,2", "1,3", "2,3"])[GRADE]
    with nirs4all.run([StratifiedKFold(3), LogisticRegression()], _dataset(labels), workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
        archive = result.export(tmp_path / "model.n4a")
    np.testing.assert_array_equal(np.ravel(numbers(nirs4all.predict(archive, X[48:60]).predicted)), LogisticRegression().fit(X[:48], labels[:48]).predict(X[48:60]))


def test_abort_refuses_a_text_cell(tmp_path: Path) -> None:
    data = _files(tmp_path, _with("<LOD"), global_params={"na_policy": "abort"})
    with pytest.raises(ValueError, match=rf"row {BAD}: '<LOD'.*abort"):
        nirs4all.run([KFold(3), Ridge()], data, workspace_path=tmp_path / "workspace", save_charts=False, verbose=0)


@pytest.mark.parametrize("labels", [np.array(["low", "mid", "high"])[GRADE], np.array(["5", "10", "7"])[GRADE], np.array(["1", "2", "unknown"])[GRADE]], ids=["words", "digits", "mixed"])
def test_a_classifier_keeps_text_labels(labels: np.ndarray, tmp_path: Path) -> None:
    folds = StratifiedKFold(3)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*not numbers.*")
        with nirs4all.run([folds, LogisticRegression()], _dataset(labels), workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
            archive = result.export(tmp_path / "model.n4a")
    reference = LogisticRegression().fit(X[:48], labels[:48])
    np.testing.assert_array_equal(np.ravel(numbers(nirs4all.predict(archive, X[48:60]).predicted)), reference.predict(X[48:60]))


def test_a_classifier_accepts_true_and_false(tmp_path: Path) -> None:
    labels = PROTEIN > 30
    with nirs4all.run([StratifiedKFold(3), LogisticRegression()], _dataset(labels), workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
        archive = result.export(tmp_path / "model.n4a")
    reference = LogisticRegression().fit(X[:48], labels[:48])
    np.testing.assert_array_equal(np.ravel(numbers(nirs4all.predict(archive, X[48:60]).predicted)), reference.predict(X[48:60]))


@pytest.mark.parametrize("source", ["array", "file"])
def test_a_regressor_on_text_labels_gives_a_warning(source: str, tmp_path: Path) -> None:
    labels = np.array(["barley", "maize", "wheat"])[GRADE]
    data = _dataset(labels) if source == "array" else _files(tmp_path, labels)
    with pytest.warns(UserWarning, match=r"class names \(barley, maize, wheat\) and the model is a regressor.*PLSDA of n4m.roles"):
        nirs4all.run([KFold(3), PLSRegression(2)], data, workspace_path=tmp_path / "workspace", save_charts=False, verbose=0).close()
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*the model is a regressor.*")
        nirs4all.run([StratifiedKFold(3), LogisticRegression()], data, workspace_path=tmp_path / "workspace", save_charts=False, verbose=0).close()
