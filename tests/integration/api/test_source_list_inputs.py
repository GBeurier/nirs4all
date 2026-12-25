"""A list of arrays as X holds one array per source, in a tuple as in a mapping."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all

pytestmark = pytest.mark.sklearn

RNG = np.random.default_rng(5)
SOURCES = {
    "one source": [RNG.normal(size=(60, 12))],
    "same widths": [RNG.normal(size=(60, 12)), RNG.normal(size=(60, 12))],
    "other widths": [RNG.normal(size=(60, 12)), RNG.normal(size=(60, 7)), RNG.normal(size=(60, 3))],
}
TRAIN, TEST = np.arange(48), np.arange(48, 60)


def _targets(sources: list[np.ndarray]) -> np.ndarray:
    return sources[0][:, 0] + 2 * sources[-1][:, 1] + np.random.default_rng(1).normal(0, 0.1, 60)


def _validation(data: Any, workspace: Path) -> np.ndarray:
    with nirs4all.run([KFold(3), {"model": Ridge()}], data, workspace_path=workspace, save_charts=False, verbose=0) as result:
        rows = {str(row["fold_id"]): np.ravel(row["y_pred"]) for row in result.predictions.filter_predictions(partition="val", load_arrays=True)}
    return np.concatenate([rows[str(fold)] for fold in range(3)])


@pytest.mark.parametrize("case", SOURCES)
def test_tuple_mapping_and_direct_fit_agree(case: str, tmp_path: Path) -> None:
    sources = SOURCES[case]
    y, x = _targets(sources), np.hstack(sources)
    expected = np.concatenate([Ridge().fit(x[train], y[train]).predict(x[held]) for train, held in KFold(3).split(x)])
    forms = {
        "tuple": (sources, y),
        "mapping": {"X": sources, "y": y},
        "metadata": {"X": sources, "y": y, "metadata": {"site": np.arange(60) % 2}},
    }
    for name, data in forms.items():
        np.testing.assert_allclose(_validation(data, tmp_path / name), expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("case", SOURCES)
def test_held_out_rows_and_prediction_accept_the_same_list(case: str, tmp_path: Path) -> None:
    sources = SOURCES[case]
    y, x = _targets(sources), np.hstack(sources)
    expected = Ridge().fit(x[TRAIN], y[TRAIN]).predict(x[TEST])
    with nirs4all.run(
        [KFold(3), {"model": Ridge()}], (sources, y, {"train": 48}), workspace_path=tmp_path / "workspace", save_charts=False, verbose=0,
    ) as result:
        row, = result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)
        np.testing.assert_allclose(np.ravel(row["y_pred"]), expected, rtol=1e-4, atol=1e-5)
        archive = result.export(tmp_path / "model.n4a")
    held = [source[TEST] for source in sources]
    for data in ((held, y[TEST]), {"X": held}):
        np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, data).y_pred), expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize(("data", "message"), [
    (([np.ones((6, 2)), np.ones((5, 2))], np.arange(6.0)), r"same number of rows, got \[6, 5\]"),
    (([np.ones((6, 2)), np.ones((6, 2))], np.arange(5.0)), "X and y must have the same number of rows"),
    ((np.ones((6, 2)), np.arange(6.0), np.ones((3, 2)), np.arange(3.0)), "train_x"),
])
def test_inconsistent_arrays_are_refused(data: Any, message: str, tmp_path: Path) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        nirs4all.run([Ridge()], data, workspace_path=tmp_path / "workspace", save_charts=False, verbose=0)


class RowMean(StandardScaler):
    """It reads any number of columns."""

    def fit(self, X: np.ndarray, y: Any = None, sample_weight: Any = None) -> Any:
        return self

    def transform(self, X: np.ndarray, copy: Any = None) -> np.ndarray:
        return np.asarray(X).mean(axis=1, keepdims=True)


@pytest.mark.parametrize("steps", [
    [{"feature_augmentation": [StandardScaler(), MinMaxScaler()], "action": "extend"}, KFold(3), Ridge()],
    [{"concat_transform": [MinMaxScaler(), StandardScaler()]}, KFold(3), Ridge()],
    [KFold(3), {"branch": [[StandardScaler(), Ridge()], [MinMaxScaler(), Ridge()]]}, {"merge": "predictions"}, Ridge()],
    [StandardScaler(), KFold(3), {"model": {"class": "n4m.roles.PLSRegression", "params": {"n_components": 2}}}],
], ids=["feature_augmentation", "concat_transform", "stack", "n4m model"])
def test_every_recipe_gives_both_numbers_of_columns(steps: list[Any], tmp_path: Path) -> None:
    x = SOURCES["one source"][0]
    with nirs4all.run(steps, (x, x[:, 0]), workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
        archive = result.export(tmp_path / "model.n4a")
        for source in ({"model": archive}, {"model": result.best, "trust_host_state": True}):
            with pytest.raises(ValueError, match=r"^The model was trained on 12 columns, and these data have 9\."):
                nirs4all.predict(data=x[:, :9], **source)


def test_a_recipe_that_reads_any_number_of_columns_still_predicts(tmp_path: Path) -> None:
    x = SOURCES["one source"][0]
    with nirs4all.run([RowMean(), KFold(3), Ridge()], (x, x[:, 0]), workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
        archive = result.export(tmp_path / "model.n4a")
    expected = Ridge().fit(RowMean().transform(x), x[:, 0]).predict(RowMean().transform(x[:, :9]))
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, x[:, :9]).y_pred), expected, rtol=1e-4, atol=1e-5)


def test_prediction_with_other_columns_gives_both_numbers(tmp_path: Path) -> None:
    sources = SOURCES["other widths"]
    with nirs4all.run([KFold(3), {"model": Ridge()}], (sources, _targets(sources)), workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
        archive = result.export(tmp_path / "model.n4a")
    with pytest.raises(ValueError, match=r"^The model was trained on 22 columns, and these data have 12 \+ 7\."):
        nirs4all.predict(archive, {"X": sources[:2]})
