"""The role of ``val_x`` when there is no ``test_x``, or when a splitter already makes the folds.

The fixed numbers come from the published SDK 1.10.0. Each one is computed again here with scikit-learn.
Without a splitter, the validation rows choose the model: their error is a validation score, also for one model.
"""

import warnings
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

import nirs4all
from tests._core_reads import lines

pytestmark = pytest.mark.sklearn

RNG = np.random.default_rng(8)
X = RNG.normal(size=(60, 8)).astype("f4").astype(float)
Y = X[:, 0] * 2 - X[:, 3] + RNG.normal(size=60) * 0.4
TRAIN, VAL, TEST = slice(0, 36), slice(36, 48), slice(48, 60)
MEASURED = {"train_x": X[TRAIN], "train_y": Y[TRAIN], "val_x": X[VAL], "val_y": Y[VAL]}
ALIASES = {"train_x": X[TRAIN], "train_y": Y[TRAIN], "validation_x": X[VAL], "validation_y": Y[VAL]}
TESTED = {**MEASURED, "test_x": X[TEST], "test_y": Y[TEST]}
PUBLISHED_CV, PUBLISHED_VAL, PUBLISHED_TEST = 0.433291, 0.309122, 0.421810


def _rmse(left, right) -> float:
    return float(np.sqrt(np.mean((np.ravel(left) - np.ravel(right)) ** 2)))


def _error(alpha: float, rows: slice) -> float:
    return _rmse(Ridge(alpha=alpha).fit(X[TRAIN], Y[TRAIN]).predict(X[rows]), Y[rows])


def _run(tmp_path: Path, pipeline, data, **options):
    return nirs4all.run(pipeline, data, workspace_path=tmp_path / "workspace", save_charts=False, verbose=0, **options)


def test_the_published_numbers_equal_scikit_learn() -> None:
    folds = cross_val_predict(Ridge(), X[TRAIN], Y[TRAIN], cv=KFold(3))
    assert [_rmse(folds, Y[TRAIN]), _error(1.0, VAL), _error(1.0, TEST)] == pytest.approx([PUBLISHED_CV, PUBLISHED_VAL, PUBLISHED_TEST], abs=1e-6)


@pytest.mark.parametrize("data", [MEASURED, ALIASES], ids=["val_x", "validation_x"])
def test_validation_rows_measure_a_single_model(tmp_path: Path, data) -> None:
    """With a splitter the rows test the model. Without one they are its validation, and nothing tests it."""
    with _run(tmp_path / "folds", [KFold(3), Ridge()], data) as result:
        assert [result.best.score(), result.best.score(partition="test")] == pytest.approx([PUBLISHED_CV, PUBLISHED_VAL], abs=1e-5)
        row, = lines(result, partition="test", fold="refit")
    np.testing.assert_allclose(np.ravel(row["measured"]), Y[VAL], rtol=1e-6)
    with _run(tmp_path / "rows", [Ridge()], data) as result:
        assert result.best.score() == pytest.approx(PUBLISHED_VAL, abs=1e-5)
        assert np.isnan(result.best.score(partition="test"))
        assert not lines(result, partition="test")
        row, = lines(result, partition="validation", fold="folds")
    np.testing.assert_allclose(np.ravel(row["measured"]), Y[VAL], rtol=1e-6)


def test_a_splitter_chooses_between_candidates_and_the_validation_rows_measure(tmp_path: Path) -> None:
    with _run(tmp_path, [KFold(3), {"model": Ridge(), "_grid_": {"alpha": [1.0, 100.0]}}], MEASURED) as result:
        assert result.best.params["alpha"] == 1.0
        assert [result.best.score(), result.best.score(partition="test")] == pytest.approx([PUBLISHED_CV, PUBLISHED_VAL], abs=1e-5)


@pytest.mark.parametrize("pipeline", [
    [{"model": Ridge(), "_grid_": {"alpha": [1.0, 100.0]}}],
    [[Ridge(alpha=100.0)], [Ridge(alpha=1.0)]],
    [{"branch": [[Ridge(alpha=100.0)], [Ridge(alpha=1.0)]]}],
], ids=["grid", "two pipelines", "two branches"])
def test_validation_rows_that_choose_give_no_test_score(tmp_path: Path, pipeline) -> None:
    """The winner and its error are those of SDK 1.10.0, which called this error a test score."""
    errors = {alpha: _error(alpha, VAL) for alpha in (1.0, 100.0)}
    assert min(errors, key=errors.get) == 1.0
    with _run(tmp_path, pipeline, MEASURED) as result:
        assert result.best.score() == pytest.approx(PUBLISHED_VAL, abs=1e-5)
        assert np.isnan(result.best.score(partition="test"))
        assert not lines(result, partition="test")
        archive = result.export(tmp_path / "winner.n4a")
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, X[TEST]).predicted), Ridge().fit(X[TRAIN], Y[TRAIN]).predict(X[TEST]), atol=1e-5)


def test_a_splitter_leaves_the_validation_rows_out_with_a_warning(tmp_path: Path) -> None:
    with pytest.warns(UserWarning, match=r"The 12 rows .*partition `val`\) are not used"):
        result = _run(tmp_path, [KFold(3), Ridge()], TESTED)
    with result:
        assert [result.best.score(), result.best.score(partition="test")] == pytest.approx([PUBLISHED_CV, PUBLISHED_TEST], abs=1e-5)
        rows = lines(result)
    assert {len(np.ravel(row["measured"])) for row in rows if row["partition"] == "test"} == {12}
    for row in rows:
        assert not np.isin(np.round(np.ravel(row["measured"]), 5), np.round(Y[VAL], 5)).any()


@pytest.mark.parametrize("data", [MEASURED, TESTED], ids=["val_x", "val_x and test_x"])
def test_folds_choose_when_only_one_pipeline_has_a_splitter(tmp_path: Path, data) -> None:
    """An error on 12 validation rows is not compared with an RMSECV on 36 other rows."""
    folds = cross_val_predict(Ridge(alpha=100.0), X[TRAIN], Y[TRAIN], cv=KFold(3))
    with _run(tmp_path, [[Ridge(alpha=1.0)], [KFold(3), Ridge(alpha=100.0)]], data) as result:
        with pytest.raises(ValueError, match="did not choose a model together"):
            _ = result.best
        with pytest.warns(UserWarning, match="come from different rows and do not compare"):
            best, other = result.models.top(2)
        assert [best.score(), other.score()] == pytest.approx([_rmse(folds, Y[TRAIN]), PUBLISHED_VAL], abs=1e-5)


def test_a_branch_recipe_without_splitter_runs_with_and_without_test_rows(tmp_path: Path) -> None:
    pipeline = [{"branch": [[StandardScaler()], [StandardScaler(with_std=False)]]}, {"merge": "features"}, Ridge()]
    scaled = np.hstack([StandardScaler().fit(X[TRAIN]).transform(X), X - X[TRAIN].mean(axis=0)])
    predicted = Ridge().fit(scaled[TRAIN], Y[TRAIN]).predict(scaled)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*partition `val`.* are not used")
        with _run(tmp_path / "val", pipeline, MEASURED) as result:
            assert result.best.score() == pytest.approx(_rmse(predicted[VAL], Y[VAL]), abs=1e-5)
            assert np.isnan(result.best.score(partition="test"))
        with _run(tmp_path / "test", pipeline, TESTED) as result:
            assert result.best.score() == pytest.approx(_rmse(predicted[VAL], Y[VAL]), abs=1e-5)
            assert result.best.score(partition="test") == pytest.approx(_rmse(predicted[TEST], Y[TEST]), abs=1e-5)


def test_a_missing_validation_target_is_left_out_of_the_score(tmp_path: Path) -> None:
    targets = Y[VAL].copy()
    targets[3] = np.nan
    known = np.r_[0:3, 4:12]
    predicted = Ridge().fit(X[TRAIN], Y[TRAIN]).predict(X[VAL])
    with _run(tmp_path, [KFold(3), Ridge()], {**MEASURED, "val_y": targets}) as result:
        assert result.best.score(partition="test") == pytest.approx(_rmse(predicted[known], Y[VAL][known]), abs=1e-5)


@pytest.mark.parametrize("data", [{"val_x": X[VAL]}, {"val_x": X[VAL], "val_y": Y[VAL]}], ids=["features", "features and targets"])
def test_predict_accepts_validation_rows_alone(tmp_path: Path, data) -> None:
    with _run(tmp_path, [Ridge()], (X[TRAIN], Y[TRAIN])) as result:
        archive = result.export(tmp_path / "model.n4a")
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, data).predicted), Ridge().fit(X[TRAIN], Y[TRAIN]).predict(X[VAL]), atol=1e-5)
