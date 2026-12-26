"""A metadata branch without a merge trains one independent model per partition."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data.dataset import SpectroDataset
from nirs4all.data.predictions import Predictions

pytestmark = pytest.mark.sklearn


@pytest.mark.parametrize("save_artifacts", [True, False])
@pytest.mark.filterwarnings("ignore:The workspace keeps the scores")
def test_each_partition_keeps_its_own_scores_and_export_routes_new_rows(tmp_path: Path, save_artifacts: bool) -> None:
    rng = np.random.default_rng(91)
    x = rng.normal(size=(40, 5)).astype(np.float32)
    site = np.array(["north", "south"])[np.arange(40) % 2]
    y = x[:, 0] * np.where(site == "north", 3.0, -2.0) + 5 + rng.normal(size=40) / 5
    train, test = np.arange(30), np.arange(30, 40)

    def dataset() -> SpectroDataset:
        data = SpectroDataset("sites")
        for partition, rows in (("train", train), ("test", test)):
            data.add_samples(x[rows], {"partition": partition})
            data.add_targets(y[rows])
        data.add_metadata(site[:, None], headers=["site"])
        return data

    def direct(fit: np.ndarray, query: np.ndarray) -> np.ndarray:
        return np.ravel(make_pipeline(StandardScaler(), Ridge()).fit(x[fit], y[fit]).predict(x[query]))

    recipe = [KFold(3), {"branch": {"by_metadata": "site", "steps": [StandardScaler(), {"model": Ridge()}]}}]
    project, archive = tmp_path / "workspace", tmp_path / "sites.n4a"
    with nirs4all.run(recipe, dataset(), workspace_path=project, save_artifacts=save_artifacts, save_charts=False, verbose=0) as result:
        live = result.predictions.to_dicts()
        if save_artifacts:
            result.export(archive)
    with Predictions.from_workspace(project) as reopened:
        stored = reopened.to_dicts()

    for rows in (live, stored):
        for name in ("north", "south"):
            branch = [row for row in rows if row["branch_name"] == name]
            measured = {(row["partition"], str(row["fold_id"])): row for row in branch}
            assert len(measured) == len(branch)
            for fold, (fit, validation) in enumerate(KFold(3).split(train)):
                fit, validation = fit[site[fit] == name], validation[site[validation] == name]
                row = measured["val", str(fold)]
                np.testing.assert_array_equal(row["sample_indices"], validation)
                np.testing.assert_allclose(np.ravel(row["y_pred"]), direct(fit, validation), rtol=0, atol=2e-6)
            final = measured["test", "final"]
            held_out = test[site[test] == name]
            expected = direct(train[site[train] == name], held_out)
            np.testing.assert_array_equal(final["sample_indices"], held_out)
            np.testing.assert_allclose(np.ravel(final["y_pred"]), expected, rtol=0, atol=2e-6)
            assert final["test_score"] == pytest.approx(np.sqrt(np.mean((expected - y[held_out]) ** 2)), abs=2e-6)

    if save_artifacts:
        routed = np.ravel(nirs4all.predict(archive, dataset(), verbose=0).y_pred)
        expected = np.empty(40)
        for name in ("north", "south"):
            expected[site == name] = direct(train[site[train] == name], np.flatnonzero(site == name))
        np.testing.assert_allclose(routed, expected, rtol=0, atol=2e-6)


def _three_sites() -> tuple[SpectroDataset, np.ndarray, np.ndarray, np.ndarray]:
    """80 training and 25 test rows. The model of ``north`` is accurate, the one of ``west`` is not."""
    rng = np.random.default_rng(17)
    x = rng.normal(size=(105, 5)).astype(np.float32)
    site = np.array(["north", "south", "north", "south", "west"])[np.arange(105) % 5]
    slope = {"north": 3.0, "south": -2.0, "west": 0.5}
    noise = {"north": 0.05, "south": 0.3, "west": 2.0}
    y = x[:, 0] * [slope[name] for name in site] + rng.normal(size=105) * [noise[name] for name in site]
    return _sites_dataset(x, y, site), x, y, site


def _sites_dataset(x: np.ndarray, y: np.ndarray, site: np.ndarray, task: str = "regression") -> SpectroDataset:
    data = SpectroDataset("sites")
    data.add_samples(x, {"partition": ["train"] * 80 + ["test"] * (len(x) - 80)})
    data.add_targets(y)
    data.add_metadata(site[:, None], headers=["site"])
    data.set_task_type(task)
    return data


def _by_group(model: Any, x: np.ndarray, y: np.ndarray, site: np.ndarray, fit: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """One scikit-learn model per site. Rows of a site without training rows stay NaN."""
    predicted = np.full(len(rows), np.nan)
    for name in set(site[fit]) & set(site[rows]):
        predicted[site[rows] == name] = clone(model).fit(x[fit[site[fit] == name]], y[fit[site[fit] == name]]).predict(x[rows[site[rows] == name]])
    return predicted


def _rmse(predicted: np.ndarray, measured: np.ndarray) -> float:
    return float(np.sqrt(np.mean((predicted - measured) ** 2)))


@pytest.mark.parametrize("merge", [[], [{"merge": "concat"}]], ids=["no-merge", "concat"])
@pytest.mark.filterwarnings("ignore:The workspace keeps the scores")
def test_the_headline_scores_cover_the_rows_of_all_groups(tmp_path: Path, merge: list[Any]) -> None:
    data, x, y, site = _three_sites()
    train, test = np.arange(80), np.arange(80, 105)
    held_out = np.concatenate([_by_group(Ridge(), x, y, site, fit, rows) for fit, rows in KFold(4).split(train)])
    tested = _by_group(Ridge(), x, y, site, train, test)
    recipe = [KFold(4), {"branch": {"by_metadata": "site", "steps": [{"model": Ridge()}]}}, *merge]
    with nirs4all.run(recipe, data, workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        assert (result.cv_best_score, result.best_score) == pytest.approx((_rmse(held_out, y[train]), _rmse(tested, y[test])), abs=2e-6)
        by_name = {row["branch_name"]: row["val_score"] for row in result.predictions.filter_predictions(partition="val", fold_id="avg")}
    if not merge:
        # Each group keeps its own score. SDK 1.10.0 gave the lowest one as the score of the run.
        assert by_name == pytest.approx({name: _rmse(held_out[site[train] == name], y[train][site[train] == name]) for name in ("north", "south", "west")}, abs=2e-6)
        assert min(by_name.values()) < _rmse(held_out, y[train]) / 5


@pytest.mark.parametrize("split", [[KFold(4)], []], ids=["cv", "no-splitter"])
@pytest.mark.parametrize("merge", [[], [{"merge": "concat"}]], ids=["no-merge", "concat"])
@pytest.mark.filterwarnings("ignore:The workspace keeps the scores", "ignore:No splitter")
def test_test_rows_of_an_unknown_group_are_named_in_a_warning(tmp_path: Path, merge: list[Any], split: list[Any]) -> None:
    """No model can predict them. The scores cover the other rows, as in SDK 1.10.0, which said nothing."""
    _, x, y, site = _three_sites()
    values = site.astype(object)
    values[[84, 89, 94]], values[80] = "mars", None
    test = np.setdiff1d(np.arange(80, 105), [80, 84, 89, 94])
    recipe = [*split, {"branch": {"by_metadata": "site", "steps": [{"model": Ridge()}]}}, *merge]
    with pytest.warns(UserWarning, match="4 of 25 test rows have no prediction.*of the `site` `mars`, which no training row has"):
        result = nirs4all.run(recipe, _sites_dataset(x, y, values), workspace_path=tmp_path, save_charts=False, verbose=0)
    with result:
        assert result.best_score == pytest.approx(_rmse(_by_group(Ridge(), x, y, site, np.arange(80), test), y[test]), abs=2e-6)


@pytest.mark.parametrize("split", [[KFold(4)], []], ids=["cv", "no-splitter"])
@pytest.mark.parametrize("merge", [[], [{"merge": "concat"}]], ids=["no-merge", "concat"])
@pytest.mark.filterwarnings("ignore:The workspace keeps the scores", "ignore:No splitter")
def test_rows_without_a_value_take_no_part(tmp_path: Path, merge: list[Any], split: list[Any]) -> None:
    """No branch takes them: the run leaves them out and counts them."""
    _, x, y, site = _three_sites()
    values, blank = site.astype(object), [*range(4, 28, 2), 80, 81]
    values[blank] = None
    train, test = np.setdiff1d(np.arange(80), blank), np.setdiff1d(np.arange(80, 105), blank)
    recipe = [*split, {"branch": {"by_metadata": "site", "steps": [{"model": Ridge()}]}}, *merge]
    with pytest.warns(UserWarning, match="12 of 80 training rows take no part in the run.*12 without a `site`"):
        result = nirs4all.run(recipe, _sites_dataset(x, y, values), workspace_path=tmp_path, save_charts=False, verbose=0)
    with result:
        assert result.best_score == pytest.approx(_rmse(_by_group(Ridge(), x, y, site, train, test), y[test]), abs=2e-6)
        if split:
            folds = [(train[fit], train[rows]) for fit, rows in KFold(4).split(train)]
            held_out = np.concatenate([_by_group(Ridge(), x, y, site, fit, rows) for fit, rows in folds])
            assert result.cv_best_score == pytest.approx(_rmse(held_out, y[train]), abs=2e-6)


@pytest.mark.filterwarnings("ignore:The workspace keeps the scores")
def test_a_group_that_no_fold_can_score_keeps_its_final_model(tmp_path: Path) -> None:
    """All rows of one site are in one fold, so its model exists only after the final fit."""
    _, x, y, site = _three_sites()
    order = np.concatenate([np.argsort(site[:80] != "west", kind="stable"), np.arange(80, 105)])  # the 16 rows of west first
    x, y, site = x[order], y[order], site[order]
    train, test = np.arange(80), np.arange(80, 105)
    recipe = [KFold(5), {"branch": {"by_metadata": "site", "steps": [{"model": Ridge()}]}}]
    with pytest.warns(UserWarning, match="16 training rows cannot be predicted in cross-validation.*west"):
        result = nirs4all.run(recipe, _sites_dataset(x, y, site), workspace_path=tmp_path, save_charts=False, verbose=0)
    with result:
        tested = _by_group(Ridge(), x, y, site, train, test)
        assert result.best_score == pytest.approx(_rmse(tested, y[test]), abs=2e-6)
        row, = [row for row in result.predictions.filter_predictions(partition="test", fold_id="final") if row["branch_name"] == "west"]
        np.testing.assert_allclose(np.ravel(row["y_pred"]), tested[site[test] == "west"], rtol=0, atol=2e-6)
        held_out = np.concatenate([_by_group(Ridge(), x, y, site, fit, rows) for fit, rows in KFold(5).split(train)])
        scored = np.isfinite(held_out)
        assert scored.sum() == 64
        assert result.cv_best_score == pytest.approx(_rmse(held_out[scored], y[train][scored]), abs=2e-6)


@pytest.mark.parametrize("branch_first", [False, True])
@pytest.mark.filterwarnings("ignore:16 training rows cannot be predicted", "ignore:The workspace keeps the scores")
def test_a_recipe_scored_on_fewer_rows_does_not_win(tmp_path: Path, branch_first: bool) -> None:
    """The rows of "west" are hard, and only the plain model predicts them in cross-validation."""
    rng = np.random.default_rng(5)
    x = rng.normal(size=(60, 5))
    site = np.array(["west"] * 16 + ["north", "south"] * 22)
    y = x[:, 0] * 2 + rng.normal(size=60) / 5
    y[:16] += 40 * rng.normal(size=16)
    data = SpectroDataset("sites")
    for partition, rows in (("train", slice(0, 48)), ("test", slice(48, 60))):
        data.add_samples(x[rows], {"partition": partition})
        data.add_targets(y[rows])
    data.add_metadata(site[:, None], headers=["site"])

    plain = [KFold(3), {"model": Ridge()}]
    branch = [KFold(3), {"branch": {"by_metadata": "site", "steps": [{"model": Ridge()}]}}]
    recipes = [branch, plain] if branch_first else [plain, branch]
    with pytest.warns(UserWarning, match="Not ranked.*no prediction for 16 training rows"):
        result = nirs4all.run(recipes, data, workspace_path=tmp_path, save_charts=False, verbose=0)

    predicted = np.empty(48)
    for fit, validation in KFold(3).split(x[:48]):
        predicted[validation] = Ridge().fit(x[fit], y[fit]).predict(x[validation])
    expected = Ridge().fit(x[:48], y[:48]).predict(x[48:])
    assert len(result.cv_best["sample_indices"]) == 48
    assert result.cv_best_score == pytest.approx(np.sqrt(np.mean((predicted - y[:48]) ** 2)), abs=2e-5)
    np.testing.assert_allclose(np.ravel(result.best["y_pred"]), expected, rtol=0, atol=2e-5)
    archive = result.export(tmp_path / "best.n4a")
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, x[48:], verbose=0).y_pred), expected, rtol=0, atol=2e-5)


@pytest.mark.parametrize("merge", [[], [{"merge": "concat"}]], ids=["no-merge", "concat"])
@pytest.mark.filterwarnings("ignore:The workspace keeps the scores")
def test_a_group_with_a_single_class_is_classified(tmp_path: Path, merge: list[Any]) -> None:
    """All rows of ``west`` have class 1. Its probability of class 0 is zero, as with scikit-learn."""
    _, x, y, site = _three_sites()
    label = np.where(site == "west", 1, y > 0).astype(int)
    train, test = np.arange(80), np.arange(80, 105)
    model = KNeighborsClassifier(3)
    held_out = np.concatenate([_by_group(model, x, label, site, fit, rows) for fit, rows in KFold(4).split(train)])
    tested = _by_group(model, x, label, site, train, test)
    recipe = [KFold(4), {"branch": {"by_metadata": "site", "steps": [{"model": model}]}}, *merge]
    data = _sites_dataset(x, label, site, "binary_classification")
    with nirs4all.run(recipe, data, workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        expected = balanced_accuracy_score(label[train], held_out), balanced_accuracy_score(label[test], tested)
        assert (result.cv_best_score, result.best_score) == pytest.approx(expected, abs=1e-12)
        rows = result.predictions.filter_predictions(partition="test", fold_id="final")
    if not merge:
        west, = [row for row in rows if row["branch_name"] == "west"]
        np.testing.assert_array_equal(np.reshape(west["y_proba"], (-1, 2)), np.tile([0.0, 1.0], (5, 1)))


@pytest.mark.parametrize("batch", ["datasets", "pipelines"])
@pytest.mark.filterwarnings("ignore:The workspace keeps the scores")
def test_a_batch_exports_the_run_of_the_given_row(tmp_path: Path, batch: str) -> None:
    """The best row covers all groups, and each group has its own rows. All lead to the file of their run."""
    _, x, y, site = _three_sites()
    test, train = np.arange(80, 105), np.arange(80)
    query = {"X": x[test], "metadata": {"site": site[test].tolist()}}

    def recipe(alpha: float) -> list[Any]:
        return [KFold(4), {"branch": {"by_metadata": "site", "steps": [{"model": Ridge(alpha)}]}}]

    # The second run of each batch has the larger error.
    if batch == "datasets":
        measured = [y, y + 3 * np.random.default_rng(2).normal(size=105)]
        alphas, datasets = [1.0, 1.0], [_sites_dataset(x, target, site) for target in measured]
        for name, data in zip("ab", datasets, strict=True):
            data.name = name
        result = nirs4all.run(recipe(1.0), datasets, workspace_path=tmp_path / "workspace", save_charts=False, verbose=0)
    else:
        measured, alphas = [y, y], [1.0, 200.0]
        result = nirs4all.run([recipe(alpha) for alpha in alphas], _sites_dataset(x, y, site), workspace_path=tmp_path / "workspace", save_charts=False, verbose=0)
    expected = [_by_group(Ridge(alpha), x, target, site, train, test) for alpha, target in zip(alphas, measured, strict=True)]
    assert not np.allclose(*expected, atol=0.01)

    def check(name: str, run: int, **source: Any) -> None:
        archive = result.export(tmp_path / f"{name}.n4a", **source)
        np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, query, verbose=0).y_pred), expected[run], rtol=0, atol=1e-5)

    with result:
        check("default", 0)
        check("best", 0, source=result.best)
        check("cv_best", 0, source=result.cv_best)
        for run, child in enumerate(result.runs):
            for row in child.predictions.filter_predictions(partition="test", fold_id="final"):
                check(f"{run}-{row['branch_name']}", run, source=row)


@pytest.mark.parametrize("merge", [[], [{"merge": "concat"}]], ids=["no-merge", "concat"])
def test_a_branch_by_a_missing_column_names_the_available_columns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, merge: list[Any]) -> None:
    monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("unexpected model fit"))
    recipe = [KFold(4), {"branch": {"by_metadata": "farm", "steps": [{"model": Ridge()}]}}, *merge]
    with pytest.raises(ValueError, match="no metadata column `farm`; they have `site`"):
        nirs4all.run(recipe, _three_sites()[0], workspace_path=tmp_path, save_charts=False, verbose=0)


def test_a_nan_beside_text_is_an_empty_cell(tmp_path: Path) -> None:
    """pandas writes an empty cell of a text column as NaN."""
    rng = np.random.default_rng(5)
    x = rng.normal(size=(60, 4))
    site = np.array(["north", "south"], dtype=object)[np.arange(60) % 2]
    site[::7] = np.nan
    group = site.astype(str)
    y = x[:, 0] + 10 * (group == "south")
    recipe = [KFold(3), {"branch": {"by_metadata": "site", "steps": [Ridge()]}}, {"merge": "concat"}]
    with nirs4all.run(recipe, {"X": x, "y": y, "metadata": {"site": site}}, workspace_path=tmp_path / "ws", save_charts=False, verbose=0) as result:
        archive = result.export(tmp_path / "model.n4a")
    rows = np.flatnonzero(group[:9] != "nan")
    predicted = np.ravel(nirs4all.predict(archive, {"X": x[rows], "metadata": {"site": site[rows]}}, verbose=0).y_pred)
    expected = [Ridge().fit(x[group == group[row]], y[group == group[row]]).predict(x[[row]])[0] for row in rows]
    np.testing.assert_allclose(predicted, expected, rtol=1e-4, atol=1e-4)
    with pytest.raises(Exception, match="has no group for 2 row.*The groups of the training rows are `north`, `south`"):
        nirs4all.predict(archive, {"X": x[:9], "metadata": {"site": site[:9]}}, verbose=0)
