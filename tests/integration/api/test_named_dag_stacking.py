"""Named base/meta models retain native ownership and export identity."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

from nirs4all.pipeline.storage import WorkspaceStore


def _run(X, y):
    import nirs4all

    result = nirs4all.run(
        [StandardScaler(), KFold(3), {"branch": {"low": [Ridge(0.1)], "high": [Ridge(100)]}}, {"merge": "predictions"}, Ridge(1)],
        (X, y), save_artifacts=False,
    )
    assert result._dagml_score_set is not None
    return result


def test_named_stacking_preserves_model_views_and_selected_exports(tmp_path, monkeypatch):
    import nirs4all

    rng = np.random.default_rng(618)
    X = rng.normal(size=(36, 5))
    y = X @ np.arange(1.0, 6.0)
    result = _run(X, y)
    assert len(result.runs) == 3
    assert len(result._dagml_refit_artifacts) == 3
    assert {row["branch_name"] for row in result.predictions.filter_predictions()} == {"low", "high", None}
    monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("export retrained"))
    for index, child in enumerate(result.runs):
        archive = result.export(tmp_path / f"producer-{index}.n4a", source=child.best)
        predicted = nirs4all.predict(archive, X).y_pred
        # Without test rows, each final model reports its training rows, the stack included.
        final_rows = child.predictions.filter_predictions(fold_id="final", partition="train", load_arrays=True)
        assert len(final_rows) == 1
        expected = final_rows[0]["y_pred"]
        np.testing.assert_array_equal(predicted, expected)
    result.close()


def test_named_stacking_double_digit_branches_keep_numeric_identity():
    import nirs4all

    rng = np.random.default_rng(620)
    X = rng.normal(size=(24, 3))
    y = X @ np.array([1.0, 2.0, 3.0])
    branches = {f"alias-{index}": [Ridge(alpha=index + 0.1)] for index in range(11)}
    result = nirs4all.run([KFold(3), {"branch": branches}, {"merge": "predictions"}, Ridge()], (X, y), save_artifacts=False)
    for index, child in enumerate(result.runs[:-1]):
        capture = child._dagml_refit_artifacts[0]
        assert capture["estimator"].alpha == index + 0.1
        assert {row["branch_name"] for row in child.predictions.filter_predictions()} == {f"alias-{index}"}
        assert {row["branch_id"] for row in child.predictions.filter_predictions()} == {index}
    result.close()


@pytest.mark.parametrize(("form", "tested", "best"), [
    ("[list, ridge]", False, "M"), ("named", False, "M"), ("[named, ridge]", False, "M"), ("[named, neighbours]", False, "B1"), ("[named, neighbours]", True, "B1"),
])
def test_every_view_of_a_run_holds_the_best_model_when_a_stack_is_involved(tmp_path, form, tested, best):
    """Compared with scikit-learn. Validation errors: neighbours 1.06, stack 1.18, ridge 1.25."""
    import nirs4all
    from nirs4all.data.predictions import Predictions

    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 6))
    y = X[:, 0] + 2 * np.abs(X[:, 1]) + 0.3 * rng.normal(size=60)
    new = rng.normal(size=(4, 6))

    def stack(named):
        bodies = {"a": [{"model": Ridge(1.0), "name": "A"}], "b": [{"model": KNeighborsRegressor(5), "name": "B"}]}
        return [KFold(3), {"branch": bodies if named else list(bodies.values())}, {"merge": "predictions"}, {"model": Ridge(0.1), "name": "M"}]

    recipe = {
        "[list, ridge]": [stack(False), [KFold(3), {"model": Ridge(1.0), "name": "A1"}]],
        "named": stack(True),
        "[named, ridge]": [stack(True), [KFold(3), {"model": Ridge(1.0), "name": "A1"}]],
        "[named, neighbours]": [stack(True), [KFold(3), {"model": KNeighborsRegressor(5), "name": "B1"}]],
    }[form]
    models = [Ridge(1.0), KNeighborsRegressor(5)]
    oof = np.zeros((60, 2))
    for train, held_out in KFold(3).split(X):
        for column, model in enumerate(models):
            oof[held_out, column] = model.fit(X[train], y[train]).predict(X[held_out])
    inputs = np.column_stack([model.fit(X, y).predict(new) for model in models])
    expected = {"M": Ridge(0.1).fit(oof, y).predict(inputs), "B1": inputs[:, 1]}[best]

    data = (np.r_[X, new], np.r_[y, new[:, 0]], {"train": 60}) if tested else (X, y)
    with nirs4all.run(recipe, data, workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
        assert (result.best["model_name"], result.best["fold_id"], result.best["partition"]) == (best, "final", "test" if tested else "train")
        assert np.isfinite(result.best_score) == tested
        archive = result.export(tmp_path / "model.n4a")
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, new, verbose=0).y_pred), expected, atol=1e-6)
    stored, = Predictions.from_workspace(tmp_path / "workspace").top(1, score_scope="refit")
    assert stored["model_name"] == best
    with WorkspaceStore.open_readonly(tmp_path / "workspace") as store:
        reopened = store.export_chain(stored["chain_id"], tmp_path / "reopened.n4a")
    np.testing.assert_allclose(np.ravel(nirs4all.predict(reopened, new, verbose=0).y_pred), expected, atol=1e-6)
    with nirs4all.retrain(archive, (X, y), verbose=0, save_charts=False) as again:
        np.testing.assert_allclose(np.ravel(nirs4all.predict(again.export(tmp_path / "again.n4a"), new, verbose=0).y_pred), expected, atol=1e-6)


def test_a_stack_of_averages_is_exported_when_it_is_the_best_pipeline(tmp_path):
    """This stack has no final row without test rows. Compared with scikit-learn."""
    import nirs4all

    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 6))
    y = X[:, 0] + 2 * np.abs(X[:, 1]) + 0.3 * rng.normal(size=60)
    new = rng.normal(size=(4, 6))
    merge = {"merge": {"predictions": [{"branch": 0}, {"branch": 1, "select": "all", "aggregate": "mean"}]}}
    stack = [KFold(3), {"branch": [[Ridge(1.0)], [KNeighborsRegressor(5), KNeighborsRegressor(9)]]}, merge, {"model": Ridge(0.1), "name": "M"}]
    models = [Ridge(1.0), KNeighborsRegressor(5), KNeighborsRegressor(9)]

    def inputs(columns):
        return np.column_stack([columns[0], (columns[1] + columns[2]) / 2])

    oof = np.zeros((3, 60))
    for train, held_out in KFold(3).split(X):
        for column, model in enumerate(models):
            oof[column, held_out] = model.fit(X[train], y[train]).predict(X[held_out])
    expected = Ridge(0.1).fit(inputs(oof), y).predict(inputs([model.fit(X, y).predict(new) for model in models]))
    with nirs4all.run([stack, [KFold(3), {"model": Ridge(1000.0), "name": "flat"}]], (X, y), workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
        assert (result.best["model_name"], result.best["partition"]) == ("M", "val")
        archive = result.export(tmp_path / "model.n4a")
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, new, verbose=0).y_pred), expected, atol=1e-6)


def test_the_best_cv_score_is_the_score_of_the_stack_and_not_of_its_best_branch() -> None:
    import nirs4all

    rng = np.random.default_rng(1)
    x = rng.normal(size=(38, 6))
    y = x[:, 0] * 2 + rng.normal(size=38) * 0.8
    branches = {"branch": {"a": [Ridge()], "b": [KNeighborsRegressor(3)]}}
    stack = [KFold(3), branches, {"merge": "predictions"}, Ridge(alpha=80.0)]
    result = nirs4all.run(stack, (x, y, {"train": 30}), verbose=0)
    rows = result.predictions.filter_predictions(partition="val", fold_id="avg", load_arrays=False)
    scores = {row["branch_name"]: row["val_score"] for row in rows}
    assert scores["a"] < scores[None]
    assert result.cv_best_score == result.best["val_score"] == scores[None]
    # The branch models stay in the results, and another pipeline is compared with the stack.
    assert result.predictions.top(1, score_scope="folds", fold_id="avg")[0]["branch_name"] == "a"
    both = nirs4all.run([stack, [KFold(3), Ridge(alpha=3.0)]], (x, y, {"train": 30}), verbose=0)
    assert scores["a"] < both.cv_best_score == both.best["val_score"] < scores[None]
