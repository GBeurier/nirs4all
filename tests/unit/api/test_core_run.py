"""`nirs4all.run` through Core: what the SDK writes for Core, and the refusals."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, ShuffleSplit, cross_val_score
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all import chart, open_workspace
from nirs4all.api import core_run
from nirs4all.data.dataset import SpectroDataset
from nirs4all.hosts import PythonHost
from nirs4all.operators.filters import MetadataFilter

RNG = np.random.default_rng(0)
X = RNG.normal(size=(30, 6))
Y = X[:, 0] - 0.5 * X[:, 3] + 0.1 * RNG.normal(size=30)
PARTS = {"train": np.arange(24), "test": np.arange(24, 30)}


def rmse(model, folds):
    held = np.concatenate([model.fit(X[train], Y[train]).predict(X[test]) - Y[test] for train, test in folds])
    return np.sqrt(np.mean(held**2))


def test_a_run_gives_the_scores_of_scikit_learn():
    splitter = KFold(4)
    result = nirs4all.run([StandardScaler(), splitter, {"model": Ridge(alpha=0.5)}], (X, Y, PARTS), save_artifacts=False)
    assert isinstance(result, core_run.RunResult)
    folds = [(PARTS["train"][train], PARTS["train"][test]) for train, test in splitter.split(X[:24])]
    from sklearn.pipeline import make_pipeline

    model = make_pipeline(StandardScaler(), Ridge(alpha=0.5))
    assert result.cv_best_score == pytest.approx(rmse(model, folds), rel=1e-10)
    assert result.best_rmse == pytest.approx(rmse(model, [(PARTS["train"], PARTS["test"])]), rel=1e-10)
    assert result.best["sample_indices"].tolist() == PARTS["test"].tolist()
    assert result.random_state["set_by"] == "core"


def test_a_dataset_that_describes_itself_for_io_runs_as_its_files(tmp_path):
    """The datasets of nirs4all-datasets have `to_io_spec`."""
    np.savetxt(tmp_path / "X.csv", X, delimiter=";", header=";".join("abcdef"), comments="")
    np.savetxt(tmp_path / "Y.csv", Y, header="protein", comments="")
    files = {"train_x": str(tmp_path / "X.csv"), "train_y": str(tmp_path / "Y.csv")}

    class Dataset:
        def to_io_spec(self):
            return files

    recipe = [KFold(3), {"model": Ridge(alpha=0.5)}]
    given = nirs4all.run(recipe, Dataset(), save_artifacts=False)
    assert given.cv_best_score == nirs4all.run(recipe, files, save_artifacts=False).cv_best_score
    assert len(nirs4all.run(recipe, [Dataset(), files], save_artifacts=False).pipelines) == 2


def test_every_recipe_runs_on_every_dataset_and_the_workspace_keeps_the_runs(tmp_path):
    split = KFold(3)
    recipes = [[split, {"model": Ridge(alpha=alpha)}] for alpha in (0.1, 100.0)]
    result = nirs4all.run(recipes, [(X, Y, PARTS), (X, 10 * Y, PARTS)], workspace_path=tmp_path / "workspace", random_state=5)
    assert len(result.pipelines) == 4
    assert list(result.per_dataset) == ["array_dataset", "array_dataset_2"]
    assert result.best["dataset"] == "array_dataset"
    assert result.artifacts_path == tmp_path / "workspace"

    listed = nirs4all.workspace(tmp_path / "workspace", "query", run_id=result.run_id, read_only=True)
    assert len(listed["predictions"]) == result.pipelines[0]._record["results"]["predictions"].__len__()


def test_a_run_takes_workers_and_goes_on_after_a_stop(tmp_path):
    recipe = [StandardScaler(), KFold(3), {"model": {"_or_": [Ridge(alpha=0.5), PLSRegression(2)]}}]

    def run(**options):
        return nirs4all.run(recipe, (X, Y, PARTS), save_artifacts=False, random_state=3, **options)

    whole, tasks = run(), []

    def stop(task):
        tasks.append(task)
        if len(tasks) == 6:
            raise InterruptedError("enough")

    with pytest.raises(InterruptedError, match="enough"):
        run(n_jobs=2, checkpoint=tmp_path / "run.jsonl", progress=stop)
    again = run(n_jobs=2, checkpoint=tmp_path / "run.jsonl")
    assert (again.cv_best_score, again.best_rmse) == (whole.cv_best_score, whole.best_rmse)
    assert again.best["y_pred"].tolist() == whole.best["y_pred"].tolist()
    with pytest.raises(ValueError, match="random state 3, not 4"):
        nirs4all.run(recipe, (X, Y, PARTS), save_artifacts=False, random_state=4, checkpoint=tmp_path / "run.jsonl")


def test_a_refusal_of_core_and_a_wrong_parameter_reach_the_user():
    with pytest.raises(nirs4all.UnsupportedRecipe, match="colour_by"):
        nirs4all.run([{"chart_2d": {"colour_by": "y"}}, {"model": Ridge()}], (X, Y, PARTS), save_charts=True)
    with pytest.raises(ValueError, match="alhpa"):
        nirs4all.run([{"model": {"class": "sklearn.linear_model.Ridge", "params": {"alhpa": 1}}}], (X, Y, PARTS), save_artifacts=False)


@pytest.mark.parametrize("option", ["engine", "cache", "report_naming", "continue_on_error"])
def test_an_option_that_core_does_not_have_is_refused_by_name(option: str):
    with pytest.raises(nirs4all.UnsupportedRecipe, match=f"Core does not take the option `{option}`"):
        nirs4all.run([Ridge()], (X, Y), **{option: "any"})


def test_the_recipe_holds_names():
    steps = [roles.SNV(), StandardScaler, None, "fold_chart", KFold(3), PLSRegression(n_components=3)]
    assert PythonHost().recipe(steps) == [
        "n4m:preprocessing.scatter.snv",
        "python:sklearn.preprocessing.StandardScaler",
        None,
        "fold_chart",
        {"class": "python:sklearn.model_selection.KFold", "params": {"n_splits": 3}},
        {"class": "python:sklearn.cross_decomposition.PLSRegression", "params": {"n_components": 3}},
    ]


def dataset(**columns):
    data = SpectroDataset("mixed")
    data.add_samples(X[20:], {"partition": "test"})
    data.add_samples(X[:20], {"partition": "train"})
    data.add_targets(np.concatenate([Y[20:], Y[:20]]))
    data.add_metadata(pd.DataFrame(columns or {"lot": [1] * 30}))
    return data


def test_the_rows_keep_the_order_and_the_names_of_the_user():
    record = core_run.record_of(dataset(sample_id=[f"leaf {row}" for row in range(30)], lot=[row // 3 for row in range(30)]))
    inner = record["dataset"]
    assert inner["sample_ids"] == [f"leaf {row}" for row in range(30)]
    assert inner["partitions"]["values"] == ["test"] * 10 + ["train"] * 20
    np.testing.assert_allclose(inner["sources"][0]["array"]["values"], np.concatenate([X[20:], X[:20]]))
    assert inner["metadata"] == {"sample_id": inner["sample_ids"], "lot": [row // 3 for row in range(30)]}


def test_several_sources_reach_core():
    data = SpectroDataset("two")
    data.add_samples([X[:, :4], X[:, 4:]], {"partition": "train"})
    data.add_targets(Y)
    folds = [(list(range(20)), list(range(20, 30))), (list(range(10, 30)), list(range(10)))]
    data.set_folds(folds)
    result = nirs4all.run([{"model": Ridge(alpha=0.5)}], data, save_artifacts=False)
    assert isinstance(result, core_run.RunResult)
    assert result.cv_best_score == pytest.approx(rmse(Ridge(alpha=0.5), folds), rel=1e-10)


def test_the_validation_rows_and_the_folds_of_a_dataset_reach_core():
    """Core decides which of them validate, for each recipe."""
    data = SpectroDataset("holdout")
    for part, rows in (("train", slice(0, 16)), ("val", slice(16, 24)), ("test", slice(24, 30))):
        data.add_samples(X[rows], {"partition": part})
    data.add_targets(Y)
    data.set_folds([(list(range(8)), list(range(8, 16)))])
    item = core_run.item_of(data)
    assert item["dataset"]["dataset"]["partitions"]["values"] == ["train"] * 16 + ["val"] * 8 + ["test"] * 6
    names = item["dataset"]["dataset"]["sample_ids"]
    assert item["folds"] == [{"fold_id": "fold0", "train_sample_ids": names[:8], "validation_sample_ids": names[8:16]}]
    with pytest.warns(UserWarning) as caught:
        result = nirs4all.run([[{"model": Ridge(alpha=0.5)}], [KFold(4), {"model": Ridge(alpha=0.5)}]], data, save_artifacts=False)
    said = " ".join(str(warning.message) for warning in caught)
    assert "the partition `val` of the dataset decides" in said and "the splitter of the recipe decides" in said
    train, held = np.arange(16), np.arange(16, 24)
    scores = [run.cv_best_score for run in map(core_run.RunResult, result.pipelines)]
    assert scores == pytest.approx([rmse(Ridge(alpha=0.5), [(train, held)]), rmse(Ridge(alpha=0.5), list(KFold(4).split(X[:16])))], rel=1e-10)


def test_rows_without_a_target_get_a_prediction_and_no_score():
    y = Y.copy()
    y[[2, 27]] = np.nan
    item = core_run.item_of((X, y, PARTS))
    mask = item["dataset"]["dataset"]["target_mask"]["values"]
    assert [row for row, known in enumerate(mask) if not known] == [2, 27]
    data = SpectroDataset("unknown")
    data.add_samples(X[:24], {"partition": "train"})
    data.add_targets(Y[:24])
    data.add_samples(X[24:], {"partition": "test"})
    result = nirs4all.run([{"model": Ridge(alpha=0.5)}], data, save_artifacts=False)
    fitted = Ridge(alpha=0.5).fit(X[:24], Y[:24])
    (row,) = result.filter(partition="test", fold_id="final")
    np.testing.assert_allclose(row["y_pred"].ravel(), fitted.predict(X[24:]))
    assert np.isnan(result.best_score)


def test_the_repetitions_give_scores_by_sample():
    data = dataset(leaf=[f"leaf {row // 2}" for row in range(30)])
    data.set_aggregate("leaf")
    result = nirs4all.run([{"model": Ridge(alpha=0.5)}], data, save_artifacts=False)
    order = np.concatenate([np.arange(20, 30), np.arange(20)])
    predicted = Ridge(alpha=0.5).fit(X[:20], Y[:20]).predict(X[20:]).reshape(-1, 2).mean(axis=1)
    expected = np.sqrt(np.mean((predicted - Y[order][:10].reshape(-1, 2).mean(axis=1)) ** 2))
    (row,) = result.top(1, score_scope="refit", rank_partition="test", aggregated=True)
    assert row["test_score"] == pytest.approx(expected, rel=1e-10)
    plain = dataset(leaf=[f"leaf {row // 2}" for row in range(30)])
    finished = nirs4all.run([{"model": Ridge(alpha=0.5)}], plain, save_artifacts=False)
    (later,) = finished.top(1, score_scope="refit", rank_partition="test", by_repetition="leaf")
    assert later["test_score"] == pytest.approx(expected, rel=1e-10)


def test_the_best_models_are_refitted(tmp_path):
    models = {"model": {"_or_": [Ridge(alpha=alpha) for alpha in (0.1, 1.0, 100.0)]}}
    result = nirs4all.run([KFold(3), models], (X, Y, PARTS), refit={"top_k": 2}, save_artifacts=False, results_path=tmp_path / "out")
    assert len(result.pipeline.refits) == 2
    second = result.top(2)[1]
    scores = {alpha: -cross_val_score(Ridge(alpha=alpha), X[:24], Y[:24], cv=KFold(3), scoring="neg_root_mean_squared_error").mean() for alpha in (0.1, 1.0, 100.0)}
    expected = Ridge(alpha=sorted(scores, key=scores.__getitem__)[1]).fit(X[:24], Y[:24]).predict(X[:3])
    for source in (second, result.export(tmp_path / "second.n4a", source=second)):
        np.testing.assert_allclose(np.ravel(nirs4all.predict(source, X[:3]).y_pred), expected, rtol=1e-8)
    with pytest.raises(ValueError, match="has no final model of its own"):
        result.export(tmp_path / "third.n4a", source=result.top(3)[2])
    (folder,) = (tmp_path / "out").iterdir()
    assert (folder / "model.n4a").exists()
    scores_only = nirs4all.run([KFold(3), models], (X, Y, PARTS), refit=None, results_path=tmp_path / "out", workspace_path=tmp_path / "ws")
    assert scores_only.final is None
    assert len(list((tmp_path / "out").iterdir())) == 2


def test_the_charts_of_the_rows_go_to_the_workspace(tmp_path):
    steps = ["chart_2d", {"fold_lot": {}}, KFold(3), StandardScaler(), "y_chart", {"model": Ridge()}]
    result = nirs4all.run(steps, dataset(lot=[row % 3 for row in range(30)]), workspace_path=tmp_path)
    (folder,) = (tmp_path / "charts").iterdir()
    assert folder.name == result.run_id.replace(":", "-")
    assert sorted(file.name for file in folder.iterdir()) == ["01_chart_2d.png", "02_fold_lot.png", "03_y_chart.png"]


def test_without_artifacts_the_log_names_the_best_model_and_no_chart_is_written(tmp_path, capfd):
    steps = ["chart_2d", KFold(3), {"model": {"_or_": [Ridge(alpha=1000.0), Ridge(alpha=0.1)]}}]
    result = nirs4all.run(steps, dataset(), workspace_path=tmp_path, save_artifacts=False, verbose=1)
    assert not (tmp_path / "charts").exists()
    written = capfd.readouterr()
    assert f"The best model in validation is Ridge: rmse = {result.cv_best_score:.4g}" in written.out + written.err


@pytest.mark.parametrize("keyword", ["chart_2d", "chart_3d"])
def test_a_run_keeps_its_result_when_its_charts_cannot_be_written(tmp_path, keyword):
    (tmp_path / "charts").write_text("a file with the name of the folder")
    with pytest.warns(UserWarning, match=f"The chart `{keyword}` \\(number 1\\) is not drawn: "):
        result = nirs4all.run([keyword, KFold(3), {"model": Ridge()}], dataset(), workspace_path=tmp_path)
    assert result.final is not None


def test_a_chart_that_fails_leaves_the_others(tmp_path, monkeypatch):
    draw = core_run._draw

    def broken(run, number, step, *place):
        if number == 1:
            raise IndexError("no band")
        draw(run, number, step, *place)

    monkeypatch.setattr(core_run, "_draw", broken)
    with pytest.warns(UserWarning, match="is not drawn") as told:
        result = nirs4all.run(["chart_2d", KFold(3), "y_chart", {"model": Ridge()}], dataset(), workspace_path=tmp_path)
    assert [str(one.message) for one in told if "chart" in str(one.message)] == ["The chart `chart_2d` (number 1) is not drawn: no band"]
    assert result.final is not None and [file.name for file in tmp_path.glob("charts/*/*.png")] == ["02_y_chart.png"]


def test_a_chart_shows_what_the_filters_and_the_scaler_of_python_leave(tmp_path):
    steps = [{"exclude": MetadataFilter("lot", values_to_exclude=[2])}, StandardScaler(),
             "chart_2d", {"chart_3d": {}}, KFold(3), {"model": Ridge()}]
    data = dataset(lot=[row % 3 for row in range(30)])
    result = nirs4all.run(steps, data, workspace_path=tmp_path)
    step, _ = result.pipelines[0]._record["charts"]
    [series] = [one for one in step["description"]["panels"][0]["series"] if one["kind"] == "lines"]
    spectra = data.x({}, layout="2d")
    trains = [row for row in range(10, 30) if row % 3 != 2]
    expected = StandardScaler().fit(spectra[trains]).transform(spectra)
    assert len(series["y"]) == 10 + len(trains)
    for name, line in zip(series["names"], series["y"], strict=True):
        assert np.abs(expected - np.asarray(line)).max(axis=1).min() < 1e-9, name
    assert len(list(tmp_path.glob("charts/*/*.png"))) == 2


@pytest.mark.parametrize("name", ["candlestick", "branch_summary", "pipeline_diagram"])
def test_the_charts_of_a_run_with_branches_are_drawn_twice(tmp_path, name):
    branches = {"branch": {"scaled": [StandardScaler(), Ridge()], "raw": [Ridge(alpha=10.0)]}}
    result = nirs4all.run([KFold(3), branches, {"merge": "predictions"}, Ridge()], (X, Y, PARTS), workspace_path=tmp_path)
    drawn = chart(name, result, **({} if name == "pipeline_diagram" else {"scope": "cv", "partition": "val"}))
    assert "</svg>" in drawn.svg()
    figure = drawn.figure()
    shown = [text.get_text() for text in figure.axes[0].texts] or [label.get_text() for label in figure.axes[0].get_xticklabels()]
    if name == "candlestick":
        assert any("ridge" in text for text in shown)
    else:
        assert any("scaled" in text for text in [*shown, *(label.get_text() for label in figure.axes[0].get_yticklabels())])
    plt.close(figure)


def test_tuning_keeps_the_metadata_of_the_rows():
    tuning = {
        "engine": "n4m", "sampler": "grid", "n_trials": 2, "metric": "rmse", "space": {"model.alpha": [0.1, 50.0]},
        "score_data": {"X": X[16:24], "y": Y[16:24], "metadata": {"site": ["a"] * 8}},
    }
    result = nirs4all.run([Ridge()], {"X": X[:16], "y": Y[:16], "metadata": [{"site": "b"}] * 16}, tuning=tuning, save_artifacts=False)
    assert list(result.tuning_best_params) == ["model.alpha"]
    samples = result.pipeline._record["results"]["manifest"]["run"]["samples"]
    assert set(samples["metadata"]["site"]) == {"a", "b"}


NAMED_CLASSES = {"steps": [
    {"name": "scale", "class": "sklearn.preprocessing.StandardScaler", "params": {"with_mean": False}},
    {"name": "ridge", "class": "sklearn.linear_model.Ridge", "params": {"fit_intercept": False}},
]}


@pytest.mark.parametrize(("recipe", "space", "expected"), [
    ([("identity", "passthrough"), {"name": "same", "transform": None}, ("still", {"kind": "passthrough"}), ("ridge", Ridge())],
     {"ridge.alpha": [5.0]}, Ridge(alpha=5.0)),
    (("ridge", Ridge()), {"ridge.alpha": [5.0]}, Ridge(alpha=5.0)),
    ("sklearn.dummy.DummyRegressor", {"strategy": ["median"]}, DummyRegressor(strategy="median")),
    (NAMED_CLASSES, {"scale.with_std": [False], "ridge.alpha": [5.0]}, Ridge(alpha=5.0, fit_intercept=False)),
], ids=["passthrough", "named step", "class name", "steps of classes"])
def test_the_short_forms_of_a_searched_recipe(recipe, space, expected):
    tuning = {"engine": "n4m", "sampler": "grid", "metric": "rmse", "space": space, "score_data": (X[20:], Y[20:])}
    result = nirs4all.run(recipe, (X[:20], Y[:20]), tuning=tuning, save_artifacts=False)
    predicted = expected.fit(X[:20], Y[:20]).predict(X[20:])
    assert result.tuning_best_value == pytest.approx(np.sqrt(np.mean((np.ravel(predicted) - Y[20:]) ** 2)), rel=1e-9)
    np.testing.assert_allclose(np.ravel(nirs4all.predict(result, X[20:]).y_pred), np.ravel(predicted), rtol=1e-9)


@pytest.mark.parametrize("names", [{"sample_ids": "leaf"}, {"metadata": "leaf", "repetition": "leaf"}, {"groups": "leaf"}], ids=lambda names: "-".join(names))
def test_an_option_of_the_search_does_not_change_the_reading_of_the_training_rows(names, tmp_path):
    """Two scans of each leaf, which a fold keeps together with and without `storage`."""
    leaf = np.repeat([f"leaf {row}" for row in range(10)], 2)
    data = {"X": X[:20], "y": np.repeat(Y[:10], 2)} | {key: {"leaf": leaf} if key == "metadata" else "leaf" if key == "repetition" else leaf for key in names}
    recipe = {"pipeline": [KFold(5), Ridge()], "tuning": {"space": {"model.alpha": [0.1, 50.0]}, "sampler": "grid", "metric": "rmse"}}

    def rows(**tuning):
        result = nirs4all.run(recipe, data, random_state=1, save_artifacts=False, **({"tuning": tuning} if tuning else {}))
        folds = {row["fold_id"]: list(row["sample_indices"]) for row in result.filter(partition="val")}
        return result.cv_best_score, folds

    score, folds = rows()
    stored = rows(storage=str(tmp_path / "trials"))
    assert stored == (pytest.approx(score, rel=1e-12), folds)
    assert list((tmp_path / "trials").iterdir())
    # The rows of the score take the place of the folds.
    options = {**recipe["tuning"], "score_data": (X[20:], Y[20:])}
    scored = nirs4all.run([Ridge()], data, tuning=options, random_state=1, save_artifacts=False)
    expected = [np.sqrt(np.mean((Ridge(alpha=alpha).fit(data["X"], data["y"]).predict(X[20:]) - Y[20:]) ** 2)) for alpha in (0.1, 50.0)]
    assert scored.tuning_best_value == pytest.approx(min(expected), rel=1e-9)


LINE, SCORED = (np.arange(1.0, 7.0)[:, None], 2 * np.arange(1.0, 7.0)), ([[3.0], [4.0]], [6.0, 8.0])


@pytest.mark.parametrize(("recipe", "space", "best"), [
    ("sklearn.linear_model.Ridge", {"alpha": [10.0, 0.0]}, {"alpha": 0.0}),
    ([{"name": "nothing", "transform": None}, {"name": "ridge", "model": Ridge()}], {"ridge__alpha": [10.0, 0.0]}, {"ridge__alpha": 0.0}),
    ([{"name": "scale", "class": "sklearn.preprocessing.StandardScaler"}, {"name": "ridge", "class": "sklearn.linear_model.Ridge"}],
     {"scale__with_mean": [False], "ridge__alpha": [10.0, 0.0]}, {"scale__with_mean": False, "ridge__alpha": 0.0}),
], ids=["name of a class", "empty step", "classes"])
@pytest.mark.parametrize("scored", [[*SCORED, ["a", "b"]], {"X": SCORED[0], "y": SCORED[1]}], ids=["list", "mapping"])
def test_a_search_reads_each_form_of_a_recipe_and_of_its_scored_rows(recipe, space, best, scored):
    """The targets are twice the spectra: only the ridge without a penalty has no error, and the final model keeps it."""
    result = nirs4all.run(recipe, LINE, tuning={"space": space, "sampler": "grid", "metric": "rmse", "score_data": scored}, save_artifacts=False)
    assert result.tuning_best_params == best
    assert result.tuning_best_value == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(np.ravel(nirs4all.predict(result, np.array(SCORED[0])).y_pred), SCORED[1], rtol=1e-12)


@pytest.mark.parametrize(("scored", "message"), [
    ((SCORED[0],), "takes arrays"),
    ((*SCORED, None, None, None, "more"), "takes arrays"),
    ({"dataset": LINE}, "'selector'"),
    ({"dataset": LINE, "selector": {"partition": "train"}, "X": SCORED[0], "y": SCORED[1]}, "the option `X`"),
], ids=["one field", "six fields", "no selector", "rows and arrays"])
def test_scored_rows_that_can_be_read_in_two_ways_are_refused(scored, message):
    with pytest.raises(ValueError, match=message):
        nirs4all.run([Ridge()], LINE, tuning={"space": {"model.alpha": [0.0, 1.0]}, "metric": "rmse", "score_data": scored}, save_artifacts=False)


def test_a_search_on_the_width_of_the_intervals(tmp_path):
    """The half width is the residual of rank ceil((6 + 1) * 0.8) of the calibration rows, which no model learns from."""
    alphas = [0.1, 5.0, 500.0]
    parts = {"train": slice(0, 14), "calibration_data": slice(14, 20), "score_data": slice(20, 28)}
    tuning = {"space": {"model.alpha": alphas}, "sampler": "grid", "metric": "conformal_mean_width", "coverage": 0.8,
              **{part: {"X": X[parts[part]], "y": Y[parts[part]]} for part in ("calibration_data", "score_data")}}
    models = [Ridge(alpha=alpha).fit(X[parts["train"]], Y[parts["train"]]) for alpha in alphas]
    held = parts["calibration_data"]
    widths = [2 * np.sort(np.abs(model.predict(X[held]) - Y[held]))[5] for model in models]
    result = nirs4all.run([Ridge()], (X[parts["train"]], Y[parts["train"]]), tuning=tuning, workspace_path=tmp_path, save_charts=False)
    assert result.tuning_best_value == pytest.approx(min(widths), rel=1e-10)
    # A reopened workspace has the same metric, the score of each trial and the parameters that won.
    with open_workspace(tmp_path) as workspace:
        search, = workspace.experiment(result.run_id).view["manifest"]["run"]["searches"]
    assert result.searches[0].items() >= search.items()
    assert search["metric"] == "conformal_mean_width"
    assert [trial["score"] for trial in search["trials"]] == pytest.approx(widths, rel=1e-10)
    best = int(np.argmin(widths))
    assert result.tuning_best_params == {"model.alpha": alphas[best]}
    np.testing.assert_allclose(np.ravel(nirs4all.predict(result, X[28:]).y_pred), models[best].predict(X[28:]), rtol=1e-9)
    assert any("the 8 score rows do not take part in the choice" in text for text in result.warnings)
    data = {"X": X[:14], "y": Y[:14], "metadata": {"sample_id": [f"leaf {row}" for row in range(14)]}}
    named = {"X": X[held], "y": Y[held], "metadata": {"sample_id": [f"leaf {row}" for row in range(14, 20)]}}
    alone = nirs4all.run([Ridge()], data, tuning={**tuning, "calibration_data": named, "score_data": None}, save_artifacts=False)
    assert alone.tuning_best_value == pytest.approx(min(widths), rel=1e-10)
    assert any("6 rows calibrated the intervals of each trial and chose the parameters" in text for text in alone.notices)
    with pytest.warns(UserWarning, match="6 of 6 calibration samples were used to train or select this model"):
        same = nirs4all.calibrate(alone, named, coverages=[0.8])
    assert same["guarantee"] == "invalidated"
    new = {"X": X[28:], "y": Y[28:], "metadata": {"sample_id": [f"leaf {row}" for row in range(28, len(X))]}}
    assert nirs4all.calibrate(alone, new, coverages=[0.5])["training_overlap"] == "none"
    with pytest.warns(UserWarning, match="ranks the draw of the score rows"):
        nirs4all.run([Ridge()], (X[:14], Y[:14]), tuning={**tuning, "metric": "conformal_missed_rate"}, save_artifacts=False)
    with pytest.raises(Exception, match="calibration_sample_ids"):
        nirs4all.run([Ridge()], (X[:14], Y[:14]), tuning={**tuning, "calibration_data": None}, save_artifacts=False)


@pytest.mark.parametrize("part", ["training", "calibration_data", "both"])
def test_a_calibration_does_not_promise_what_a_search_without_names_cannot_say(part):
    def rows(start, stop, named=True):
        return {"X": X[start:stop], "y": Y[start:stop]} | ({"metadata": {"sample_id": [f"leaf {row}" for row in range(start, stop)]}} if named else {})

    tuning = {"space": {"model.alpha": [0.1, 5.0]}, "sampler": "grid", "metric": "conformal_mean_width", "coverage": 0.8,
              "calibration_data": rows(14, 20, part == "training")}
    result = nirs4all.run([Ridge()], rows(0, 14, part == "calibration_data"), tuning=tuning, save_artifacts=False)
    with pytest.warns(UserWarning, match="nobody could check"):
        assert nirs4all.calibrate(result, rows(20, 28), coverages=[0.5])["training_overlap"] == "not checked"
    found = {"training": rows(14, 20), "calibration_data": rows(0, 14)}.get(part)
    if found is not None:
        with pytest.warns(UserWarning, match="were used to train or select this model"):
            assert nirs4all.calibrate(result, found, coverages=[0.5])["guarantee"] == "invalidated"


def test_the_progress_callback_follows_a_search_and_can_stop_it(tmp_path):
    options = {"engine": "n4m", "sampler": "grid", "n_trials": 3, "metric": "rmse", "space": {"model.alpha": [0.1, 5.0, 50.0]},
               "score_data": {"X": X[16:24], "y": Y[16:24]}, "storage": tmp_path.as_uri(), "study_name": "ridge"}
    data = {"X": X[:16], "y": Y[:16]}
    scores = [np.sqrt(np.mean((Ridge(alpha=alpha).fit(X[:16], Y[:16]).predict(X[16:24]) - Y[16:24]) ** 2)) for alpha in (0.1, 5.0, 50.0)]
    seen = []

    def stop(event):
        seen.append([trial["evidence"]["score"] for trial in event["checkpoint"]["trials"]])
        return len(seen[-1]) < 2

    with pytest.raises(Exception, match="cancelled between trials, after 2 of them"):
        nirs4all.run([Ridge()], data, tuning={**options, "progress_callback": stop}, save_artifacts=False)
    assert [len(trials) for trials in seen][-1] == 2
    seen.clear()
    result = nirs4all.run([Ridge()], data, tuning={**options, "resume": True, "progress_callback": lambda event: [stop(event)]}, save_artifacts=False)
    np.testing.assert_allclose(seen[-1], scores, rtol=1e-10)
    assert result.tuning_best_value == pytest.approx(min(scores), rel=1e-10)
    with pytest.raises(TypeError, match="must be a function"):
        nirs4all.run([Ridge()], data, tuning={**options, "progress_callback": "print"}, save_artifacts=False)


@pytest.mark.parametrize("form", ["mapping", "text", "file"])
def test_the_keys_at_the_root_of_a_recipe_are_read_in_each_form(tmp_path, form):
    """A file lost its keys, and a mapping with `random_state` went to the Python engine."""
    def write(recipe):
        text = json.dumps(recipe)
        (tmp_path / "recipe.json").write_text(text)
        return {"mapping": recipe, "text": text, "file": tmp_path / "recipe.json"}[form]

    steps = [{"split": "kfold"}, {"class": "sklearn.linear_model.Ridge"}]
    recipe = write({"name": "corn", "random_state": 7, "pipeline": steps})
    for given, seed in ((None, 7), (3, 3)):
        assert nirs4all.run(recipe, (X, Y), save_artifacts=False, random_state=given).random_state["seed"] == seed
    with pytest.raises(ValueError, match="under `pipeline` or under `steps`, not both"):
        nirs4all.run(write({"steps": steps, "pipeline": steps}), (X, Y), save_artifacts=False)


@pytest.mark.parametrize("suffix, text", [
    (".json", '{"pipeline": [{"class": "sklearn.linear_model.Ridge"}], "random_state": 7}\n'),
    (".yaml", "# Keep this comment.\npipeline:\n  - class: sklearn.linear_model.Ridge\nrandom_state: 7\n"),
])
def test_inline_and_file_recipes_reach_core_verbatim(tmp_path, monkeypatch, suffix, text):
    from nirs4all_core import _native

    parse = _native.recipe_source
    seen = []

    def record(source):
        seen.append(source)
        return parse(source)

    monkeypatch.setattr(_native, "recipe_source", record)
    path = tmp_path / ("recipe" + suffix)
    path.write_bytes(text.encode())
    for recipe in (text, path):
        assert nirs4all.run(recipe, (X, Y), save_artifacts=False).random_state["seed"] == 7
    assert seen == [text, text]


@pytest.mark.parametrize("form", ["json", "yaml"])
def test_a_long_recipe_on_one_line_is_no_file_name(form):
    text = json.dumps([{"class": "sklearn.linear_model.Ridge", "name": "ridge" * 1000}])
    assert nirs4all.run(text if form == "json" else f"pipeline: {text}", (X, Y), save_artifacts=False).best


@pytest.mark.parametrize("kind, name, low, high", [(float, "float", 0.1, 1.0), (int, "int", 1, 9)])
def test_a_search_takes_the_types_of_python(kind, name, low, high):
    """`(int, 1, 9)` is `("int", 1, 9)`, in `finetune_params` and in `tuning`."""
    def chosen(alpha, tuning=False):
        search = {"n_trials": 3, "seed": 2}
        if tuning:
            return nirs4all.run([KFold(3), Ridge()], (X, Y), tuning={**search, "space": {"model.alpha": alpha}}, save_artifacts=False).tuning_best_params["model.alpha"]
        return nirs4all.run([KFold(3), {"model": Ridge(), "finetune_params": {**search, "model_params": {"alpha": alpha}}}], (X, Y), save_artifacts=False).best["best_params"]["alpha"]

    expected = chosen((name, low, high))
    assert isinstance(expected, kind) and low <= expected <= high
    for written in ((kind, low, high), [kind, low, high], {"type": kind, "low": low, "high": high}):
        assert chosen(written) == expected
    assert chosen((kind, low, high), tuning=True) == chosen((name, low, high), tuning=True)


@pytest.mark.parametrize("step", ["nirs4all.operators.transforms.SavitzkyGolay", {"class": "nirs4all.operators.transforms.SavitzkyGolay"}, {"model": "nirs4all.operators.models.sklearn.nipals.PLS"}])
def test_a_class_that_left_nirs4all_names_the_migration_page(step):
    with pytest.raises(ValueError, match="nirs4all has no `nirs4all.operators.* earlier version, https://.*/migration/python_1_11.html"):
        nirs4all.run([step, Ridge()], (X, Y), save_artifacts=False)


def test_steps_shared_out_in_two_lists_are_no_recipe():
    with pytest.raises(nirs4all.UnsupportedRecipe, match=r"each list inside the list is a complete recipe.*`\[scaler, splitter, model\]`"):
        nirs4all.run([[StandardScaler(), KFold(3)], [Ridge()]], (X, Y), save_artifacts=False)


def test_a_run_changes_neither_the_arrays_nor_the_operators_of_the_user():
    """Also with steps that write on their input."""
    spectra, targets = X.copy(), Y.copy()
    steps = [KFold(3), StandardScaler(copy=False), {"y_processing": StandardScaler(copy=False)}, Ridge()]
    given = list(steps)
    nirs4all.run(steps, (spectra, targets), save_artifacts=False)
    np.testing.assert_array_equal(spectra, X)
    np.testing.assert_array_equal(targets, Y)
    assert steps == given
    assert not any(hasattr(operator, name) for operator, name in ((steps[1], "scale_"), (steps[2]["y_processing"], "scale_"), (steps[3], "coef_")))


def test_the_group_of_an_io_specification_reaches_core():
    """Without it, a splitter by group had no groups, and `KFold` separated them without a word."""
    data = dataset(batch=[f"b{row // 3}" for row in range(30)])
    data.set_identity_columns(group_id="batch")
    assert core_run.record_of(data)["dataset"]["groups"]["values"] == [f"b{row // 3}" for row in range(30)]
    with pytest.warns(UserWarning, match="KFold reads no groups"):
        nirs4all.run([KFold(3), Ridge()], data, save_artifacts=False)


def test_each_metric_of_a_regression_is_in_the_rows_ranks_and_selects():
    from scipy import stats
    from sklearn import metrics

    recipe = [KFold(4), {"model": {"_or_": [Ridge(alpha=0.5), PLSRegression(1)]}}]
    result = nirs4all.run(recipe, (X, Y, PARTS), save_artifacts=False)
    row = result.best
    y, found = np.ravel(row["y_true"]), np.ravel(row["y_pred"])
    error = found - y
    expected = {
        "r2": metrics.r2_score(y, found), "mae": metrics.mean_absolute_error(y, found), "max_error": metrics.max_error(y, found),
        "median_ae": metrics.median_absolute_error(y, found), "mape": metrics.mean_absolute_percentage_error(y, found),
        "explained_variance": metrics.explained_variance_score(y, found), "pearson_r": stats.pearsonr(y, found).statistic,
        "spearman_r": stats.spearmanr(y, found).statistic, "bias": error.mean(), "sep": error.std(), "rpd": y.std() / error.std(),
    }
    scores = row["scores"]["test"]
    assert {name: scores[name] for name in expected} == pytest.approx(expected, rel=1e-9)
    ranked = result.top(4, rank_metric="rpd", score_scope="folds")
    values = [one["scores"]["val"]["rpd"] for one in ranked]
    assert values == sorted(values, reverse=True)
    with pytest.raises(ValueError, match="`bias` has no direction; give `ascending`"):
        result.top(rank_metric="bias")
    with pytest.raises(ValueError, match="roc_auc"):
        result.top(rank_metric="roc_auc")

    chosen = nirs4all.run(recipe, (X, Y, PARTS), save_artifacts=False, selection={"metric": "r2"})
    assert chosen.cv_best["metric"] == "r2"
    assert chosen.cv_best_score == pytest.approx(max(one["scores"]["val"]["r2"] for one in result.predictions.filter_predictions(partition="val", fold_id="avg")))


def test_the_probabilities_of_a_classifier_rank_it():
    from sklearn import metrics
    from sklearn.linear_model import LogisticRegression

    classes = (Y > 0).astype(int)
    result = nirs4all.run([KFold(4), {"model": {"_or_": [LogisticRegression(C=1.0), LogisticRegression(C=1e-4)]}}], (X, classes, PARTS), save_artifacts=False)
    row = result.top(1, rank_metric="roc_auc", score_scope="folds")[0]
    y, found, chance = np.ravel(row["y_true"]), np.ravel(row["y_pred"]), np.asarray(row["y_proba"])
    expected = {
        "roc_auc": metrics.roc_auc_score(y, chance[:, -1]), "log_loss": metrics.log_loss(y, chance), "cohen_kappa": metrics.cohen_kappa_score(y, found),
        "matthews_corrcoef": metrics.matthews_corrcoef(y, found), "precision_macro": metrics.precision_score(y, found, average="macro"),
        "recall": metrics.recall_score(y, found, average="weighted"), "f1_micro": metrics.f1_score(y, found, average="micro"),
    }
    assert {name: row["scores"]["val"][name] for name in expected} == pytest.approx(expected, rel=1e-9)


def test_a_closed_result_says_that_it_is_closed(tmp_path):
    with nirs4all.run([KFold(3), {"model": Ridge()}], (X, Y, PARTS), workspace_path=tmp_path) as result:
        assert len(np.ravel(nirs4all.predict(result, X[:3]).y_pred)) == 3
    with pytest.raises(ValueError, match="This result is closed"):
        result.predict(X[:3])


def test_the_best_row_of_the_folds_predicts_with_its_final_model(tmp_path):
    """`cv_best` is the mean of the folds (`avg`): its model learned every training row."""
    recipe = [KFold(3), {"model": {"_or_": [Ridge(alpha=0.1), Ridge(alpha=50.0)]}}]
    result = nirs4all.run(recipe, (X, Y, PARTS), save_artifacts=False)
    expected = Ridge(alpha=0.1).fit(X[:24], Y[:24]).predict(X[24:])
    rows = [result.cv_best, result.top(1)[0], *result.predictions.filter_predictions(partition="val", fold_id="w_avg", variant_id=result.cv_best["variant_id"])]
    assert len(rows) == 3 and result.cv_best["fold_id"] == "avg"
    for row in rows:
        archive = result.export(tmp_path / "best.n4a", source=row)
        for model in (row, archive):
            np.testing.assert_allclose(np.ravel(nirs4all.predict(model, X[24:]).y_pred), expected, rtol=1e-6)


def test_the_row_of_the_only_fold_predicts_with_the_final_model():
    """The mean over a single split is its only fold, and both rows are those of the final model."""
    result = nirs4all.run([ShuffleSplit(1, test_size=0.25, random_state=0), {"model": Ridge()}], (X, Y, PARTS), save_artifacts=False)
    expected = Ridge().fit(X[:24], Y[:24]).predict(X[24:])
    for fold in ("fold0", "avg"):
        row, = result.predictions.filter_predictions(partition="val", fold_id=fold)
        np.testing.assert_allclose(np.ravel(nirs4all.predict(row, X[24:]).y_pred), expected, rtol=1e-6)


def test_the_row_of_one_fold_is_refused(tmp_path):
    """The final model learned other rows than the model of `fold0`, so it does not answer for it."""
    result = nirs4all.run([KFold(3), {"model": Ridge()}], (X, Y, PARTS), save_artifacts=False)
    row = result.predictions.filter_predictions(partition="val", fold_id="fold0")[0]
    for use in (lambda: nirs4all.predict(row, X[24:]), lambda: result.export(tmp_path / "fold.n4a", source=row)):
        with pytest.raises(ValueError, match="keeps no model of a single fold. Take the row `final` or `avg`"):
            use()


def test_complex_numbers_are_refused_and_not_cut_to_their_real_part():
    result = nirs4all.run([KFold(3), Ridge()], (X, Y), save_artifacts=False, verbose=0)
    for call in (lambda: nirs4all.run([KFold(3), Ridge()], (X + 1j, Y), verbose=0), lambda: nirs4all.run([KFold(3), Ridge()], (X, Y + 1j), verbose=0),
                 lambda: nirs4all.predict(result, X + 1j)):
        with pytest.raises(ValueError, match="real numbers, and not complex ones"):
            call()


@pytest.mark.parametrize("asked", ["", "from n4m import roles; roles.manifest()", "nirs4all.expand_recipe(json.loads(Path(sys.argv[1]).read_bytes()))"])
def test_a_search_can_open_two_recipes_before_the_first_fit(tmp_path, asked):
    """Looking up a Methods class before the run used to load a different copy of the library."""
    import subprocess
    import sys

    recipe = {"pipeline": [{"model": {"class": "n4m:models.regularized.ridge"}}]}
    file = tmp_path / "ridge.json"
    file.write_text(json.dumps(recipe))
    script = f"""
import sys
import numpy as np
import nirs4all
import json
from pathlib import Path
{asked}

x = np.arange(60, dtype=float).reshape(20, 3)
search = {{"n_trials": 2, "seed": 3, "space": {{"model.alpha": [0.125, 8.0]}}}}
result = nirs4all.run(sys.argv[1:], (x, np.sin(x[:, 0])), save_artifacts=False, tuning=search)
assert [len(one["trials"]) for one in result.searches] == [2, 2]
"""
    subprocess.run([sys.executable, "-c", script, str(file), json.dumps(recipe)], check=True)


def test_tuning_runs_each_dataset_and_recipe():
    recipes = [[KFold(3), Ridge()], [KFold(4), Ridge()]]
    datasets = [(X, Y), (X, 2 * Y)]
    tuning = {"sampler": "grid", "n_jobs": 1, "space": {"model.alpha": [0.1]}}
    result = nirs4all.run(recipes, datasets, tuning=tuning, save_artifacts=False)
    assert len(result.runs) == 4
    first, second, third, fourth = result.runs
    assert third.tuning_best_value == pytest.approx(2 * first.tuning_best_value)
    assert fourth.tuning_best_value == pytest.approx(2 * second.tuning_best_value)
