"""`nirs4all.run` through Core: what the SDK writes for Core, and the refusals that go to the Python engine."""

import json
import warnings

import numpy as np
import polars as pl
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.api import core_run
from nirs4all.data.dataset import SpectroDataset
from nirs4all.hosts import PythonHost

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


def test_every_recipe_runs_on_every_dataset_and_the_workspace_keeps_the_runs(tmp_path):
    split = KFold(3)
    recipes = [[split, {"model": Ridge(alpha=alpha)}] for alpha in (0.1, 100.0)]
    result = nirs4all.run(recipes, [(X, Y, PARTS), (X, 10 * Y, PARTS)], workspace_path=tmp_path / "workspace", random_state=5)
    assert len(result.pipelines) == 4
    assert list(result.per_dataset) == ["array_dataset", "array_dataset_2"]
    assert result.best["dataset"] == "array_dataset"
    assert result.artifacts_path == tmp_path / "workspace"
    from nirs4all_core import native_workspace

    listed = native_workspace(tmp_path / "workspace", "query", run_id=result.run_id, read_only=True)["result"]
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


def test_only_what_core_does_not_support_goes_to_the_python_engine(monkeypatch):
    refused = []

    def engine(*_args, **_options):
        refused.append(True)
        raise RuntimeError("the Python engine")

    monkeypatch.setattr("nirs4all.pipeline.dagml.public_batch.run_dagml_public", engine)
    step = {"model": Ridge()}
    with pytest.raises(RuntimeError, match="the Python engine"):
        nirs4all.run([StandardScaler(), "chart_2d", step], (X, Y, PARTS), save_charts=True)
    assert refused == [True]
    # A wrong parameter is an error of the user: no other engine tries the recipe again.
    with pytest.raises(ValueError, match="alhpa"):
        nirs4all.run([{"model": {"class": "sklearn.linear_model.Ridge", "params": {"alhpa": 1}}}], (X, Y, PARTS), save_artifacts=False)
    assert refused == [True]


def test_the_recipe_holds_names():
    steps = [roles.SNV(), StandardScaler, None, "fold_chart", {"model": PLSRegression(n_components=3)}]
    written = core_run.recipe_of(steps, PythonHost(), name="mine", random_state=7)
    assert written["dsl"] == {
        "id": "mine",
        "root_seed": 7,
        "pipeline": [
            "n4m:preprocessing.scatter.snv",
            "python:sklearn.preprocessing.StandardScaler",
            {"model": {"class": "python:sklearn.cross_decomposition.PLSRegression", "params": {"n_components": 3}}},
        ],
    }


def dataset(**columns):
    data = SpectroDataset("mixed")
    data.add_samples(X[20:], {"partition": "test"})
    data.add_samples(X[:20], {"partition": "train"})
    data.add_targets(np.concatenate([Y[20:], Y[:20]]))
    data.add_metadata(pl.DataFrame(columns or {"lot": [1] * 30}))
    return data


def test_the_rows_keep_the_order_and_the_names_of_the_user():
    record = core_run.record_of(dataset(sample_id=[f"leaf {row}" for row in range(30)], lot=[row // 3 for row in range(30)]), "")
    inner = record["dataset"]
    assert inner["sample_ids"] == [f"leaf {row}" for row in range(30)]
    assert inner["partitions"]["values"] == ["test"] * 10 + ["train"] * 20
    np.testing.assert_allclose(inner["sources"][0]["array"]["values"], np.concatenate([X[20:], X[:20]]))
    assert inner["metadata"] == {"sample_id": inner["sample_ids"], "lot": [str(row // 3) for row in range(30)]}


def test_a_name_that_repeats_is_not_a_sample():
    repeated = dataset(sample_id=[f"leaf {row % 5}" for row in range(30)])
    assert core_run.record_of(repeated, "")["dataset"]["sample_ids"] == [f"s{row}" for row in range(30)]
    with pytest.raises(core_run.UnsupportedRecipe, match="group_id"):
        core_run.record_of(dataset(group_id=[row // 5 for row in range(30)]), '{"group_by": "group_id"}')


def test_several_sources_and_the_folds_of_a_dataset_reach_core():
    data = SpectroDataset("two")
    data.add_samples([X[:, :4], X[:, 4:]], {"partition": "train"})
    data.add_targets(Y)
    folds = [(list(range(20)), list(range(20, 30))), (list(range(10, 30)), list(range(10)))]
    data.set_folds(folds)
    result = nirs4all.run([{"model": Ridge(alpha=0.5)}], data, save_artifacts=False)
    assert isinstance(result, core_run.RunResult)
    assert result.cv_best_score == pytest.approx(rmse(Ridge(alpha=0.5), folds), rel=1e-10)
    with pytest.warns(UserWarning, match="set_folds are not used: the splitter"):
        other = nirs4all.run([KFold(3), {"model": Ridge(alpha=0.5)}], data, save_artifacts=False)
    assert len({row["fold_id"] for row in other.top(None, score_scope="folds")}) == 3


def test_the_validation_rows_choose_and_the_final_model_does_not_learn_them():
    data = SpectroDataset("holdout")
    for part, rows in (("train", slice(0, 16)), ("val", slice(16, 24)), ("test", slice(24, 30))):
        data.add_samples(X[rows], {"partition": part})
    data.add_targets(Y)
    result = nirs4all.run([{"model": {"_or_": [Ridge(alpha=0.5), Ridge(alpha=500.0)]}}], data, save_artifacts=False)
    train, held, test = np.arange(16), np.arange(16, 24), np.arange(24, 30)
    assert result.cv_best_score == pytest.approx(rmse(Ridge(alpha=0.5), [(train, held)]), rel=1e-10)
    assert result.best_rmse == pytest.approx(rmse(Ridge(alpha=0.5), [(train, test)]), rel=1e-10)
    with pytest.warns(UserWarning, match="8 rows of the partition `val` are not used"):
        split = nirs4all.run([KFold(4), {"model": Ridge(alpha=0.5)}], data, save_artifacts=False)
    assert split.best_rmse == pytest.approx(rmse(Ridge(alpha=0.5), [(train, test)]), rel=1e-10)


def test_rows_without_a_target_get_a_prediction_and_no_score():
    y = Y.copy()
    y[[2, 27]] = np.nan
    item = core_run.item_of((X, y, PARTS), "")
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
    with pytest.raises(core_run.UnsupportedRecipe, match="a step changes them before `y_chart`"):
        core_run.chart_steps([{"y_processing": StandardScaler()}, "y_chart"])


def test_tuning_keeps_the_metadata_and_checks_the_score_of_the_winner():
    tuning = {
        "engine": "n4m", "sampler": "grid", "n_trials": 2, "metric": "rmse", "space": {"model.alpha": [0.1, 50.0]},
        "score_data": {"X": X[16:24], "y": Y[16:24], "metadata": {"site": ["a"] * 8}},
        "winner": {"X": X[24:], "y_true": Y[24:], "score": 123.0, "model_name": "Moisture"},
    }
    with pytest.warns(UserWarning, match="`winner` gives the score 123"):
        result = nirs4all.run([Ridge()], {"X": X[:16], "y": Y[:16], "metadata": [{"site": "b"}] * 16}, tuning=tuning, save_artifacts=False)
    assert isinstance(result, core_run.RunResult)
    assert (result.best["model_name"], list(result.tuning_best_params)) == ("Moisture", ["model.alpha"])
    assert set(result.pipeline._record["results"]["manifest"]["run"]["samples"]["metadata"]["site"]) == {"a", "b", None}


def test_the_progress_callback_follows_a_search_and_can_stop_it(tmp_path):
    options = {"engine": "n4m", "sampler": "grid", "n_trials": 3, "metric": "rmse", "space": {"model.alpha": [0.1, 5.0, 50.0]},
               "score_data": {"X": X[16:24], "y": Y[16:24]}, "storage": tmp_path.as_uri(), "study_name": "ridge"}
    data = {"X": X[:16], "y": Y[:16]}
    scores = [np.sqrt(np.mean((Ridge(alpha=alpha).fit(X[:16], Y[:16]).predict(X[16:24]) - Y[16:24]) ** 2)) for alpha in (0.1, 5.0, 50.0)]
    seen = []

    def stop(event):
        seen.append([trial["score"] for trial in event["checkpoint"]["trials"]])
        return len(seen[-1]) < 2

    with pytest.raises(Exception, match="cancelled between trials, after 2 of them"):
        nirs4all.run([Ridge()], data, tuning={**options, "progress_callback": stop}, save_artifacts=False)
    assert [len(trials) for trials in seen][-1] == 2
    seen.clear()
    result = nirs4all.run([Ridge()], data, tuning={**options, "resume": True, "progress_callback": lambda event: stop(event) and None}, save_artifacts=False)
    np.testing.assert_allclose(seen[-1], scores, rtol=1e-10)
    assert result.tuning_best_value == pytest.approx(min(scores), rel=1e-10)
    with pytest.raises(TypeError, match="must be a function"):
        nirs4all.run([Ridge()], data, tuning={**options, "progress_callback": "print"}, save_artifacts=False)


@pytest.mark.parametrize("named", [False, True])
def test_calibration_on_the_rows_of_the_run_loses_its_guarantee(named: bool) -> None:
    x = np.random.default_rng(3).normal(size=(60, 4))
    y = x[:, 0]

    def data(rows: slice, partition: str) -> SpectroDataset:
        made = SpectroDataset("made")
        made.add_samples(x[rows], {"partition": "train"})
        if partition == "both":
            made.add_samples(x[40:], {"partition": "test"})
        made.add_targets(y if partition == "both" else y[rows])
        if named:
            names = [f"leaf-{row}" for row in range(60)]
            made.add_metadata(np.array(names if partition == "both" else names[rows]).reshape(-1, 1), headers=["sample_id"])
        return made

    trained = data(slice(0, 40), "both")
    result = nirs4all.run([KFold(4), Ridge()], trained, save_artifacts=False, save_charts=False, verbose=0)

    def status(dataset: SpectroDataset, partition: str) -> str:
        source = {"dataset": dataset, "selector": {"partition": partition}, "predictor_result": result}
        source |= {"sample_id_column": "sample_id"} if named else {"sample_ids": [f"scan-{row}" for row in dataset.index_column("sample", {"partition": partition})]}
        made = nirs4all.calibrate(calibration_data=source, y_pred=y[:3], prediction_sample_ids=["a", "b", "c"], coverage=0.8)
        return str(made.conformal_guarantee_status["status"])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert status(trained, "test") == "active"
        assert status(data(slice(40, 60), "train"), "train") == "active"
    with pytest.warns(UserWarning, match="40 of 40 calibration samples were used"):
        assert status(trained, "train") == "invalidated"


@pytest.mark.parametrize("form", ["mapping", "text", "file"])
def test_the_keys_at_the_root_of_a_recipe_are_read_in_each_form(tmp_path, form):
    """A file lost its keys, and a mapping with `random_state` went to the Python engine."""
    def write(recipe):
        text = json.dumps(recipe)
        (tmp_path / "recipe.json").write_text(text)
        return {"mapping": recipe, "text": text, "file": tmp_path / "recipe.json"}[form]

    steps = [{"class": "sklearn.linear_model.Ridge"}]
    for given, seed in ((None, 7), (3, 3)):
        dsl = core_run.recipe_of(write({"random_state": 7, "other": 1, "pipeline": steps}), PythonHost(), random_state=given)["dsl"]
        assert dsl["root_seed"] == seed and dsl["other"] == 1 and "random_state" not in dsl
    with pytest.raises(ValueError, match="either 'steps' or 'pipeline', not both"):
        core_run.recipe_of(write({"steps": steps, "pipeline": steps}), PythonHost())
