"""`nirs4all.run` through Core: what the SDK writes for Core, and the refusals that go to the Python engine."""

import json

import numpy as np
import polars as pl
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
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


def test_only_what_core_does_not_support_goes_to_the_python_engine(monkeypatch):
    refused = []

    def engine(*_args, **_options):
        refused.append(True)
        raise RuntimeError("the Python engine")

    monkeypatch.setattr("nirs4all.pipeline.dagml.public_batch.run_dagml_public", engine)
    step = {"model": Ridge()}
    with pytest.raises(RuntimeError, match="the Python engine"):
        nirs4all.run([{"chart_2d": {}}, step], (X, Y, PARTS), save_charts=True)
    assert refused == [True]
    # A wrong parameter is an error of the user: no other engine tries the recipe again.
    with pytest.raises(ValueError, match="alhpa"):
        nirs4all.run([{"model": {"class": "sklearn.linear_model.Ridge", "params": {"alhpa": 1}}}], (X, Y, PARTS), save_artifacts=False)
    assert refused == [True]


def test_the_recipe_holds_names():
    steps = [roles.SNV(), StandardScaler, None, "fold_chart", {"model": PLSRegression(n_components=3)}]
    written = core_run.recipe_of(steps, PythonHost(), name="mine", random_state=7, charts=False)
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
    assert inner["metadata"] == {"lot": [str(row // 3) for row in range(30)]}


def test_a_name_that_repeats_is_not_a_sample():
    repeated = dataset(sample_id=[f"leaf {row % 5}" for row in range(30)])
    assert core_run.record_of(repeated, "")["dataset"]["sample_ids"] == [f"s{row}" for row in range(30)]
    with pytest.raises(core_run.UnsupportedRecipe, match="sample_id"):
        core_run.record_of(repeated, '{"group_by": "sample_id"}')


@pytest.mark.parametrize("missing", [None, float("nan"), ""], ids=["None", "NaN", "empty"])
def test_a_missing_class_is_not_a_class(missing):
    """It became a class named `None` or `nan`, which the model learned and predicted."""
    labels = np.array(["low", "high", "low", "high"], dtype=object)
    assert core_run.target_values(labels, True).tolist() == labels.tolist()
    labels[2] = missing
    with pytest.raises(core_run.UnsupportedRecipe, match="missing targets"):
        core_run.target_values(labels, True)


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
