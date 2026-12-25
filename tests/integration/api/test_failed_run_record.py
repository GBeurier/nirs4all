"""A run that fails before its first result is listed as failed in its workspace."""

import json

import numpy as np
import pytest

import nirs4all
from nirs4all.core.exceptions import FailedVariantWarning
from nirs4all.workspace.store import WorkspaceStore

FOLDS = {"class": "sklearn.model_selection._split.KFold", "params": {"n_splits": 3}}
GOOD = {"model": {"class": "sklearn.linear_model._ridge.Ridge"}}
BAD = {"model": {"class": "sklearn.linear_model._ridge.Ridge", "params": {"alpha": -1.0}}}
DATA = (np.random.default_rng(0).normal(size=(24, 4)), np.arange(24.0) / 7)


def _fail(pipeline, path, **options):
    with pytest.raises(Exception, match="alpha") as caught:
        nirs4all.run(pipeline, DATA, workspace_path=path, verbose=0, save_charts=False, name="wheat", **options)
    assert not hasattr(caught.value, "__notes__")
    with WorkspaceStore.open_readonly(path) as store:
        return caught.value, store.list_runs().to_dicts()


@pytest.mark.parametrize("pipeline", [
    [FOLDS, BAD], [FOLDS, BAD, GOOD], [FOLDS, {"branch": [[GOOD], [BAD]]}], [BAD], [[FOLDS, BAD], [FOLDS, BAD]],
])
def test_failed_run_is_listed_once_with_its_recipe(pipeline, tmp_path):
    error, (row,) = _fail(pipeline, tmp_path, project="trial", random_state=5)
    assert (row["status"], row["name"], row["project_id"]) == ("failed", "wheat", "trial")
    reason = str(error).strip().splitlines()[-1]
    if pipeline == [BAD]:  # Without folds the row keeps the type of the error of DAG-ML.
        assert row["error"] == f"{type(error).__name__}: {reason}"
    else:
        assert row["error"].startswith("InvalidParameterError: ") and row["error"].endswith(", fold 0")
    config = json.loads(row["config"])
    assert (config["pipeline"], config["random_state"]) == (pipeline, 5)
    assert row["created_at"] <= row["completed_at"]
    with WorkspaceStore(tmp_path) as store:
        dataset, = json.loads(row["datasets"])
        assert store.list_runs(status="failed", dataset=dataset["name"]).height == 1
        assert store.query_top_chains(metric="rmse", n=5).height == 0
        store.delete_run(row["run_id"])
        assert store.list_runs().height == 0


def test_later_failure_keeps_the_stored_runs_only(tmp_path):
    _, rows = _fail([FOLDS, GOOD, BAD], tmp_path / "models")
    assert [row["status"] for row in rows] == ["incomplete"]


def test_a_recipe_of_a_list_that_fails_is_listed_beside_the_others(tmp_path):
    with pytest.warns(FailedVariantWarning, match="1 of 2 recipes"):
        nirs4all.run([[FOLDS, BAD], [FOLDS, GOOD]], DATA, workspace_path=tmp_path, verbose=0, save_charts=False).close()
    with WorkspaceStore.open_readonly(tmp_path) as store:
        assert sorted(row["status"] for row in store.list_runs().to_dicts()) == ["completed", "failed"]


def test_group_of_the_caller_is_left_open(tmp_path):
    with WorkspaceStore(tmp_path) as store:
        group = store.begin_run("mine", config={}, datasets=[])
    _, rows = _fail([FOLDS, BAD], tmp_path, store_run_id=group)
    assert [(row["name"], row["status"]) for row in rows] == [("mine", "running")]


def test_recipe_that_cannot_be_stored_keeps_the_error(tmp_path):
    with pytest.raises(Exception, match="alpha") as caught:
        nirs4all.run([FOLDS, {**GOOD, "alpha": float("nan")}], DATA, workspace_path=tmp_path, verbose=0)
    assert "does not list this failed run" in caught.value.__notes__[0]


def test_refused_recipe_is_not_a_failed_run(tmp_path):
    from sklearn.linear_model import Ridge

    from nirs4all.operators.models.residual import ResidualModel

    nested = ResidualModel(base=ResidualModel(base=Ridge(), learner=Ridge(), gate=False), learner=Ridge(), gate=False)
    with pytest.raises(ValueError, match="Nested ResidualModel"):
        nirs4all.run([FOLDS, {"model": nested}], DATA, workspace_path=tmp_path, verbose=0)
    with WorkspaceStore.open_readonly(tmp_path) as store:
        assert store.list_runs().height == 0
