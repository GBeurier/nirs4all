"""A stored recipe holds every parameter of its ``n4m`` steps."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from n4m import roles
from n4m.feature_selection import Selector
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.pipeline.bundle import BundleLoader
from nirs4all.pipeline.bundle.archived_classes import read_recipe
from nirs4all.pipeline.config.component_serialization import deserialize_component, serialize_component
from nirs4all.pipeline.config.stored_recipes import write_defaults
from nirs4all.utils.operator_formatting import format_operator_with_params
from nirs4all.workspace.store import WorkspaceStore
from scripts.ci.check_published_defaults import missing_defaults

WORKSPACE = Path(__file__).parents[5]
PUBLISHED = Path(os.environ.get("NIRS4ALL_PUBLISHED_PYTHON", WORKSPACE / ".qualification-envs" / "sdk129" / ".venv" / "bin" / "python"))
SNV = {"class": "n4m:preprocessing.scatter.snv", "params": serialize_component(roles.SNV().get_params())}
#: ``kernel_variant`` acts with another solver only.
PLS = {key: value for key, value in roles.PLSRegression().get_params().items() if key != "kernel_variant"}


@pytest.mark.skipif(not PUBLISHED.exists(), reason="no environment with nirs4all 1.10.0")
def test_the_table_holds_every_default_that_changed_since_1_10() -> None:
    assert missing_defaults(str(PUBLISHED)) == []


def test_only_the_n4m_steps_are_completed_wherever_they_are() -> None:
    splitter = {"class": "sklearn.model_selection._split.KFold", "params": {"n_splits": 3}}
    sweep = {"_range_": [1, 3]}
    recipe = [
        "n4m:preprocessing.scatter.snv", splitter, {"name": "n4m.SNV", "_or_": ["n4m:preprocessing.scatter.snv", None]},
        {"branch": {"n4m.SNV": [{"class": "n4m:preprocessing.scatter.snv", "params": {"ddof": 1}}]}},
        {"model": {"class": "n4m:models.pls.pls_regression", "params": {"n_components": sweep}}, "name": "n4m.PLS"},
    ]
    done = write_defaults(recipe)
    assert done[:3] == [SNV, splitter, {"name": "n4m.SNV", "_or_": [SNV, None]}]
    assert done[3] == {"branch": {"n4m.SNV": [{**SNV, "params": {**SNV["params"], "ddof": 1}}]}}
    assert done[4]["name"] == "n4m.PLS" and done[4]["model"]["params"] == {**PLS, "n_components": sweep}
    assert write_defaults(done) == done


@pytest.mark.parametrize("step", [
    roles.AOMPLS(max_components=4), roles.RobustPLS(preset="chemometrics_1_4_4"), Selector("selection.bipls"), Selector("selection.bipls", n_components=3),
], ids=["lists", "preset", "selector", "selector components"])
def test_a_completed_step_is_the_same_step_with_the_same_short_name(step: object) -> None:
    done = write_defaults(serialize_component(step))
    again = deserialize_component(json.loads(json.dumps(done)))
    X = np.random.default_rng(0).normal(size=(40, 30))
    y = X[:, 3] - X[:, 9]
    apply = "transform" if isinstance(step, Selector) else "predict"
    np.testing.assert_array_equal(getattr(again.fit(X, y), apply)(X), getattr(step.fit(X, y), apply)(X))  # type: ignore[attr-defined]
    if not isinstance(step, Selector):
        assert format_operator_with_params(again) == format_operator_with_params(step)


def test_a_value_that_another_option_decides_is_not_written() -> None:
    """n4m reads a written value that is not its default as a choice of the user, and refuses it beside the preset or the mode."""
    params = write_defaults(serialize_component(roles.RobustPLS(preset="chemometrics_1_4_4")))["params"]
    assert params["preset"] == "chemometrics_1_4_4" and not {"centring", "huber_k"} & params.keys()
    for published in (False, True):  # Another mode reads ``lambda_in_similarity``, whose default changed.
        nearest = write_defaults(serialize_component(roles.LWPLS(mode="knn", n_neighbors=8)), published)["params"]
        assert nearest["mode"] == "knn" and "lambda_in_similarity" not in nearest


def test_an_archive_before_1_11_gets_the_defaults_of_1_10() -> None:
    step = {"class": "n4m:aom_pop.pop_pls", "params": {"cv": 4, "center_x": False}}
    old = read_recipe([step, "n4m.RobustPLS"], "1.10.0")
    assert {"max_components": 3, "cv": 4}.items() <= old[0]["params"].items() and "center_x" not in old[0]["params"]
    assert old[1]["class"] == "n4m:models.regularized.robust_pls"
    assert {"huber_k": 1.345, "max_irls_iter": 20, "preset": "chemometrics_1_4_4"}.items() <= old[1]["params"].items()
    assert read_recipe([step], "1.11.0") == [step]
    ridge, sparse = read_recipe(["n4m.RidgePLS", {"class": "n4m.SparseSIMPLS", "params": {"n_components": 3}}], "1.10.0")
    assert {"ridge_lambda": 1.0, "scale_x": False}.items() <= ridge["params"].items()
    assert sparse == {"class": "pls4all.sklearn.SparseSimplsRegression", "params": {"n_components": 3, "sparsity_lambda": 0.05}}


def test_a_search_of_1_10_keeps_its_rule() -> None:
    """The optimizer ranked a trial by its best fold. A plain grid always took the mean of the folds."""
    grid = {"model_params": {"n_components": [1, 2]}}
    steps = [{"model": "n4m.PLS", "finetune_params": tuning} for tuning in ({**grid, "n_trials": 2}, {**grid, "n_trials": 2, "eval_mode": "mean"}, grid)]
    assert [step["finetune_params"].get("eval_mode") for step in read_recipe(steps, "1.10.0")] == ["best", "mean", None]
    assert read_recipe(steps, "1.11.0") == steps


def test_an_archive_and_a_workspace_hold_every_parameter(tmp_path: Path) -> None:
    X = np.random.default_rng(0).normal(size=(30, 12))
    recipe = ["n4m:preprocessing.scatter.snv", KFold(3), {"model": roles.PLSRegression()}]
    result = nirs4all.run(recipe, (X, X[:, 2]), workspace_path=tmp_path / "ws", verbose=0, save_charts=False)
    with BundleLoader(result.export(tmp_path / "model.n4a")) as bundle:
        archived = bundle.train_pipeline_config["steps"]
    with WorkspaceStore.open_readonly(tmp_path / "ws") as store:
        stored = json.loads(store.list_pipelines()["original_template"][0])
    for steps in (archived, stored):
        assert steps[0] == SNV and steps[2]["model"]["params"] == PLS
    assert {row["model_name"] for row in result.predictions.iter_entries()} == {"PLSRegression"}
