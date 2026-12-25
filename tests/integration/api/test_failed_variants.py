"""A comparison goes on without the variants that fail in cross-validation."""

import json
import warnings

import numpy as np
import pytest
from n4m import roles
from nirs4all_io import MultimodalDataset, TensorSource
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.random_projection import GaussianRandomProjection

import nirs4all
from nirs4all.core.exceptions import FailedVariantWarning
from nirs4all.pipeline.storage import WorkspaceStore
from tests.fixtures.failing_operators import FailingModel, FailingTransform

X = np.random.default_rng(0).normal(size=(24, 8))
Y = np.arange(24.0)
FOLDS = KFold(3)
ROW = 9.0  # The target of a row of fold 1.


def _forest(depth):
    """Without a seed, so its trees tell if the global generators moved."""
    return RandomForestRegressor(5, max_depth=depth)


A, B = _forest(2), _forest(4)
SCALERS = [[StandardScaler()], [MinMaxScaler()]]


class FailsOnAllRows(FailingModel):
    """Works in the folds and fails in the final fit."""

    def fit(self, X, y):
        if len(X) == len(Y):
            raise ValueError("no final fit")
        return super().fit(X, y)


def _run(recipe, path=None, **options):
    """Run a comparison. Give its result and the texts of its warnings about failures."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FailedVariantWarning)
        result = nirs4all.run(recipe, (X, Y), workspace_path=path, save_artifacts=path is not None, save_charts=False, verbose=0, **options)
    return result, [str(item.message) for item in caught if issubclass(item.category, FailedVariantWarning)]


def _content(result):
    """The predictions, byte for byte, and the scores of all variants."""
    rows = result.predictions.filter_predictions(load_arrays=True)
    return sorted((str(row["fold_id"]), row["partition"], np.asarray(row["y_pred"]).tobytes(), repr(row["val_score"])) for row in rows)


def _dag_ml(bad, *others):
    return [FOLDS, {"_or_": [*bad, *others]}, A]


def _separate(bad, *others):
    return [FOLDS, {"_or_": [*bad, *others]}, {"model": RandomForestRegressor(5), "param": "max_depth", "_range_": [2, 4, 2]}]


def _recipes(bad, *others):
    return [[FOLDS, *steps, A] for steps in (*bad, *others)]


LOOPS = pytest.mark.parametrize("loop, left_out, total", [(_dag_ml, 1, 3), (_separate, 2, 6), (_recipes, 1, 3)],
                                ids=["one run", "separate runs", "list of recipes"])


@LOOPS
@pytest.mark.parametrize("step, how", [
    (FailingTransform("fit"), "fit"), (FailingTransform("transform"), "transform"), ({"y_processing": FailingTransform("fit")}, "fit"),
    ({"y_processing": FailingTransform("inverse_transform")}, "inverse_transform"),
], ids=["fit", "transform", "fit of targets", "inverse of targets"])
def test_a_step_that_fails(loop, left_out, total, step, how):
    """The failing step comes after a scaler that is already fitted."""
    others = [[*steps, {"y_processing": MinMaxScaler()}] for steps in SCALERS] if isinstance(step, dict) else SCALERS
    result, texts = _run(loop([[StandardScaler(), step]], *others))
    assert [row["error"] for row in result.failed_variants] == [f"ValueError: no {how} today, fold 0"] * left_out
    (text,) = texts
    assert text.startswith(f"{left_out} of {total} ")
    assert f"among the {total - left_out} that worked" in text
    assert _content(result) == _content(_run(loop([], *others))[0])


ERRORS = {
    "fit": "ValueError: no fit today, fold 1", "predict": "ValueError: no predict today, fold 1",
    "nan": "non-finite predictions in 1 of 8 rows, fold 1", "inf": "non-finite predictions in 1 of 8 rows, fold 1",
}


@pytest.mark.parametrize("how", ERRORS)
@pytest.mark.parametrize("form", ["choices of models", "list of recipes"])
def test_a_model_that_fails_in_one_fold(form, how):
    """The variant is left out as a whole, and its good fold leaves no score."""
    def recipe(*models):
        return [[FOLDS, model] for model in models] if form == "list of recipes" else [FOLDS, {"_or_": [{"model": model} for model in models]}]

    result, texts = _run(recipe(FailingModel(how, without=ROW), A, B))
    (row,) = result.failed_variants
    assert row["error"] == ERRORS[how]
    assert len(texts) == 1 and ERRORS[how] in texts[0]
    assert _content(result) == _content(_run(recipe(A, B))[0])
    assert result.best["model_name"] == "RandomForestRegressor"


@pytest.mark.parametrize("model", [PLSRegression, roles.PLSRegression], ids=["scikit-learn", "n4m"])
@pytest.mark.parametrize("position", [0, 1, 2])
def test_a_grid_with_too_many_components(model, position):
    counts = [2, 3]
    counts.insert(position, 35)
    result, (text,) = _run([FOLDS, {"model": model(), "_grid_": {"n_components": counts}}])
    assert "n_components=35 (" in text and "fold 0" in text
    (row,) = result.failed_variants
    assert next(iter(row["choices"].values()))["value"] == {"n_components": 35}
    assert _content(result) == _content(_run([FOLDS, {"model": model(), "_grid_": {"n_components": [2, 3]}}])[0])


def test_a_range_names_its_parameter():
    result, (text,) = _run([FOLDS, {"model": PLSRegression(), "param": "n_components", "_range_": [2, 35, 33]}])
    assert "1 of 2 variants" in text and "comparison: n_components=35 (" in text
    assert result.failed_variants[0]["choices"] == {"0:n_components": {"label": "n_components=35", "value": 35}}


def _by_source(choices):
    """Each of the two sources has its own scaler: DAG-ML compares all pairs."""
    rng = np.random.default_rng(1)
    ids = [f"sample{index}" for index in range(24)]
    sources = {name: TensorSource(rng.normal(size=(24, 4)), ids, representation_id="tabular_numeric") for name in ("nir", "raman")}
    dataset = MultimodalDataset(sources, sample_ids=ids, y=Y / 7, target_names=["y"], task_type="regression", partitions=["train"] * 24, name="pair")
    scalers = {"nir": choices, "raman": [StandardScaler(), MinMaxScaler()]}
    steps = {name: [{"_or_": scalers[name]}, {"model": Ridge()}] for name in sources}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FailedVariantWarning)
        result = nirs4all.run([FOLDS, {"branch": {"by_source": True, "steps": steps}}, {"merge": "auto"}], dataset, save_artifacts=False, save_charts=False, verbose=0)
    return result, [str(item.message) for item in caught if issubclass(item.category, FailedVariantWarning)]


def test_a_choice_of_one_source_that_fails():
    result, (text,) = _by_source([FailingTransform(), StandardScaler(), MinMaxScaler()])
    assert text.startswith("2 of 6 variants ")
    assert len(result.failed_variants) == 2
    assert _content(result) == _content(_by_source([StandardScaler(), MinMaxScaler()])[0])


def test_a_choice_that_the_sdk_cannot_run_is_not_left_out():
    with pytest.raises(Exception, match="cannot be a list of steps"):
        _by_source([StandardScaler(), [StandardScaler(), MinMaxScaler()]])


def test_the_global_generators_go_back_when_a_variant_fails():
    """The folds and the models have no seed, and the failed variant has drawn numbers."""
    split = ShuffleSplit(3)
    projections = [[StandardScaler(), GaussianRandomProjection(4)], [MinMaxScaler(), GaussianRandomProjection(4)]]
    failed, _ = _run([split, {"_or_": [[GaussianRandomProjection(4), FailingTransform()], *projections]}, A])
    assert len(failed.failed_variants) == 1
    assert _content(failed) == _content(_run([split, {"_or_": projections}, A])[0])


@pytest.mark.parametrize("recipe", [
    [FOLDS, {"_or_": [[StandardScaler(), FailingTransform("fit")], [FailingTransform("transform")]]}, A],
    [FOLDS, {"_or_": [{"model": FailingModel("fit")}, {"model": FailingModel("predict")}]}],
    [[FOLDS, FailingModel("fit")], [FOLDS, FailingModel("predict")]],
    [FOLDS, FailingModel("fit")],
    [FOLDS, {"_or_": [{"model": FailingModel("fit")}, {"model": FailingModel("nan")}]}],
], ids=["dag-ml", "separate runs", "list of recipes", "one variant", "error and nan"])
def test_the_first_error_stops_the_run_when_nothing_works(recipe):
    with pytest.raises(Exception, match="no fit today"):
        _run(recipe)


@pytest.mark.parametrize("recipe", [
    [FOLDS, {"_or_": [[StandardScaler(), FailingTransform("import")], [StandardScaler()]]}, A],
    [FOLDS, {"_or_": [{"model": FailingModel("import")}, {"model": A}]}],
    [[FOLDS, FailingModel("import")], [FOLDS, A]],
], ids=["dag-ml", "separate runs", "list of recipes"])
def test_a_missing_package_stops_the_run(recipe):
    with pytest.raises(Exception, match="a_package_that_is_not_installed"):
        _run(recipe)


def test_too_little_memory_and_a_wrong_recipe_stop_the_run():
    with pytest.raises(Exception, match="no memory"):
        _run([FOLDS, {"_or_": [{"model": FailingModel("memory")}, {"model": A}]}])
    with pytest.raises(Exception, match="not_a_key"):
        _run([[FOLDS, {"not_a_key": 3}, A], [FOLDS, A]])


def test_a_model_that_fails_only_in_the_final_fit_stops_the_run():
    with pytest.raises(Exception, match="no final fit"):
        _run([FOLDS, {"_or_": [{"model": FailsOnAllRows("ok")}, {"model": FailsOnAllRows("ok", alpha=1.0)}]}])


@LOOPS
def test_two_runs_give_the_same_failures(loop, left_out, total):
    recipe = loop([[StandardScaler(), FailingTransform()]], *SCALERS)
    assert _run(recipe)[0].failed_variants == _run(recipe)[0].failed_variants


@LOOPS
def test_the_workspace_keeps_the_failures_and_the_winner_predicts(tmp_path, loop, left_out, total):
    result, _ = _run(loop([[StandardScaler(), FailingTransform()]], *SCALERS), tmp_path / "workspace")
    expected = np.ravel(nirs4all.predict(result.export(tmp_path / "model.n4a"), X).y_pred)
    np.testing.assert_array_equal(expected, np.ravel(result.final["y_pred"]))
    result.close()
    with WorkspaceStore.open_readonly(tmp_path / "workspace") as store:
        rows = store.list_pipelines().to_dicts()
    failed = [row for row in rows if row["status"] == "failed"]
    assert (len(failed), len(rows)) == (left_out, total)
    for row in failed:
        assert row["error"] == "ValueError: no fit today, fold 0"
        assert row["best_val"] is None
        assert loop is _recipes or "FailingTransform" in json.dumps(row["generator_choices"])


@pytest.mark.parametrize("recipe, error", [
    (_dag_ml([[StandardScaler(), FailingTransform()]], *SCALERS), "ValueError: no fit today, fold 0"),
    ([FOLDS, {"_or_": [{"model": FailingModel("nan", without=ROW)}, {"model": A}]}], ERRORS["nan"]),
], ids=["dag-ml", "nan"])
def test_the_operators_run_in_another_process(monkeypatch, recipe, error):
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0")
    result, texts = _run(recipe)
    assert [row["error"] for row in result.failed_variants] == [error]
    assert len(texts) == 1
