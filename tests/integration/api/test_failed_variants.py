"""A comparison goes on without the variants that fail in cross-validation."""

import warnings

import numpy as np
import pytest
from n4m import roles
from nirs4all_io import MultimodalDataset, TensorSource
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from tests._core_reads import lines
from tests.fixtures.failing_operators import FailingModel, FailingTransform

X = np.random.default_rng(0).normal(size=(24, 8))
Y = np.arange(24.0)
FOLDS = KFold(3)
ROW = 9.0  # The target of a row of fold 1.


def _forest(depth):
    return RandomForestRegressor(5, max_depth=depth, random_state=0)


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
        warnings.simplefilter("always", UserWarning)
        result = nirs4all.run(recipe, (X, Y), workspace_path=path, save_artifacts=path is not None, save_charts=False, verbose=0, **options)
    return result, [str(item.message) for item in caught if issubclass(item.category, UserWarning)]


def _content(result):
    """The predictions, byte for byte, and the scores of all variants."""
    rows = lines(result)
    return sorted((str(row["fold"]), row["partition"], np.asarray(row["predicted"]).tobytes(), repr(row["score"])) for row in rows)


def _dag_ml(bad, *others):
    return [FOLDS, {"_or_": [*bad, *others]}, A]


def _separate(bad, *others):
    return [FOLDS, {"_or_": [*bad, *others]}, {"model": RandomForestRegressor(5, random_state=0), "param": "max_depth", "_range_": [2, 4, 2]}]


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
    *each, text = texts  # A recipe of a list also says itself why it failed.
    assert len(each) == (left_out if loop is _recipes else 0) and all(f"ValueError: no {how} today" in one for one in each)
    assert text.count(f"ValueError: no {how} today") == left_out
    assert text.startswith(f"{left_out} of {total} ")
    assert f"among the {total - left_out} that worked" in text
    assert _content(result) == _content(_run(loop([], *others))[0])


ERRORS = {
    "fit": "ValueError: no fit today", "predict": "ValueError: no predict today",
    "nan": "non-finite predictions in 1 of 8 rows", "inf": "non-finite predictions in 1 of 8 rows",
}


@pytest.mark.parametrize("how", ERRORS)
@pytest.mark.parametrize("form", ["choices of models", "list of recipes"])
def test_a_model_that_fails_in_one_fold(form, how):
    """The variant is left out as a whole, and its good fold leaves no score."""
    def recipe(*models):
        return [[FOLDS, model] for model in models] if form == "list of recipes" else [FOLDS, {"_or_": [{"model": model} for model in models]}]

    result, texts = _run(recipe(FailingModel(how, without=ROW), A, B))
    assert len(texts) == (2 if form == "list of recipes" else 1) and ERRORS[how] in texts[-1] and "campaign:1)" in texts[-1]
    assert _content(result) == _content(_run(recipe(A, B))[0])
    assert result.best.name == "RandomForestRegressor"


@pytest.mark.parametrize("model", [PLSRegression, roles.PLSRegression], ids=["scikit-learn", "n4m"])
@pytest.mark.parametrize("position", [0, 1, 2])
def test_a_grid_with_too_many_components(model, position):
    counts = [2, 3]
    counts.insert(position, 35)
    result, (text,) = _run([FOLDS, {"model": model(), "_grid_": {"n_components": counts}}])
    assert text.startswith("1 of 3 variants") and '"n_components":35}' in text and "campaign:0)" in text
    assert _content(result) == _content(_run([FOLDS, {"model": model(), "_grid_": {"n_components": [2, 3]}}])[0])


def test_a_range_names_its_parameter():
    result, (text,) = _run([FOLDS, {"model": PLSRegression(), "param": "n_components", "_range_": [2, 35, 33]}])
    assert text.startswith("1 of 2 variants") and '"n_components":35}' in text
    assert len({row["variant"] for row in lines(result)}) == 1


def _by_source(choices):
    """Each of the two sources has its own scaler and its own model."""
    rng = np.random.default_rng(1)
    ids = [f"sample{index}" for index in range(24)]
    sources = {name: TensorSource(rng.normal(size=(24, 4)), ids, representation_id="tabular_numeric") for name in ("nir", "raman")}
    dataset = MultimodalDataset(sources, sample_ids=ids, y=Y / 7, target_names=["y"], task_type="regression", partitions=["train"] * 24, name="pair")
    scalers = {"nir": choices, "raman": [StandardScaler(), MinMaxScaler()]}
    steps = {name: [{"_or_": scalers[name]}, {"model": Ridge()}] for name in sources}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        result = nirs4all.run([FOLDS, {"branch": {"by_source": True, "steps": steps}}, {"merge": "auto"}], dataset, save_artifacts=False, save_charts=False, verbose=0)
    return result, [str(item.message) for item in caught if issubclass(item.category, UserWarning)]


def test_a_choice_of_one_source_that_fails():
    result, (text,) = _by_source([FailingTransform(), StandardScaler(), MinMaxScaler()])
    assert text.startswith("1 of 5 variants ")
    assert _content(result) == _content(_by_source([StandardScaler(), MinMaxScaler()])[0])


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


def test_a_model_that_fails_only_in_the_final_fit_keeps_its_cross_validation():
    result, texts = _run([FOLDS, {"_or_": [{"model": FailsOnAllRows("ok")}, {"model": FailsOnAllRows("ok", alpha=1.0)}]}])
    assert any("no final fit" in text for text in texts)
    assert np.isfinite(result.best.score())
    assert not [row for row in lines(result) if row["fold"] == "refit"]


@LOOPS
def test_two_runs_give_the_same_failures(loop, left_out, total):
    recipe = loop([[StandardScaler(), FailingTransform()]], *SCALERS)
    assert _run(recipe)[1] == _run(recipe)[1]
