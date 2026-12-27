"""Core searches the parameters of scikit-learn models. scikit-learn and Optuna, called here
alone, give the numbers: Core must fit the same folds and choose the same trial."""

import copy
import json
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sklearn")
from nirs4all_core import RunResult, SklearnHost, run_pipeline
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import ShuffleSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.tree import DecisionTreeRegressor

pytestmark = pytest.mark.skipif(not os.environ.get("N4M_LIBRARY_PATH"), reason="needs the Methods library")

DATA = Path(os.environ.get("NIRS4ALL_CONFORMANCE", Path(__file__).resolve().parents[3] / "conformance")) / "scenarios" / "data"
RECORD = json.loads((DATA / "native_composition_12x3.json").read_text())
FOLDS = [([i for i in range(12) if i % 3 != k], [i for i in range(12) if i % 3 == k]) for k in range(3)]
# The last search is that of the final model, on the folds of the recipe.
INNER = [[(sorted(set(range(12)) - set(FOLDS[k][1]) - set(FOLDS[j][1])), FOLDS[j][1]) for j in range(3) if j != k] for k in range(3)] + [FOLDS]
X = np.asarray(RECORD["dataset"]["sources"][0]["array"]["values"])[:12]
Y = np.asarray(RECORD["dataset"]["y"]["values"])[:12]


def score(model, folds):
    """The mean RMSE of the held-out rows of each fold."""
    scores = []
    for train, held in folds:
        fitted = model.fit(X[train], Y[train])
        scores.append(np.sqrt(np.mean((np.ravel(fitted.predict(X[held])) - Y[held]) ** 2)))
    return np.mean(scores)


def searched(model, options, *before, record=RECORD, **step):
    pipeline = run_pipeline(record, [*before, {"model": model, "finetune_params": options, **step}], host=SklearnHost())
    return pipeline, RunResult(pipeline).searches


def check(searches, model, folds=INNER, given=None):
    """Every trial has the score that scikit-learn gives, and the first best one wins."""
    assert len(searches) == len(folds)
    for search, inner in zip(searches, folds, strict=True):
        scores = [score(model(**trial["params"]), inner) for trial in search["trials"]]
        np.testing.assert_allclose([trial["score"] for trial in search["trials"]], scores, rtol=0, atol=1e-10)
        # `given` has what every trial receives and the search does not choose.
        assert search["params"] | (given or {}) == search["trials"][int(np.argmin([trial["score"] for trial in search["trials"]]))]["params"]


class OpenRidge(RegressorMixin, BaseEstimator):
    """Only `get_params` names its parameters, as for the models of XGBoost."""

    def __init__(self, **options):
        self.options = options

    def get_params(self, deep=True):
        return {"alpha": 1.0, "fit_intercept": True, **self.options}

    def set_params(self, **options):
        self.options |= options
        return self

    def fit(self, X, y):
        self.model_ = Ridge(**self.get_params()).fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)


def test_a_class_that_takes_its_parameters_through_kwargs_is_searched():
    options = {"n_trials": 5, "seed": 4, "model_params": {"alpha": ("float_log", 1e-3, 1e2)}}
    check(searched({"class": f"{__name__}.OpenRidge"}, options)[1], Ridge)


def test_the_default_engine_searches_a_host_model():
    options = {"n_trials": 12, "seed": 4, "model_params": {"alpha": ("float_log", 1e-3, 1e2), "fit_intercept": [True, False]}}
    pipeline, searches = searched(Ridge(), options)
    check(searches, Ridge)
    assert {(one["engine"], one["sampler"], one["seed"], one["metric"], one["direction"]) for one in searches} == {("n4m", "tpe", 4, "rmse", "minimize")}
    assert all(trial["elapsed_ns"] > 0 for trial in searches[0]["trials"])
    predicted = np.ravel(pipeline.predict(X)["outputs"][0]["predictions"][0]["values"])
    np.testing.assert_allclose(predicted, Ridge(**searches[-1]["params"]).fit(X, Y).predict(X), rtol=0, atol=1e-9)
    # The same seed gives the same proposals and the same model.
    again, repeated = searched(Ridge(), options)
    assert [[trial["params"] for trial in one["trials"]] for one in repeated] == [[trial["params"] for trial in one["trials"]] for one in searches]
    assert np.ravel(again.predict(X)["outputs"][0]["predictions"][0]["values"]).tolist() == predicted.tolist()


def test_test_rows_change_no_trial():
    record = json.loads(json.dumps(RECORD))
    values = record["dataset"]["sources"][0]["array"]["values"]
    test = [row for row, part in enumerate(record["dataset"]["partitions"]["values"]) if part == "test"]
    assert test
    for row in test:
        values[row], record["dataset"]["y"]["values"][row] = [1e6] * len(values[row]), -1e6
    for engine in ("n4m", "optuna"):
        if engine == "optuna":
            pytest.importorskip("optuna")
        options = {"engine": engine, "n_trials": 12, "model_params": {"alpha": (0.01, 10.0)}}
        (_, one), (_, other) = searched(Ridge(), options), searched(Ridge(), options, record=record)
        for search in [*one, *other]:
            del search["run_id"]
            for trial in search["trials"]:
                del trial["elapsed_ns"]
        assert one == other


@pytest.mark.parametrize("model, params, expected", [
    (DecisionTreeRegressor(random_state=0), {"max_depth": [None, 1, 2], "criterion": ["squared_error"]}, 3),
    (make_pipeline(PCA(2), Ridge()), {"ridge__alpha": [0.1, 1.0], "pca__n_components": [1, 2]}, 4),
    (make_pipeline(PCA(2), Ridge()), {"ridge": {"alpha": [0.1, 1.0]}, "pca": {"n_components": 1}}, 2),
    # 1.0 is all the columns, and 1 is one of them.
    (DecisionTreeRegressor(random_state=0), {"max_features": [1.0, 1]}, 2),
])
def test_a_grid_takes_any_value_of_a_parameter(model, params, expected):
    from sklearn.base import clone

    _, searches = searched(model, {"sampler": "grid", "model_params": params})
    fixed = {"pca__n_components": 1} if "pca" in params else {}
    check(searches, lambda **trial: clone(model).set_params(**fixed, **trial))
    assert [len(one["trials"]) for one in searches] == [expected] * 4


class Weighted(RegressorMixin, BaseEstimator):
    """A model whose settings are in a dictionary."""

    def __init__(self, settings=None, rounds=1):
        self.settings, self.rounds = settings, rounds

    def fit(self, x, y):
        self.model_ = Ridge(**self.settings).fit(x, y * self.rounds)
        return self

    def predict(self, x):
        return self.model_.predict(x)


def test_a_search_leaves_the_recipe_and_a_reader_leaves_the_search():
    step = {"model": PLSRegression(1), "train_params": {"max_iter": 400}, "refit_params": {"tol": 1e-7},
            "finetune_params": {"engine": "n4m", "sampler": "grid", "n_trials": 4, "model_params": {"scale": [True, False], "n_components": [2, 1]}}}
    asked = copy.deepcopy({name: value for name, value in step.items() if name != "model"})
    result = RunResult(run_pipeline(RECORD, [step], host=SklearnHost()))
    assert json.dumps({name: value for name, value in step.items() if name != "model"}) == json.dumps(asked)
    assert step["model"].get_params() == PLSRegression(1).get_params()

    chosen = result.tuning_best_params
    result.searches[-1]["params"]["n_components"] = 1000
    result.searches[-1]["trials"].clear()
    result.tuning_best_params["n_components"] = 1000
    assert result.tuning_best_params == chosen and len(result.searches[-1]["trials"]) == 4


def test_a_dictionary_and_the_parameters_of_the_trials_and_of_the_final_model():
    options = {"sampler": "grid", "model_params": {"settings": {"alpha": [0.1, 5.0]}}, "train_params": {"rounds": 2, "verbose": 0}}
    pipeline, searches = searched(Weighted({"alpha": 1.0, "fit_intercept": True}), options, refit_params={"rounds": 3})
    check(searches, lambda settings__alpha, rounds=1: Weighted({"alpha": settings__alpha, "fit_intercept": True}, rounds), given={"rounds": 2})
    assert all(trial["params"]["rounds"] == 2 for search in searches for trial in search["trials"])
    final = Weighted({"alpha": searches[-1]["params"]["settings__alpha"], "fit_intercept": True}, 3).fit(X, Y)
    predicted = np.ravel(pipeline.predict(X)["outputs"][0]["predictions"][0]["values"])
    np.testing.assert_allclose(predicted, final.predict(X), rtol=0, atol=1e-9)


def test_one_held_out_part_is_that_of_scikit_learn():
    options = {"sampler": "grid", "seed": 9, "approach": "single", "model_params": {"alpha": [0.1, 5.0]}}
    _, searches = searched(Ridge(), options)
    folds = []
    for rows in [*(train for train, _ in FOLDS), range(12)]:
        (train, held), = ShuffleSplit(1, test_size=0.2, random_state=9).split(rows)
        folds.append([(np.asarray(rows)[train], np.asarray(rows)[held])])
    check(searches, Ridge, folds)


@pytest.mark.parametrize("sampler", ["random", "tpe", "cmaes", "grid"])
def test_an_optuna_study_proposes_and_core_scores(sampler):
    optuna = pytest.importorskip("optuna")
    if sampler == "cmaes":
        pytest.importorskip("cmaes")
    values = [0.01, 0.1, 1.0, 10.0]
    options = {"engine": "optuna", "sampler": sampler, "seed": 5, "n_trials": 14}
    options["model_params"] = {"alpha": values} if sampler == "grid" else {"alpha": ("float", 0.01, 10.0), "tol": ("float_log", 1e-5, 1e-2)}
    _, searches = searched(Ridge(), options)
    check(searches, Ridge)
    samplers = {"random": optuna.samplers.RandomSampler, "tpe": optuna.samplers.TPESampler, "cmaes": optuna.samplers.CmaEsSampler}
    for search, folds in zip(searches, INNER, strict=True):
        assert (search["engine"], search["sampler"], search["seed"]) == ("optuna", sampler, 5)
        if sampler == "grid":
            assert sorted(trial["params"]["alpha"] for trial in search["trials"]) == values
            continue

        def objective(trial, folds=folds):
            return score(Ridge(alpha=trial.suggest_float("alpha", 0.01, 10.0), tol=trial.suggest_float("tol", 1e-5, 1e-2, log=True)), folds)

        study = optuna.create_study(sampler=samplers[sampler](seed=5))
        study.optimize(objective, n_trials=14)
        assert [trial["params"] for trial in search["trials"]] == [trial.params for trial in study.trials]


def test_an_optuna_study_has_phases_a_first_trial_and_a_pruner():
    optuna = pytest.importorskip("optuna")
    options = {"engine": "optuna", "seed": 1, "pruner": "median", "force_params": {"alpha": 3.0, "solver": "svd"}}
    options |= {"phases": [{"n_trials": 8, "sampler": "random"}, {"n_trials": 6, "sampler": "tpe"}]}
    options |= {"model_params": {"alpha": (0.01, 10.0), "solver": ["cholesky", "svd"]}}
    _, searches = searched(Ridge(), options)
    trials = searches[-1]["trials"]
    assert len(trials) == 14 and trials[0]["params"] == {"alpha": 3.0, "solver": "svd"}
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=1), pruner=optuna.pruners.MedianPruner())
    study.enqueue_trial({"alpha": 3.0, "solver": 1})
    for index, found in enumerate(trials):
        if index == 8:
            study.sampler = optuna.samplers.TPESampler(seed=2)
        trial, stopped, scores = study.ask(), False, []
        params = {"alpha": trial.suggest_float("alpha", 0.01, 10.0), "solver": ["cholesky", "svd"][trial.suggest_categorical("solver", [0, 1])]}
        for step, fold in enumerate(FOLDS):
            scores.append(score(Ridge(**params), [fold]))
            trial.report(np.mean(scores), step)
            stopped = trial.should_prune()
            if stopped:
                break
        study.tell(trial, None if stopped else np.mean(scores), state=getattr(optuna.trial.TrialState, "PRUNED" if stopped else "COMPLETE"))
        assert found["params"] == params
        assert found["status"] == ("pruned" if stopped else "scored")


@pytest.mark.parametrize("engine", ["n4m", "optuna"])
def test_a_search_chooses_a_step_and_its_parameters(engine):
    if engine == "optuna":
        pytest.importorskip("optuna")
    recipe = {"schema": "dag-ml.pipeline-dsl.v1", "dsl": [{"name": "scale", "class": StandardScaler}, {"model": Ridge()}]}
    recipe["tuning"] = {"engine": engine, "n_trials": 16, "sampler": "random"}
    recipe["tuning"]["space"] = {"scale": ["passthrough", StandardScaler(), MinMaxScaler], "model.alpha": (0.01, 10.0)}
    result = RunResult(run_pipeline(RECORD, recipe, host=SklearnHost()))
    search, = result.searches
    scalers = {"StandardScaler": StandardScaler, "MinMaxScaler": MinMaxScaler}
    seen = set()
    for trial in search["trials"]:
        steps = [str(choice["operator"]) for choice in trial["choices"]]
        scaler = next((scalers[name] for name in scalers if name in " ".join(steps)), None)
        seen.add(scaler)
        assert (trial["params"]["scale"] == "passthrough") == (scaler is None)
        model = Ridge(**{"alpha": trial["params"]["model.alpha"]})
        assert trial["score"] == pytest.approx(score(make_pipeline(scaler(), model) if scaler else model, FOLDS), abs=1e-10)
    assert len(seen) == 3
    assert search["score"] == min(trial["score"] for trial in search["trials"])


@pytest.mark.parametrize("engine", ["n4m", "optuna"])
def test_a_search_chooses_the_steps_of_a_pipeline(engine):
    if engine == "optuna":
        pytest.importorskip("optuna")
    space = {
        "scale": {"type": "categorical", "options": {"standard": StandardScaler(), "minmax": MinMaxScaler()}},
        "est": {"type": "categorical", "options": {"pls": PLSRegression(), "ridge": Ridge()}},
        "est__n_components": {"type": "int", "min": 1, "max": 3, "when": {"est": "pls"}},
        "est__alpha": {"type": "float_log", "min": 1e-4, "max": 1e2, "when": {"est": "ridge"}},
    }
    made = {f"python:{cls.__module__.partition('._')[0]}.{cls.__name__}": cls for cls in (StandardScaler, MinMaxScaler, PLSRegression, Ridge)}

    def by_hand(scale, est, **params):
        own = {key.removeprefix("est__"): item for key, item in params.items()}
        return Pipeline([("scale", made[scale["class"]]()), ("est", made[est["class"]](**own))])

    model = Pipeline([("scale", StandardScaler()), ("est", PLSRegression())])
    pipeline, searches = searched(model, {"engine": engine, "n_trials": 16, "sampler": "random", "seed": 3, "model_params": space})
    check(searches, by_hand)
    assert len({(trial["params"]["scale"]["class"], trial["params"]["est"]["class"]) for trial in searches[-1]["trials"]}) == 4
    predicted = np.ravel(pipeline.predict(X)["outputs"][0]["predictions"][0]["values"])
    np.testing.assert_allclose(predicted, np.ravel(by_hand(**searches[-1]["params"]).fit(X, Y).predict(X)), rtol=0, atol=1e-9)


FITS = []


class Counted(Ridge):
    def fit(self, x, y):
        FITS.append(self.alpha)
        return super().fit(x, y)


@pytest.mark.parametrize("engine", ["n4m", "optuna"])
def test_a_search_continues_from_its_checkpoint(engine, tmp_path):
    if engine == "optuna":
        pytest.importorskip("optuna")

    def run(trials, **options):
        FITS.clear()
        recipe = {"schema": "dag-ml.pipeline-dsl.v1", "dsl": [{"model": Counted()}]}
        recipe["tuning"] = {"engine": engine, "n_trials": trials, "seed": 6, "space": {"model.alpha": ("float_log", 1e-3, 1e2)}}
        search, = RunResult(run_pipeline(RECORD, recipe, host=SklearnHost(), **options)).searches
        return [(trial["params"], trial["score"]) for trial in search["trials"]], search["params"], len(FITS)

    trials, params, fitted = run(15)
    file = tmp_path / "search.json"
    first, _, _ = run(11, search_checkpoint=file)
    assert first == trials[:11]
    again, best, less = run(15, search_checkpoint=file)
    assert (again, best) == (trials, params)
    # Three folds for each trial that the second run does not fit again.
    assert fitted - less == 3 * 11


def test_a_refusal_says_what_to_write():
    for options, words in [
        ({"model_params": {"gamma": [1]}}, "gamma"),
        ({"engine": "skopt", "model_params": {"alpha": [1.0]}}, "unknown variant `skopt`"),
        ({"n_jobs": 2, "model_params": {"alpha": [1.0]}}, "`n_jobs`: write `n_jobs` in the options of the run"),
        ({"engine": "optuna", "sampler": "sobol", "model_params": {"alpha": [1.0]}}, "`optuna` has no `sobol`"),
        ({"engine": "optuna", "sampler": "grid", "model_params": {"alpha": (0.1, 1.0)}}, "takes lists of values"),
    ]:
        with pytest.raises(ValueError, match=words):
            searched(Ridge(), options)
