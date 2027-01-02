"""Core searches the parameters of scikit-learn models. scikit-learn and Optuna, called here
alone, give the numbers: Core must fit the same folds and choose the same trial."""

import copy
import json
import os
from pathlib import Path

import numpy as np
import pytest
import reads

pytest.importorskip("sklearn")
from nirs4all_core._native_pipeline import run_pipeline
from nirs4all_core._sklearn_host import SklearnHost
from nirs4all_core._workspace import open_workspace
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
    result = run_pipeline(record, [*before, {"model": model, "finetune_params": options, **step}], host=SklearnHost())
    return result, reads.searches(result)


def check(found, model, folds=INNER):
    """Every trial has the score that scikit-learn gives, and the first best one wins."""
    assert len(found) == len(folds)
    for search, inner in zip(found, folds, strict=True):
        scores = [score(model(**trial["params"]), inner) for trial in search["trials"]]
        np.testing.assert_allclose([trial["score"] for trial in search["trials"]], scores, rtol=0, atol=1e-10)
        assert search["params"] == search["trials"][int(np.argmin([trial["score"] for trial in search["trials"]]))]["params"]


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
    result, searches = searched(Ridge(), options)
    check(searches, Ridge)
    assert {(one["engine"], one["sampler"], one["seed"], one["metric"]) for one in searches} == {("n4m", "tpe", 4, "rmse")}
    assert all(trial["seconds"] > 0 for trial in searches[0]["trials"])
    predicted = result.best.predict(X).predicted
    np.testing.assert_allclose(predicted, Ridge(**searches[-1]["params"]).fit(X, Y).predict(X), rtol=0, atol=1e-9)
    # The same seed gives the same proposals and the same model.
    again, repeated = searched(Ridge(), options)
    assert [[trial["params"] for trial in one["trials"]] for one in repeated] == [[trial["params"] for trial in one["trials"]] for one in searches]
    assert again.best.predict(X).predicted.tolist() == predicted.tolist()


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
            for trial in search["trials"]:
                del trial["seconds"], trial["model"]
        assert one == other


@pytest.mark.parametrize("model, params, expected", [
    (DecisionTreeRegressor(random_state=0), {"max_depth": [None, 1, 2], "criterion": ["squared_error"]}, 3),
    (make_pipeline(PCA(2), Ridge()), {"ridge__alpha": [0.1, 1.0], "pca__n_components": [1, 2]}, 4),
    (make_pipeline(PCA(2), Ridge()), {"ridge": {"alpha": [0.1, 1.0]}, "pca": {"n_components": 1}}, 2),
])
def test_a_grid_takes_any_value_of_a_parameter(model, params, expected):
    from sklearn.base import clone

    _, searches = searched(model, {"sampler": "grid", "model_params": params})
    fixed = {"pca__n_components": 1} if "pca" in params else {}
    check(searches, lambda **trial: clone(model).set_params(**fixed, **trial))
    assert [len(one["trials"]) for one in searches] == [expected] * 4


def test_a_search_keeps_a_decimal_number_apart_from_a_whole_one():
    """1.0 is all the columns, and 1 is one of them."""
    result, found = searched(DecisionTreeRegressor(random_state=0), {"sampler": "grid", "model_params": {"max_features": [1.0, 1]}})
    assert len(found) == len(INNER)
    for search, inner in zip(found, INNER, strict=True):
        scores = [score(DecisionTreeRegressor(random_state=0, max_features=value), inner) for value in (1.0, 1)]
        np.testing.assert_allclose([trial["score"] for trial in search["trials"]], scores, rtol=0, atol=1e-10)
    chosen = result.best.search["params"]["max_features"]
    assert type(chosen) is (float if scores[0] <= scores[1] else int)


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
    result = run_pipeline(RECORD, [step], host=SklearnHost())
    assert json.dumps({name: value for name, value in step.items() if name != "model"}) == json.dumps(asked)
    assert step["model"].get_params() == PLSRegression(1).get_params()

    chosen = result.best.search["params"]
    result.searches.drop(index=result.searches.index, inplace=True)
    result.best.search["params"]["n_components"] = 1000
    result.best.params["n_components"] = 1000
    assert result.best.search["params"] == chosen and result.best.params["n_components"] == chosen["n_components"]
    assert len(reads.searches(result)[-1]["trials"]) == 4


def test_a_dictionary_and_the_parameters_of_the_trials_and_of_the_final_model():
    options = {"sampler": "grid", "model_params": {"settings": {"alpha": [0.1, 5.0]}}, "train_params": {"rounds": 2, "verbose": 0}}
    result, searches = searched(Weighted({"alpha": 1.0, "fit_intercept": True}), options, refit_params={"rounds": 3})
    check(searches, lambda settings__alpha, rounds=1: Weighted({"alpha": settings__alpha, "fit_intercept": True}, rounds))
    assert all(trial["params"]["rounds"] == 2 for search in searches for trial in search["trials"])
    final = Weighted({"alpha": searches[-1]["params"]["settings__alpha"], "fit_intercept": True}, 3).fit(X, Y)
    np.testing.assert_allclose(result.best.predict(X).predicted, final.predict(X), rtol=0, atol=1e-9)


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


@pytest.mark.parametrize("pruner, alone", [
    ("median", "MedianPruner"), ("successive_halving", "SuccessiveHalvingPruner"), ("hyperband", "HyperbandPruner"),
])
def test_an_optuna_study_has_phases_a_first_trial_and_a_pruner(pruner, alone):
    optuna = pytest.importorskip("optuna")
    options = {"engine": "optuna", "seed": 1, "pruner": pruner, "force_params": {"alpha": 3.0, "solver": "svd"}}
    options |= {"phases": [{"n_trials": 8, "sampler": "random"}, {"n_trials": 6, "sampler": "tpe"}]}
    options |= {"model_params": {"alpha": (0.01, 10.0), "solver": ["cholesky", "svd"]}}
    _, searches = searched(Ridge(), options)
    trials = searches[-1]["trials"]
    assert len(trials) == 14 and trials[0]["params"] == {"alpha": 3.0, "solver": "svd"}
    # Hyperband places a trial by the name of the study, which is always the same.
    study = optuna.create_study(study_name="nirs4all", sampler=optuna.samplers.RandomSampler(seed=1), pruner=getattr(optuna.pruners, alone)())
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
        assert found["state"] == ("pruned" if stopped else "completed")


class Ends(Ridge):
    """A model that ends its trial, as with the pruning callbacks of XGBoost or Keras."""

    def fit(self, X, y):
        if self.alpha == 0.9:
            import optuna

            raise optuna.TrialPruned("no use")
        if self.alpha == 0.5:
            raise ValueError("no fit")
        if self.alpha == 0.6:  # As Torch for a wrong shape.
            raise RuntimeError("no fit")
        return super().fit(X, y)


@pytest.mark.parametrize("engine", ["n4m", "optuna"])
def test_a_trial_that_its_model_ends_is_pruned_and_not_failed(engine):
    optuna = pytest.importorskip("optuna")
    optuna.logging.set_verbosity(optuna.logging.INFO)
    options = {"engine": engine, "sampler": "grid", "model_params": {"alpha": [0.9, 0.2, 0.5, 0.6]}}
    _, searches = searched(Ends(), options)
    for search in searches:
        found = {trial["params"]["alpha"]: (trial["state"], np.isnan(trial["score"])) for trial in search["trials"]}
        assert found == {0.9: ("pruned", True), 0.2: ("completed", False), 0.5: ("failed", True), 0.6: ("failed", True)}
        assert search["params"] == {"alpha": 0.2}
    assert optuna.logging.get_verbosity() == optuna.logging.INFO


class FailsOnAllRows(Ridge):
    """Only the final fit has the twelve rows."""

    def fit(self, X, y):
        if len(X) == 12:
            raise RuntimeError("no final fit")
        return super().fit(X, y)


@pytest.mark.parametrize("engine", ["n4m", "optuna"])
def test_a_workspace_keeps_the_trials_when_the_final_fit_fails(engine, tmp_path):
    if engine == "optuna":
        pytest.importorskip("optuna")
    recipe = {"schema": "dag-ml.pipeline-dsl.v1", "dsl": [{"_or_": [StandardScaler(), MinMaxScaler()]}, {"model": FailsOnAllRows()}]}
    recipe["tuning"] = {"engine": engine, "sampler": "grid", "space": {"model__alpha": [0.1, 1.0]}}
    with pytest.raises((RuntimeError, ValueError), match="no final fit"):
        run_pipeline(RECORD, recipe, host=SklearnHost(), workspace=tmp_path / "runs")
    with open_workspace(tmp_path / "runs") as workspace:
        results = workspace.results()
    assert results.runs["status"].tolist() == ["failed"] and "no final fit" in results.failures["message"][0]
    trials = results.searches
    assert trials["state"].tolist() == ["completed"] * 4
    plain = trials["score"][trials["params.model__alpha"] == 0.1]
    expected = [score(model, FOLDS) for model in (make_pipeline(StandardScaler(), Ridge(0.1)), make_pipeline(MinMaxScaler(), Ridge(0.1)))]
    np.testing.assert_allclose(sorted(plain), sorted(expected), rtol=0, atol=1e-10)


@pytest.mark.parametrize("engine", ["n4m", "optuna"])
def test_a_search_chooses_a_step_and_its_parameters(engine):
    if engine == "optuna":
        pytest.importorskip("optuna")
    recipe = {"schema": "dag-ml.pipeline-dsl.v1", "dsl": [{"name": "scale", "class": StandardScaler}, {"model": Ridge()}]}
    recipe["tuning"] = {"engine": engine, "n_trials": 16, "sampler": "random"}
    recipe["tuning"]["space"] = {"scale": ["passthrough", StandardScaler(), MinMaxScaler], "model.alpha": (0.01, 10.0)}
    result = run_pipeline(RECORD, recipe, host=SklearnHost())
    search, = reads.searches(result)
    scalers = {"StandardScaler": StandardScaler, "MinMaxScaler": MinMaxScaler}
    seen = set()
    for trial in search["trials"]:
        # A trial without a step before its model has an empty cell.
        scaler = next((scalers[name] for name in scalers if name in str(trial["steps"])), None)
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
    result, searches = searched(model, {"engine": engine, "n_trials": 16, "sampler": "random", "seed": 3, "model_params": space})
    check(searches, by_hand)
    assert len({(trial["params"]["scale"]["class"], trial["params"]["est"]["class"]) for trial in searches[-1]["trials"]}) == 4
    np.testing.assert_allclose(result.best.predict(X).predicted, np.ravel(by_hand(**searches[-1]["params"]).fit(X, Y).predict(X)), rtol=0, atol=1e-9)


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
        search, = reads.searches(run_pipeline(RECORD, recipe, host=SklearnHost(), **options))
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
        ({"engine": "optuna", "sampler": "grid", "model_params": {"alpha": (0.1, 1.0)}}, "a grid needs the `step`"),
        ({"model_params": {"alpha": [1.0]}, "force_params": {"beta": 1}}, "beta"),
        ({"model_params": {"alpha": [1.0]}, "direction": "up"}, "minimize.*maximize"),
        ({"engine": "optuna", "model_params": {"alpha": [1.0]}, "phases": {"n_trials": 2}}, "expected a sequence"),
        ({"engine": "optuna", "model_params": {"alpha": [1.0]}, "phases": [{"n_trials": 1}, {"sampler": "tpe"}]}, "n_trials"),
        ({"model_params": {"solver": ["svd"], "alpha": {"type": "float", "low": 0.1, "high": 1.0, "when": {"solver": []}}}}, "solver"),
    ]:
        with pytest.raises(ValueError, match=words):
            searched(Ridge(), options)


class Recorder(RegressorMixin, BaseEstimator):
    """A model that says what each fit received."""

    seen: list = []

    def __init__(self, cfg=None, alpha=1.0, epochs=1, rate=0.1, batch=8):
        self.cfg, self.alpha, self.epochs, self.rate, self.batch = cfg, alpha, epochs, rate, batch

    def fit(self, X, y):
        Recorder.seen.append(copy.deepcopy(self.get_params(deep=False)))
        self.mean_ = np.mean(y) + self.alpha
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)


def test_a_search_returns_nonfinite_parameters_as_numbers():
    params = {"rate": [np.nan], "batch": [np.inf], "epochs": [-np.inf]}
    result, _ = searched(Recorder(), {"sampler": "grid", "model_params": params})
    for chosen in (result.best.params, result.best.search["params"]):
        assert np.isnan(chosen["rate"])
        assert chosen["batch"] == np.inf and chosen["epochs"] == -np.inf


def test_a_search_returns_tuples_as_tuples():
    result, _ = searched(Recorder(), {"sampler": "grid", "model_params": {"cfg": [(0, 1)]}})
    assert result.best.search["params"] == {"cfg": (0, 1)} and result.best.params["cfg"] == (0, 1)


@pytest.mark.parametrize("engine", ["n4m", "optuna"])
def test_the_values_of_a_trial_reach_the_fits(engine):
    pytest.importorskip("optuna")
    options = {"engine": engine, "n_trials": 6, "seed": 3}
    train = {"epochs": {"type": "int", "min": 5, "max": 20, "step": 5}, "rate": ("float_log", 1e-4, 1e-1), "batch": [16, 32]}
    nested = {"cfg": {"mode": "x", "sub": {"depth": (1, 5), "kind": ["a", "b"]}, "none": {}}, "alpha": (0.1, 2.0)}
    for model, space in [(Recorder(), nested), (Recorder({"kept": 1}), nested), (Recorder(), None)]:
        Recorder.seen.clear()
        _, searches = searched(model, options | {"train_params": train} | ({"model_params": space} if space else {}))
        seen = {json.dumps(one, sort_keys=True) for one in Recorder.seen}
        trials = [trial["params"] for search in searches for trial in search["trials"]]
        assert len(trials) == 24 and len({params["rate"] for params in trials}) >= 6
        for params in trials:
            assert params["epochs"] in (5, 10, 15, 20) and params["batch"] in (16, 32) and 1e-4 <= params["rate"] <= 1e-1
            given = {"cfg": model.cfg, "alpha": params.get("alpha", 1.0)} | {name: params[name] for name in train}
            if space:
                depth, kind = params["cfg__sub__depth"], params["cfg__sub__kind"]
                assert depth in range(1, 6) and kind in ("a", "b")
                given["cfg"] = (model.cfg or {}) | {"mode": "x", "sub": {"depth": depth, "kind": kind}}
            assert json.dumps(given, sort_keys=True) in seen


def test_a_search_takes_a_sorted_tuple_and_a_first_trial():
    kind = {"type": "sorted_tuple", "length": 3, "min": 0, "max": 9, "element_type": "int"}
    _, searches = searched(Recorder(), {"n_trials": 4, "seed": 1, "model_params": {"cfg": kind, "alpha": (0.1, 2.0)}, "force_params": {"alpha": 0.5}})
    trials = [trial["params"] for search in searches for trial in search["trials"]]
    assert {len(trial["cfg"]) for trial in trials} == {3} and all(sorted(trial["cfg"]) == list(trial["cfg"]) for trial in trials)
    assert [search["trials"][0]["params"]["alpha"] for search in searches] == [0.5] * 4
    # A value out of its range stops the search before any fit.
    Recorder.seen.clear()
    with pytest.raises(ValueError):
        searched(Recorder(), {"n_trials": 2, "model_params": {"alpha": (0.1, 2.0)}, "force_params": {"alpha": 5.0}})
    assert Recorder.seen == []


def test_the_grid_of_auto_and_the_phases_that_follow_a_grid():
    pytest.importorskip("optuna")
    optuna = {"engine": "optuna", "sampler": "auto", "n_trials": 4, "seed": 2}
    lists = optuna | {"model_params": {"alpha": [0.1, 1.0]}, "train_params": {"epochs": [2, 4]}}
    _, searches = searched(Recorder(), lists)
    assert {search["sampler"] for search in searches} == {"grid"}
    assert {len({json.dumps(trial["params"]) for trial in search["trials"]}) for search in searches} == {4}
    _, searches = searched(Recorder(), lists | {"train_params": {"epochs": ("int", 2, 4)}})
    assert {search["sampler"] for search in searches} == {"tpe"}
    # A grid on whole numbers, then the trials of the next phase.
    phases = [{"n_trials": 3, "sampler": "grid"}, {"n_trials": 2, "sampler": "random"}]
    _, searches = searched(Recorder(), {"engine": "optuna", "seed": 2, "phases": phases, "model_params": {"alpha": ("int", 1, 3)}})
    for search in searches:
        assert sorted(trial["params"]["alpha"] for trial in search["trials"][:3]) == [1, 2, 3] and len(search["trials"]) == 5


def test_both_engines_find_the_best_number_of_components():
    """The optimum is that of a complete search with scikit-learn."""
    pytest.importorskip("optuna")
    rng = np.random.default_rng(42)
    x = rng.normal(size=(80, 5)) @ rng.normal(size=(5, 30)) + 0.05 * rng.normal(size=(80, 30))
    y = x @ rng.normal(size=30) + 0.2 * rng.normal(size=80)
    from nirs4all_core._dataset import dataset

    record = dataset({"nir": x}, y=y, sample_ids=[f"s{row}" for row in range(80)]).to_dict()
    record["fold_ids"] = [f"f{row % 4}" for row in range(80)]
    folds = [(np.arange(80) % 4 != fold, np.arange(80) % 4 == fold) for fold in range(4)]

    def error(count):
        parts = [np.ravel(PLSRegression(count).fit(x[train], y[train]).predict(x[held])) - y[held] for train, held in folds]
        return np.mean([np.sqrt(np.mean(part**2)) for part in parts])

    best = min(range(1, 13), key=error)
    for engine in ("n4m", "optuna"):
        _, searches = searched(PLSRegression(), {"engine": engine, "sampler": "tpe", "n_trials": 30, "seed": 5, "model_params": {"n_components": ("int", 1, 12)}}, record=record)
        assert searches[-1]["params"] == {"n_components": best}


class ExtraRidge(OpenRidge):
    def get_params(self, deep=True):
        return {"alpha": 1.0, **self.options}


def test_search_keeps_extra_constructor_parameters():
    options = {"sampler": "grid", "model_params": {"alpha": [0.1, 1.0]}}
    _, searches = searched(ExtraRidge(fit_intercept=False), options)
    check(searches, lambda **params: Ridge(fit_intercept=False, **params))


@pytest.mark.parametrize("fixed", [False, True])
def test_bad_pipeline_parameter_stops_before_fit(monkeypatch, fixed):
    fits = []
    fit = StandardScaler.fit

    def counted(self, X, y=None):
        fits.append(len(X))
        return fit(self, X, y)

    monkeypatch.setattr(StandardScaler, "fit", counted)
    params = {"ridge__alpha" if fixed else "ridge__alpa": [0.1, 1.0]}
    with pytest.raises((ValueError, RuntimeError), match="ridge__alpa"):
        searched(make_pipeline(StandardScaler(), Ridge()), {"sampler": "grid", "model_params": params},
                 StandardScaler(), train_params={"ridge__alpa": 1.0} if fixed else {})
    assert not fits


class PartialRidge(OpenRidge):
    """Like CatBoost, get_params only lists the settings supplied by the caller."""

    def __init__(self, alpha=None, fit_intercept=True):
        self.options = {"fit_intercept": fit_intercept}
        if alpha is not None:
            self.options["alpha"] = alpha

    def get_params(self, deep=True):
        return dict(self.options)


def test_constructor_names_missing_from_get_params():
    options = {"sampler": "grid", "model_params": {"alpha": [0.1, 1.0]}}
    _, searches = searched(PartialRidge(), options)
    check(searches, Ridge)


def test_each_choice_in_a_search_reads_its_own_parameters():
    recipe = {"schema": "dag-ml.pipeline-dsl.v1", "dsl": [{"model": {"_or_": [Ridge(), PLSRegression()]}}]}
    space = {"model.alpha": [0.1, 1.0], "model.n_components": [1, 2]}
    recipe["tuning"] = {"sampler": "random", "n_trials": 12, "seed": 3, "space": space}
    search, = reads.searches(run_pipeline(RECORD, recipe, host=SklearnHost()))
    assert {tuple(trial["params"]) for trial in search["trials"]} == {("model.alpha",), ("model.n_components",)}
