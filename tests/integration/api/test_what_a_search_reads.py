"""What a search gives to an operator of the user, and what it reads in `score_data`."""

import copy
import warnings

import numpy as np
import optuna
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.data import SpectroDataset
from nirs4all.data.inputs import read_dataset

RNG = np.random.default_rng(6)
X = RNG.normal(size=(48, 5)) + 3
Y = X @ [1., -2., .5, 0., 3.] + RNG.normal(scale=.3, size=48)
SITE, LOT = np.array(["m", "n"] * 24), np.repeat([f"lot{number}" for number in range(12)], 4)
QUIET = {"save_charts": False, "verbose": 0}
SHIFT = {"m": 40., "n": -40.}


class Shifted(RegressorMixin, BaseEstimator):
    """A Ridge whose prediction needs the site and the lot of each row."""

    def __init__(self, alpha=1.):
        self.alpha = alpha

    def fit(self, X, y):
        self.ridge_ = Ridge(self.alpha).fit(X, y)
        return self

    def predict(self, X, groups=None, metadata=None, sample_ids=None):
        _check_rows(X, sample_ids, groups, metadata, "s")
        return self.ridge_.predict(X) + [SHIFT[row["site"]] + int(lot[3:]) for row, lot in zip(metadata, groups, strict=True)]


class Watched(Ridge):
    """A Ridge that keeps what it receives with the rows of each prediction."""

    seen: list = []

    def predict(self, X, sample_ids=None, groups=None, metadata=None):
        self.seen.append((np.array(X), sample_ids, groups, metadata))
        return super().predict(X)


class Labelled(Ridge):
    """A Ridge that keeps the metadata of the rows of each call."""

    seen: list = []

    def fit(self, X, y, metadata=None):
        self.seen.append((np.array(X), metadata))
        return super().fit(X, y)

    def predict(self, X, metadata=None):
        self.seen.append((np.array(X), metadata))
        return super().predict(X)


class Grouped(Ridge):
    """A Ridge that learns less from rows with groups or metadata."""

    def fit(self, X, y, groups=None, metadata=None):
        return super().fit(X, y, sample_weight=np.full(len(X), 1. if groups is None and metadata is None else 1e-3))


@pytest.mark.parametrize("more", [{"groups": LOT[32:]}, {"metadata": {"site": SITE[32:]}}], ids=["groups", "metadata"])
def test_columns_of_the_scored_rows_alone_are_not_given_to_the_training(more, tmp_path):
    tuning = {"metric": "rmse", "sampler": "grid", "space": {"model.alpha": [1.]}, "score_data": {"X": X[32:], "y": Y[32:], **more}}
    result = nirs4all.run([{"model": Grouped()}], (X[:32], Y[:32]), tuning=tuning, workspace_path=tmp_path, **QUIET)
    expected = np.sqrt(np.mean((Ridge().fit(X[:32], Y[:32]).predict(X[32:]) - Y[32:]) ** 2))
    assert result.tuning_best_value == pytest.approx(expected, rel=1e-6)


class Stopped(Ridge):
    """A Ridge that ends the trial of a large penalty."""

    def fit(self, X, y):
        if self.alpha > 5:
            raise optuna.TrialPruned("too strong")
        return super().fit(X, y)


def _check_rows(x, names, groups, metadata, prefix):
    """The names, the lots and the sites are those of these spectra, in the same order."""
    rows = [int(np.flatnonzero((X == spectrum).all(axis=1)).item()) for spectrum in x]
    assert [name.rpartition(":")[2] for name in names] == [f"{prefix}{row}" for row in rows]
    assert list(groups) == list(LOT[rows]) and [row["site"] for row in metadata] == list(SITE[rows])


def _rmse(truth, predicted):
    return float(np.sqrt(np.mean((truth - predicted) ** 2)))


def _scores(result):
    return {tuple(trial["params"].values()): trial.get("score") for trial in result.searches[0]["trials"]}


def test_a_prediction_reads_the_groups_and_the_metadata_of_its_rows(tmp_path):
    shift = np.array([SHIFT[site] for site in SITE]) + [int(lot[3:]) for lot in LOT]
    names = [f"s{row}" for row in range(48)]
    rows = [{"X": X[part], "y": Y[part], "sample_ids": names[part], "groups": list(LOT[part]), "metadata": {"site": list(SITE[part])}} for part in (slice(0, 32), slice(32, 48))]
    score = (rows[1]["X"], (Y + shift)[32:], *(rows[1][name] for name in ("sample_ids", "groups", "metadata")))
    tuning = {"space": {"model.alpha": [.1, 30.]}, "sampler": "grid", "metric": "rmse", "score_data": score}
    result = nirs4all.run([{"model": Shifted()}], rows[0], tuning=tuning, workspace_path=tmp_path, **QUIET)
    expected = {(alpha,): _rmse(Y[32:], Ridge(alpha).fit(X[:32], Y[:32]).predict(X[32:])) for alpha in (.1, 30.)}
    assert _scores(result) == pytest.approx(expected)


@pytest.mark.parametrize("own", [False, True])
@pytest.mark.parametrize("search", [False, True])
def test_the_metadata_of_a_row_has_the_columns_of_the_user(monkeypatch, search, own):
    """The groups and the names of the samples are columns too, as in a dataset of files, and never replace a column of the user."""
    monkeypatch.setattr(Labelled, "seen", [])
    columns = {"site": list(SITE)} | ({"groups": list(LOT), "sample_id": [f"plot{row}" for row in range(48)]} if own else {})

    def rows(part):
        return {"X": X[part], "y": Y[part], "sample_ids": [f"s{row}" for row in range(48)][part], "groups": list(LOT[part]), "metadata": {name: cells[part] for name, cells in columns.items()}}

    learned = rows(slice(0, 32))
    if search:
        nirs4all.run([{"model": Labelled()}], learned, tuning={"space": {"model.alpha": [.1]}, "sampler": "grid", "metric": "rmse", "score_data": rows(slice(32, 48))}, **QUIET)
    else:
        new = {name: cells for name, cells in rows(slice(32, 48)).items() if name != "y"}
        nirs4all.predict(nirs4all.run([{"model": Labelled()}], learned, **QUIET), new)
    calls = [([int(np.flatnonzero((X == spectrum).all(axis=1)).item()) for spectrum in x], metadata) for x, metadata in Labelled.seen]
    assert {row for places, _ in calls for row in places} == set(range(48))
    for places, metadata in calls:
        assert [{name: one[name] for name in columns} for one in metadata] == [{name: cells[row] for name, cells in columns.items()} for row in places]
        assert {name for one in metadata for name in one} <= {*columns, "groups", "sample_id", "sample_ids"}
        assert own or [one["groups"] for one in metadata] == [LOT[row] for row in places]


@pytest.mark.parametrize("engine", ["n4m", "optuna"])
def test_an_operator_can_end_its_trial(tmp_path, engine):
    options = {"engine": engine, "sampler": "grid", "n_trials": 4, "seed": 0}
    values = [10., .1, 1., 50.]
    folds = list(KFold(3).split(X))
    expected = {alpha: np.mean([_rmse(Y[test], Ridge(alpha).fit(X[train], Y[train]).predict(X[test])) for train, test in folds]) for alpha in (.1, 1.)}
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        whole = nirs4all.run([KFold(3), {"model": Stopped()}], (X, Y), tuning={**options, "metric": "rmse", "space": {"model.alpha": values}}, workspace_path=tmp_path, **QUIET)
        inner = nirs4all.run([KFold(3), {"model": Stopped(), "finetune_params": {**options, "model_params": {"alpha": values}}}], (X, Y), workspace_path=tmp_path, **QUIET)
    for result in (whole, inner):
        for search in result.searches:
            trials = {trial["params"].get("alpha", trial["params"].get("model.alpha")): trial for trial in search["trials"]}
            assert {alpha: trial["status"] for alpha, trial in trials.items()} == {10.: "pruned", 50.: "pruned", .1: "scored", 1.: "scored"}
            assert not any("score" in trials[alpha] and trials[alpha]["score"] is not None for alpha in (10., 50.))
    assert {alpha: score for (alpha,), score in _scores(whole).items() if score is not None} == pytest.approx(expected)


def _scored(score_data, train=slice(0, 32), model=Ridge):
    tuning = {"space": {"model.alpha": [.1, 30.]}, "sampler": "grid", "metric": "rmse", "score_data": score_data}
    return nirs4all.run([{"model": model()}], (X[train], Y[train]), tuning=tuning, **QUIET)


def test_the_rows_of_a_dataset_score_as_the_same_arrays():
    dataset = SpectroDataset("all")
    dataset.add_samples(X, {"partition": "train"})
    dataset.add_targets(Y)
    dataset.add_metadata(pd.DataFrame({"name": [f"n{row}" for row in range(48)], "lot": LOT, "site": SITE, "part": ["learn"] * 32 + ["score", "rest"] * 8}))
    rows = np.arange(32, 48, 2)
    chosen = {"dataset": dataset, "selector": {"part": "score"}, "sample_id_column": "name", "group_column": "lot", "metadata_columns": ["site"]}
    arrays = [X[rows], Y[rows], [f"n{row}" for row in rows], list(LOT[rows]), {"site": list(SITE[rows])}]
    expected = {(alpha,): _rmse(Y[rows], Ridge(alpha).fit(X[:32], Y[:32]).predict(X[rows])) for alpha in (.1, 30.)}
    named = dict(zip(("X", "y", "sample_ids", "groups", "metadata"), arrays, strict=True))
    for score_data in (chosen, arrays, tuple(arrays), named, tuple(arrays[:2])):
        Watched.seen.clear()
        assert _scores(_scored(score_data, model=Watched)) == pytest.approx(expected)
        scored = [call for call in Watched.seen if len(call[0]) == len(rows)]
        assert len(scored) >= 2  # One for each trial.
        for x, names, groups, metadata in scored if len(score_data) > 2 else ():
            _check_rows(x, names, groups, metadata, "n")

    fitted = []
    refused = [
        ({**chosen, "X": X[rows]}, "`X`"), ({**chosen, "y": Y[rows]}, "`y`"), ((X[rows],), "`X` and `y`"), ((*arrays, None), "`X` and `y`"),
        ({**chosen, "sample_id_column": ""}, "Column '' not found"), ({**chosen, "group_column": ""}, "Column '' not found"),
    ]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Ridge, "fit", lambda *args, **options: fitted.append(args))
        for score_data, words in refused:
            with pytest.raises((ValueError, KeyError), match=words):
                _scored(score_data)
    assert fitted == []


@pytest.mark.parametrize("prefix", ["s", "lot"])
def test_the_rows_of_a_dataset_keep_the_names_of_their_samples(prefix):
    """Training rows that score the choice are refused, whatever their names look like."""
    part = ["score"] * 6 + ["learn"] * 26
    data = {"X": X[:32], "y": Y[:32], "sample_ids": [f"{prefix}{row}" for row in range(32)], "metadata": {"part": part}}
    whole = read_dataset(data)
    space = {"space": {"model.alpha": [.1, 30.]}, "sampler": "grid", "metric": "rmse"}
    score = {"dataset": whole, "selector": {"part": "score"}}
    with pytest.raises(ValueError, match="`score`: 6 of its rows are also in `dataset`"):
        nirs4all.run([{"model": Ridge()}], whole, tuning={**space, "score_data": score}, **QUIET)
    new = {name: cells[6:] if name != "metadata" else {"part": part[6:]} for name, cells in data.items()}
    result = nirs4all.run([{"model": Ridge()}], new, tuning={**space, "score_data": score}, **QUIET)
    expected = {(alpha,): _rmse(Y[:6], Ridge(alpha).fit(X[6:32], Y[6:32]).predict(X[:6])) for alpha in (.1, 30.)}
    assert _scores(result) == pytest.approx(expected)


def test_the_rows_of_a_dataset_without_names_are_known_as_its_own():
    """Nobody named the rows, so they have the numbers of their dataset, in the training and in a selection of it."""
    data = {"X": X[:32], "y": Y[:32], "metadata": {"part": ["score"] * 6 + ["learn"] * 26, "leaf": [f"l{row}" for row in range(32)]}}
    whole = read_dataset(data)
    space = {"space": {"model.alpha": [.1, 30.]}, "sampler": "grid"}
    for part, metric in (("score_data", {"metric": "rmse"}), ("calibration_data", {"metric": "conformal_mean_width", "coverage": .75})):
        for train, given, names in ((whole, whole, {}), (data, data, {}), ((X[:32], Y[:32]), whole, {"sample_id_column": "leaf"})):
            chosen = {part: {"dataset": given, "selector": {"part": "score"}, **names}}
            with pytest.raises(ValueError, match="6 of its rows are also in `dataset`"):
                nirs4all.run([{"model": Ridge()}], train, tuning={**space, **metric, **chosen}, **QUIET)
    # The rows of another dataset are others, also under names that look like these numbers.
    expected = {(alpha,): _rmse(Y[:6], Ridge(alpha).fit(X[8:32], Y[8:32]).predict(X[:6])) for alpha in (.1, 30.)}
    named = {"X": X[:6], "y": Y[:6], "sample_ids": [f"s{row}" for row in range(6)]}
    for score in ({"dataset": whole, "selector": {"part": "score"}}, named):
        result = nirs4all.run([{"model": Ridge()}], (X[8:32], Y[8:32]), tuning={**space, "metric": "rmse", "score_data": score}, **QUIET)
        assert _scores(result) == pytest.approx(expected)


@pytest.mark.parametrize("named", [False, True])
def test_the_rows_that_score_the_intervals_never_calibrate_them(named):
    """Two selections of one dataset are compared row by row, also without names."""
    parts = {"score": ["yes"] * 12 + ["no"] * 12, "calibrate": ["no"] * 3 + ["yes"] * 9 + ["no"] * 12}
    names = {"sample_ids": [f"lot{row}" for row in range(24)]} if named else {}
    other = read_dataset({"X": X[:24], "y": Y[:24], "metadata": parts, **names})

    def run(part):
        tuning = {"space": {"model.alpha": [.1, 30.]}, "sampler": "grid", "metric": "conformal_interval_score", "coverage": .75}
        beside = {"score_data": {"dataset": other, "selector": {"score": part}}, "calibration_data": {"dataset": other, "selector": {"calibrate": "yes"}}}
        return _scores(nirs4all.run([{"model": Ridge()}], (X[24:], Y[24:]), tuning={**tuning, **beside}, **QUIET))

    with pytest.raises(ValueError, match="`calibration`: 9 of its rows are also in `score_data`"):
        run("yes")
    assert len(run("no")) == 2


def test_the_same_spectra_with_other_targets_are_other_rows(monkeypatch):
    """A second batch can have the spectra of the first one. The names that the user gives to its rows reach the model."""
    monkeypatch.setattr(Watched, "seen", [])
    second = {"X": X[:32].copy(), "y": Y[:32] + 1}
    names = [f"n{row}" for row in range(32)]
    chosen = {"dataset": {**second, "metadata": {"code": names, "part": ["score"] * 32}}, "selector": {"part": "score"}}
    expected = {(alpha,): _rmse(Y[:32] + 1, Ridge(alpha).fit(X[:32], Y[:32]).predict(X[:32])) for alpha in (.1, 30.)}
    for score in (second, tuple(second.values()), chosen, {**chosen, "sample_id_column": "code"}):
        Watched.seen.clear()
        assert _scores(_scored(score, model=Watched)) == pytest.approx(expected)
    assert names in [call[1] for call in Watched.seen]
    # With the same targets too, they are the rows that the model learned.
    for again in ({"X": X[:32].copy(), "y": Y[:32].copy()}, {"X": X[:32], "y": Y[:32], "sample_ids": names}):
        with pytest.raises(ValueError, match="32 of its rows are also in `dataset`"):
            _scored(again)


def test_a_search_keeps_the_parameters_that_the_recipe_wrote():
    """A class with its parameters is the object made with them, in the search too."""
    scaler, ridge = "sklearn.preprocessing.StandardScaler", "sklearn.linear_model.Ridge"
    written = [KFold(3), {"class": scaler, "params": {"with_mean": False}}, {"name": "ridge", "model": {"class": ridge, "params": {"fit_intercept": False}}}]
    result = nirs4all.run(written, (X, Y), tuning={"space": {"ridge.alpha": [.1, 30.]}, "sampler": "grid", "metric": "rmse"}, **QUIET)
    scores = {}
    for alpha in (.1, 30.):
        model = make_pipeline(StandardScaler(with_mean=False), Ridge(alpha, fit_intercept=False))
        scores[alpha,] = np.mean([_rmse(Y[test], model.fit(X[train], Y[train]).predict(X[test])) for train, test in KFold(3).split(X)])
    assert _scores(result) == pytest.approx(scores)
    model = make_pipeline(StandardScaler(with_mean=False), Ridge(min(scores, key=scores.get)[0], fit_intercept=False)).fit(X, Y)
    np.testing.assert_allclose(np.ravel(result.final["y_pred"]), model.predict(X), rtol=1e-8)


def test_a_search_tunes_the_named_models_of_a_stack():
    near, far = make_pipeline(StandardScaler(), Ridge()), make_pipeline(MinMaxScaler(), Ridge())
    branches = {"near": [StandardScaler(), {"name": "a", "model": Ridge()}], "far": [{"name": "range", "transform": MinMaxScaler()}, {"name": "b", "model": Ridge()}]}
    steps = [KFold(3), {"branch": branches}, {"merge": "predictions"}, {"name": "last", "model": Ridge()}]
    space = {"a.alpha": [.1, 30.], "b.alpha": [1.], "last.alpha": [.5, 20.]}
    result = nirs4all.run(steps, (X, Y), tuning={"space": space, "sampler": "grid", "metric": "rmse"}, **QUIET)
    scores = {}
    for alpha in space["a.alpha"]:
        for last in space["last.alpha"]:
            near.set_params(ridge__alpha=alpha), far.set_params(ridge__alpha=1.)
            plain = nirs4all.run([KFold(3), {"branch": {"near": [StandardScaler(), Ridge(alpha)], "far": [MinMaxScaler(), Ridge(1.)]}}, {"merge": "predictions"}, {"name": "last", "model": Ridge(last)}], (X, Y), **QUIET)
            rows = [row for row in plain.predictions.to_dicts() if row["model_name"] == "last" and row["partition"] == "val" and row["fold_id"] in ("fold0", "fold1", "fold2")]
            assert len(rows) == 3
            scores[alpha, last] = np.mean([row["val_score"] for row in rows])
    found = {(trial["params"]["a.alpha"], trial["params"]["last.alpha"]): trial["score"] for trial in result.searches[0]["trials"]}
    assert found == pytest.approx(scores)


def test_the_settings_of_a_search_stay_as_the_user_wrote_them():
    settings = {"sampler": "grid", "n_trials": 2, "model_params": {"alpha": [.1, 30.]}}
    before = copy.deepcopy(settings)
    data = {"X": X, "y": Y, "groups": list(LOT)}
    nirs4all.run([GroupKFold(3), {"branch": [[StandardScaler(), {"model": Ridge(), "finetune_params": settings}], [Ridge()]]}, {"merge": "predictions"}, Ridge()], data, **QUIET)
    assert settings == before
