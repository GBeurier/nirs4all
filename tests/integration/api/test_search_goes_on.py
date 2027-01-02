"""What a stopped `tuning` search accepts when it goes on: the rows that trained its trials, and no others."""

import tempfile
import warnings

import numpy as np
import pytest
from n4m import roles
from nirs4all_io import MultimodalDataset, RaggedSeriesSource, TensorSource
from sklearn.linear_model import Ridge, SGDRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.operators.models.multimodal import MultimodalRegressor
from nirs4all.operators.transforms import RaggedSeriesEncoder
from tests._core_reads import searches

IDS = [f"s{row}" for row in range(16)]
SPACE = {"engine": "n4m", "sampler": "grid", "n_trials": 3, "metric": "rmse"}
FITS: list[int] = []


class Counted(Ridge):
    def fit(self, X, y, sample_weight=None):
        FITS.append(len(X))
        return super().fit(X, y, sample_weight)


def _cohort(second, change=None):
    rng = np.random.default_rng(3)
    x, z, level = rng.normal(size=(16, 4)), rng.normal(size=(16, 3)), rng.normal(size=(48, 1))
    present, times = ~np.isin(np.arange(16), [3, 13]), np.tile([0.0, 1.0, 2.0], 16)
    y = x[:, 0] + z[:, 1]
    if change == "presence":
        present[2] = False
    if change == "hidden":
        z[[3, 13]] = 99.0
    if change == "times":  # The duration stays.
        times[:3] += 7
    if change == "target":
        y[2] += 5
    other = (TensorSource(z, IDS, representation_id="tabular_numeric", presence_mask=present) if second == "table"
             else RaggedSeriesSource(level, np.arange(0, 49, 3), IDS, time_coordinates=times, time_unit="s"))
    sources = {"nir": TensorSource(x, IDS, representation_id="signal_1d"), "other": other}
    return MultimodalDataset(sources, sample_ids=IDS, y=y, task_type="regression", partitions=["train"] * 12 + ["test"] * 4)


def _search(second, data, folder, **options):
    summary = {"branch": {"by_source": True, "steps": {"other": [RaggedSeriesEncoder(roles.RaggedSummary())]}}}
    model = MultimodalRegressor({"nir": StandardScaler(), "other": StandardScaler()}, Counted(),
                                missing_source_policy="zero_with_indicator" if second == "table" else "error")
    tuning = {**SPACE, "space": {"model__alpha": [0.1, 1.0, 10.0]}, "storage": str(folder), "study_name": "s", **options}
    return nirs4all.run([KFold(3), *([summary] if second == "series" else []), {"model": model}], data, workspace_path=tempfile.mkdtemp(dir=folder.parent),
                        verbose=0, save_charts=False, random_state=0, tuning=tuning)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize(("second", "change", "goes_on"), [
    ("table", None, True), ("table", "hidden", True), ("table", "presence", False), ("table", "target", False),
    ("series", None, True), ("series", "times", False),
])
def test_other_training_rows_do_not_continue_a_search(tmp_path, second, change, goes_on):
    folder = tmp_path / "study"
    with pytest.raises(Exception, match="cancelled between trials, after 1"):
        _search(second, _cohort(second), folder, progress_callback=lambda event: False)
    before = (folder / "s.json").read_bytes()
    FITS.clear()
    if goes_on:
        searched = searches(_search(second, _cohort(second, change), folder, resume=True))[0]["trials"]
        assert len(FITS) == 2 * 3 + 3 + 1  # Two trials, then the folds and the final fit of the winner.
        whole = searches(_search(second, _cohort(second), tmp_path / "whole"))[0]["trials"]
        assert [(trial["params"], trial["score"]) for trial in searched] == [(trial["params"], trial["score"]) for trial in whole]
    else:
        with pytest.raises(ValueError, match="belong to another search: .*(other data|the data that these name)"):
            _search(second, _cohort(second, change), folder, resume=True)
        assert FITS == [] and (folder / "s.json").read_bytes() == before


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("key", ["finetune_params", "tuning"])
@pytest.mark.parametrize(("change", "says"), [
    ({"n_trials": 3}, None),
    ({"train_params": {"fit_intercept": False}}, "another search: "),
    ({"values": [0.1, 10.0, 2000.0]}, "another search: other options of the search"),
    ({"values": [0.1, 10.0, 1000.0, 2000.0]}, "another search: other options of the search"),
    ({"alpha": 7.0}, "another search: another recipe"),
])
def test_a_search_goes_on_with_its_own_recipe_and_options(tmp_path, key, change, says):
    """The number of trials can change, and nothing else that a trial reads."""
    rng = np.random.default_rng(42)
    x = rng.normal(size=(30, 4))
    y = 5 + x[:, 0] + 0.4 * rng.normal(size=30)

    def search(folder, resume, n_trials=2, values=(0.1, 10.0, 1000.0), alpha=1.0, train_params=None):
        options = {"engine": "n4m", "sampler": "grid", "metric": "rmse", "n_trials": n_trials, "storage": str(tmp_path / folder), "study_name": "s", "resume": resume}
        train = {"train_params": train_params or {"fit_intercept": True}}
        step = {"model": Counted(alpha=alpha)}
        if key == "tuning":
            step, given = {**step, **train}, {"tuning": {**options, "space": {"model__alpha": list(values)}}}
        else:
            step, given = {**step, key: {**options, **train, "model_params": {"alpha": list(values)}}}, {}
        FITS.clear()
        result = nirs4all.run([KFold(3), step], (x, y), workspace_path=tmp_path / "ws", verbose=0, save_charts=False, random_state=2, **given)
        return [[(trial["params"], trial["score"]) for trial in one["trials"]] for one in searches(result)]

    search("one", False)
    if says is None:
        assert search("one", True, **change) == search("whole", False, **change)
        return
    with pytest.raises(ValueError, match=says):
        search("one", True, **change)
    assert FITS == []


def test_each_trial_starts_from_nothing_and_the_winner_from_its_fold(tmp_path):
    rng = np.random.default_rng(41)
    x = rng.normal(scale=0.5, size=(30, 3))
    y, new = 3 * x[:, 0] - 2 * x[:, 1] + 0.25, rng.normal(size=(5, 3))
    split = KFold(3, shuffle=True, random_state=31)

    def model(alpha, **options):
        return SGDRegressor(**{"alpha": alpha, "learning_rate": "constant", "eta0": 0.01, "random_state": 19, "shuffle": False, "max_iter": 2, "tol": None, **options})

    alphas = [0.01, 0.5, 2.0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = nirs4all.run([split, {"model": model(1.0), "refit_params": {"warm_start": True, "warm_start_fold": "fold1", "max_iter": 3}}], (x, y),
                              workspace_path=tmp_path, verbose=0, save_charts=False, random_state=19, tuning={**SPACE, "space": {"model__alpha": alphas}})
    scores = {next(iter(trial["params"].values())): trial["score"] for trial in searches(result)[0]["trials"]}

    def score(alpha):
        errors = [np.sqrt(np.mean((model(alpha).fit(x[train], y[train]).predict(x[held]) - y[held]) ** 2)) for train, held in split.split(x)]
        return float(np.mean(errors))

    assert scores == pytest.approx({alpha: score(alpha) for alpha in alphas}, rel=1e-9)
    train = list(split.split(x))[1][0]
    best = min(alphas, key=score)
    source = model(best).fit(x[train], y[train])
    expected = model(best, max_iter=3).fit(x, y, coef_init=source.coef_, intercept_init=source.intercept_).predict(new)
    np.testing.assert_allclose(np.ravel(nirs4all.predict(result, new).predicted), expected, rtol=1e-9)
