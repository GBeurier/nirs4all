"""The seed of a run, given or default, fixes every random choice of the run."""

import random
import subprocess
import sys

import numpy as np
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold, ShuffleSplit

import nirs4all
from nirs4all.operators.models.sklearn.oklmpls import RBFFeaturizer
from nirs4all.pipeline.dagml.host_container import open_n4a_source


@pytest.mark.parametrize("state", [7, 8])
def test_random_state_fixes_the_folds_of_unmerged_branches(tmp_path, state):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, 4))
    y = x[:, 0] + rng.normal(size=60)
    expected = [
        root_mean_squared_error(y[validation], Ridge(alpha).fit(x[train], y[train]).predict(x[validation]))
        for alpha in (1.0, 2.0)
        for train, validation in ShuffleSplit(3, random_state=42).split(x[:48])
    ]

    np.random.seed(state)  # What the session drew before the run has no effect.
    with nirs4all.run(
        [ShuffleSplit(3), {"branch": [[Ridge(1.0)], [Ridge(2.0)]]}], (x, y, {"train": 48}),
        random_state=42, workspace_path=tmp_path, save_charts=False, verbose=0,
    ) as result:
        rows = [row["val_score"] for row in result.predictions.filter_predictions(partition="val") if row["fold_id"] in ("0", "1", "2")]

    np.testing.assert_allclose(rows, expected, rtol=1e-5)


_UNSEEDED = """
import sys
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
import nirs4all

rng = np.random.default_rng(0)
x = rng.normal(size=(620, 600))
seed = None if sys.argv[1] == "None" else int(sys.argv[1])
with nirs4all.run([KFold(3, shuffle=True), PCA(5), {"model": RandomForestRegressor(5)}], (x, x[:, 0]), random_state=seed, save_charts=False, verbose=0) as result:
    print("SCORE", repr(result.cv_best_score))
"""


def test_an_unseeded_run_gives_the_same_result_in_two_processes(tmp_path):
    def score(seed):
        run = subprocess.run([sys.executable, "-c", _UNSEEDED, seed], cwd=tmp_path, capture_output=True, text=True, check=True)
        return next(line for line in run.stdout.splitlines() if line.startswith("SCORE"))

    assert score("None") == score("None") == score("0") != score("1")


def _forest_run(random_state=None, steps=()):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, 6))
    data = (x, x[:, 0] + rng.normal(size=60))
    pipeline = [KFold(3, shuffle=True), *steps, {"model": RandomForestRegressor(5)}]
    return nirs4all.run(pipeline, data, random_state=random_state, save_charts=False, verbose=0), data


@pytest.mark.parametrize(("random_state", "recorded"), [(None, 0), (7, 7)])
def test_the_archive_holds_the_seed_and_retrain_uses_it(tmp_path, random_state, recorded):
    result, data = _forest_run(random_state)
    archive = result.export(tmp_path / "model.n4a")
    with open_n4a_source(archive) as opened:
        assert opened.require_host().bundle_manifest["random_state"] == recorded
    np.random.seed(5)
    before = np.random.get_state()
    again = nirs4all.retrain(archive, data, verbose=0)
    np.testing.assert_equal(np.random.get_state(), before)
    other = nirs4all.retrain(archive, data, random_state=3, verbose=0)
    assert again.cv_best_score == result.cv_best_score != other.cv_best_score
    expected, repeated = (nirs4all.predict(path, data[0]).y_pred for path in (archive, again.export(tmp_path / "again.n4a")))
    np.testing.assert_array_equal(repeated, expected)


def test_a_run_without_a_seed_keeps_the_generators_of_the_caller():
    scores = []
    for state in (1, 2):
        np.random.seed(state)
        random.seed(state)
        before = np.random.get_state(), random.getstate()
        scores.append(_forest_run()[0].cv_best_score)
        np.testing.assert_equal(np.random.get_state(), before[0])
        assert random.getstate() == before[1]
    assert scores[0] == scores[1]


def test_an_sdk_operator_with_its_own_generator_follows_the_seed_of_the_run():
    first, second, other = (_forest_run(seed, [RBFFeaturizer(20)])[0].cv_best_score for seed in (4, 4, 5))
    assert first == second != other


def test_two_models_after_an_unseeded_splitter_follow_the_seed_of_the_run():
    first, second = (_forest_run(4, [{"model": Ridge()}])[0].cv_best_score for _ in range(2))
    assert first == second


@pytest.mark.parametrize("sampler", ["random", "tpe"])
def test_tuning_on_score_data_follows_the_seed_of_the_run(sampler):
    pytest.importorskip("optuna")
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, 6))
    y = x[:, 0] + rng.normal(size=60)

    def trials(random_state):
        tuning = {"engine": "optuna", "sampler": sampler, "n_trials": 3, "metric": "rmse", "direction": "minimize",
                  "space": {"max_depth": {"type": "int", "low": 1, "high": 60}}, "score_data": {"X": x[40:], "y": y[40:]}}
        result = nirs4all.run(RandomForestRegressor(5), {"X": x[:40], "y": y[:40]}, tuning=tuning, random_state=random_state, verbose=0)
        return [(trial.params, trial.value) for trial in result.tuning_result.trials]

    assert trials(None) == trials(None) == trials(0) != trials(1)
