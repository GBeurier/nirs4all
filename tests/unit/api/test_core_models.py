"""The models of Core in the SDK: `export`, `predict`, `retrain` and the option `tuning` of `run`."""

import warnings

import numpy as np
import pytest
from n4m import roles
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.api.core_run import RunResult, UnsupportedRecipe, run_on_core
from nirs4all.data.dataset import SpectroDataset

RNG = np.random.default_rng(1)
X = RNG.normal(size=(40, 6))
Y = X[:, 0] - 0.5 * X[:, 3] + 0.1 * RNG.normal(size=40)
PARTS = {"train": np.arange(30), "test": np.arange(30, 40)}
STEPS = [StandardScaler(), KFold(3), {"model": Ridge(alpha=0.5)}]


@pytest.fixture(scope="module")
def result():
    return nirs4all.run(STEPS, (X, Y, PARTS), save_artifacts=False, random_state=1)


def test_the_result_its_best_row_and_its_file_give_the_same_predictions(result, tmp_path):
    new = RNG.normal(size=(5, 6))
    expected = make_pipeline(StandardScaler(), Ridge(alpha=0.5)).fit(X[:30], Y[:30]).predict(new)
    path = result.export(tmp_path / "model.n4a")
    for model in (result, result.best, path):
        answer = nirs4all.predict(model, new)
        np.testing.assert_allclose(answer.y_pred, expected, rtol=1e-10)
    named = nirs4all.predict(path, {"X": new, "sample_ids": list("abcde")})
    assert named.sample_ids == list("abcde")


def test_a_row_of_another_model_says_what_the_run_keeps():
    run = nirs4all.run([KFold(3), {"model": {"_or_": [Ridge(alpha=0.1), roles.PLSRegression(n_components=1)]}}], (X, Y, PARTS), save_artifacts=False)
    other = next(row for row in run.top(None) if row["variant_id"] != run.best["variant_id"])
    with pytest.raises(ValueError, match="The run keeps"):
        nirs4all.predict(other, X[:2])


def test_a_model_trains_again_on_new_rows(result, tmp_path):
    x, y = RNG.normal(size=(20, 6)), RNG.normal(size=20)
    path = result.export(tmp_path / "model.n4a")
    full = nirs4all.retrain(path, (x, y))
    assert isinstance(full, RunResult)
    expected = make_pipeline(StandardScaler(), Ridge(alpha=0.5)).fit(x, y).predict(X[:4])
    np.testing.assert_allclose(nirs4all.predict(full, X[:4]).y_pred, expected, rtol=1e-10)
    # A transfer keeps the scaler of the first rows.
    scaler = StandardScaler().fit(X[:30])
    expected = Ridge(alpha=2.0).fit(scaler.transform(x), y).predict(scaler.transform(X[:4]))
    moved = nirs4all.retrain(path, (x, y), mode="transfer", new_model=Ridge(alpha=2.0))
    np.testing.assert_allclose(moved.predict(X[:4])["outputs"][0]["predictions"][0]["values"], expected[:, None], rtol=1e-10)


def test_a_search_scores_the_rows_of_score_data_and_keeps_the_names_of_the_user(tmp_path):
    alphas = [0.01, 1.0, 100.0]
    tuning = {
        "space": {"ridge__alpha": alphas}, "sampler": "grid", "metric": "rmse", "score_data": (X[20:30], Y[20:30]),
        "winner": {"X": X[30:], "y_true": Y[30:]}, "storage": str(tmp_path / "trials"), "study_name": "ridge",
    }
    pipeline = make_pipeline(StandardScaler(), Ridge())
    result = nirs4all.run(pipeline, (X[:20], Y[:20]), tuning=tuning, save_artifacts=False)
    assert isinstance(result, RunResult)

    def score(alpha, seen, held):
        return np.sqrt(np.mean((make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(X[seen], Y[seen]).predict(X[held]) - Y[held]) ** 2))

    scores = {alpha: score(alpha, slice(0, 20), slice(20, 30)) for alpha in alphas}
    best = min(scores, key=scores.__getitem__)
    assert result.tuning_best_params == {"ridge__alpha": best}
    assert result.tuning_best_value == pytest.approx(scores[best], rel=1e-10)
    assert {trial["params"]["ridge__alpha"]: pytest.approx(trial["score"], rel=1e-10) for trial in result.searches[0]["trials"]} == scores
    # The final model learns from the training rows and from those of the score.
    assert result.best_rmse == pytest.approx(score(best, slice(0, 30), slice(30, 40)), rel=1e-10)
    assert (tmp_path / "trials" / "ridge.json").is_file()


def test_an_option_of_tuning_that_core_does_not_have_is_named():
    with pytest.raises(UnsupportedRecipe, match="calibration"):
        run_on_core([[Ridge()]], [(X, Y)], {"tuning": {"space": {"alpha": [1.0]}, "calibration": {}}})


def _cohort(rows, name):
    dataset = SpectroDataset(name)
    dataset.add_samples(X[rows], {"partition": "train"})
    dataset.add_targets(Y[rows])
    return dataset


@pytest.mark.parametrize("source", ["result", "row"])
def test_a_calibration_on_the_rows_of_the_training_loses_its_guarantee(source):
    """Two recipes on two datasets: each run knows the rows of its own dataset only."""
    first, second = _cohort(slice(0, 20), "first"), _cohort(slice(20, 40), "second")
    result = nirs4all.run([[KFold(3), {"model": Ridge(alpha=alpha)}] for alpha in (0.1, 1.0)], [first, second], save_artifacts=False)

    def status(name, dataset):
        run = result.per_dataset[name]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            calibrated = nirs4all.calibrate(
                {"dataset": dataset, "selector": {"partition": "train"}, "sample_ids": [f"r{row}" for row in range(20)], "predictor_result": run if source == "result" else run.best},
                y_pred=[0.0], prediction_sample_ids=["new"], coverage=0.9,
            )
        return calibrated.conformal_guarantee_status["status"], sum("20 of 20 calibration samples were used" in str(one.message) for one in caught)

    assert status("first", first) == status("second", second) == ("invalidated", 1)
    assert status("first", second) == status("second", first) == ("active", 0)


def test_explain_says_that_it_does_not_read_a_model_of_core(result):
    with pytest.raises(NotImplementedError, match="Core"):
        nirs4all.explain(result, X[:2])


def test_a_split_by_a_column_and_a_bare_model_of_n4m_run():
    """The first is not in Core yet, so the Python engine runs it. The second is a model, though PLS can also transform."""
    with pytest.raises(UnsupportedRecipe, match="group_by"):
        run_on_core([[{"split": KFold(3), "group_by": "site"}, {"model": Ridge()}]], [(X, Y)])
    bare = nirs4all.run([KFold(3), roles.PLSRegression(n_components=2)], (X, Y, PARTS), save_artifacts=False)
    named = nirs4all.run([KFold(3), {"model": roles.PLSRegression(n_components=2)}], (X, Y, PARTS), save_artifacts=False)
    assert isinstance(bare, RunResult)
    assert np.isfinite(bare.best_rmse) and bare.best_rmse == named.best_rmse
