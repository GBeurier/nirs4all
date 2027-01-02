"""The models of Core in the SDK: `export`, `predict`, `retrain` and the option `tuning` of `run`."""

import warnings

import numpy as np
import pandas as pd
import pytest
from n4m import roles
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.api.core_run import Results, UnsupportedRecipe, run_on_core
from nirs4all.data import DatasetConfigs, SpectroDataset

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
        np.testing.assert_allclose(answer.predicted, expected, rtol=1e-10)
    named = nirs4all.predict(path, {"X": new, "sample_ids": list("abcde")})
    assert list(named.sample_ids) == list("abcde")
    # A name is a text, as in the training.
    assert nirs4all.predict(path, {"X": new, "sample_ids": [1, 2, 3, 4, "z"]}).sample_ids.tolist() == ["1", "2", "3", "4", "z"]


class Named(Ridge):
    """A model that reads the names of its rows."""

    def predict(self, X, sample_ids=None):
        return super().predict(X) + [0 if name.startswith("lot") else 10 for name in sample_ids]


def test_the_rows_of_a_matrix_have_the_names_of_the_column_sample_id(tmp_path):
    """In a prediction as in the training, and explicit names come first."""
    names = [f"lot{at}" for at in range(40)]
    run = nirs4all.run([KFold(3), Named()], {"X": X, "y": Y, "metadata": {"sample_id": names}}, save_artifacts=False)
    expected = Ridge().fit(X, Y).predict(X[:3])
    columns = {"sample_id": names[:3]}
    for model in (run, run.export(tmp_path / "named.n4a")):
        for metadata in (columns, pd.DataFrame(columns, index=[20, 22, 17])):
            answer = nirs4all.predict(model, {"X": X[:3], "metadata": metadata})
            assert answer.sample_ids.tolist() == names[:3]
            np.testing.assert_allclose(answer.predicted, expected)
        other = nirs4all.predict(model, {"X": X[:3], "metadata": columns}, sample_ids=list("abc"))
        assert other.sample_ids.tolist() == list("abc")
        np.testing.assert_allclose(other.predicted, expected + 10)
        assert len(set(nirs4all.predict(model, X[:3]).sample_ids)) == 3


def test_a_model_without_a_refit_says_what_the_run_keeps():
    run = nirs4all.run([KFold(3), {"model": {"_or_": [Ridge(alpha=0.1), roles.PLSRegression(n_components=1)]}}], (X, Y, PARTS), save_artifacts=False)
    (other,) = run.models.filter(refitted=False)
    with pytest.raises(ValueError, match="has no refit, so it cannot predict new samples"):
        nirs4all.predict(other, X[:2])


def test_a_model_trains_again_on_new_rows(result, tmp_path):
    x, y = RNG.normal(size=(20, 6)), RNG.normal(size=20)
    path = result.export(tmp_path / "model.n4a")
    full = nirs4all.retrain(path, (x, y))
    assert isinstance(full, Results)
    expected = make_pipeline(StandardScaler(), Ridge(alpha=0.5)).fit(x, y).predict(X[:4])
    np.testing.assert_allclose(nirs4all.predict(full, X[:4]).predicted, expected, rtol=1e-10)
    # A transfer keeps the scaler of the first rows.
    scaler = StandardScaler().fit(X[:30])
    expected = Ridge(alpha=2.0).fit(scaler.transform(x), y).predict(scaler.transform(X[:4]))
    moved = nirs4all.retrain(path, (x, y), mode="transfer", new_model=Ridge(alpha=2.0))
    np.testing.assert_allclose(moved.predict(X[:4]).predicted, expected, rtol=1e-10)


def test_a_search_scores_the_rows_of_score_data_and_keeps_the_names_of_the_user(tmp_path):
    alphas = [0.01, 1.0, 100.0]
    tuning = {
        "space": {"ridge__alpha": alphas}, "sampler": "grid", "metric": "rmse", "score_data": (X[20:30], Y[20:30]),
        "storage": str(tmp_path / "trials"), "study_name": "ridge",
    }
    pipeline = make_pipeline(StandardScaler(), Ridge())
    kept = np.r_[0:20, 30:40]
    result = nirs4all.run(pipeline, (X[kept], Y[kept], {"train": 20}), tuning=tuning, save_artifacts=False)
    assert isinstance(result, Results)

    def score(alpha, seen, held):
        return np.sqrt(np.mean((make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(X[seen], Y[seen]).predict(X[held]) - Y[held]) ** 2))

    scores = {alpha: score(alpha, slice(0, 20), slice(20, 30)) for alpha in alphas}
    best = min(scores, key=scores.__getitem__)
    assert result.best.search["params"] == {"ridge__alpha": best}
    assert result.best.search["score"] == pytest.approx(scores[best], rel=1e-10)
    assert dict(zip(result.searches["params.ridge__alpha"], result.searches["score"], strict=True)) == pytest.approx(scores, rel=1e-10)
    # The final model learns from the training rows alone. The rows of the score only choose the parameters.
    assert result.best.score("test.rmse") == pytest.approx(score(best, slice(0, 20), slice(30, 40)), rel=1e-10)
    assert (tmp_path / "trials" / "ridge.json").is_file()


def test_an_option_of_tuning_that_core_does_not_have_is_named():
    with pytest.raises(UnsupportedRecipe, match="calibration"):
        run_on_core([[Ridge()]], [(X, Y)], {"tuning": {"space": {"alpha": [1.0]}, "calibration": {}}})


def _cohort(rows, name):
    dataset = SpectroDataset(name)
    dataset.add_samples(X[rows], {"partition": "train"})
    dataset.add_targets(Y[rows])
    return dataset


@pytest.mark.parametrize("source", ["result", "file"])
def test_a_calibration_on_the_rows_of_the_training_loses_its_guarantee(source, tmp_path):
    """Two recipes on two datasets without names: each run knows the rows of its own dataset only, and says it for the other."""
    first, second = _cohort(slice(0, 20), "first"), _cohort(slice(20, 40), "second")
    result = nirs4all.run([[KFold(3), {"model": Ridge(alpha=alpha)}] for alpha in (0.1, 1.0)], [first, second], save_artifacts=False)

    def status(name, data):
        model, = result.models.filter(dataset=name).top(1)
        if source == "file":
            model = model.export(tmp_path / f"{name}.n4a", contents="results")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            calibration = nirs4all.calibrate(model, data)
        return calibration["guarantee"], calibration["training_overlap"][:20], len(caught)

    assert status("first", first) == status("second", second) == ("invalidated", "20 of 20 calibration", 2)  # The second warning names them.
    assert status("first", second) == status("second", first) == ("active", "not checked", 1)
    # A dataset is known by its spectra and its targets. Names of the new rows cannot say that they are others: the training rows had none.
    assert status("first", (X[:20], Y[:20])) == ("invalidated", "20 of 20 calibration", 2)
    assert status("first", (X[:20], Y[:20], [f"n{row}" for row in range(20)])) == ("active", "not checked", 1)


@pytest.mark.parametrize("named_first", [False, True])
def test_names_that_the_dataset_gains_or_loses_after_the_run_do_not_hide_the_training_rows(named_first):
    datasets = [_cohort(slice(0, 20), "rows") for _ in range(2)]
    for dataset in datasets:
        dataset.add_metadata(np.array([[f"leaf {row}"] for row in range(20)], dtype=object), headers=["leaf"])
    datasets[1].set_identity_columns(sample_id="leaf")
    unnamed, named = datasets
    result = nirs4all.run([KFold(3), {"model": Ridge()}], named if named_first else unnamed, save_artifacts=False)
    with pytest.warns(UserWarning):
        same = nirs4all.calibrate(result, named if named_first else unnamed)
        other = nirs4all.calibrate(result, unnamed if named_first else named)
    assert same["guarantee"] == "invalidated"
    assert other["training_overlap"] != "none"


def test_rows_that_validated_a_holdout_lose_the_guarantee():
    """The final model learns from all rows, those that the holdout kept for validation too."""
    names, split = [f"leaf {row}" for row in range(40)], ShuffleSplit(1, test_size=0.5, random_state=0)
    result = nirs4all.run([split, Ridge(alpha=0.5)], {"X": X, "y": Y, "metadata": {"sample_id": names}}, save_artifacts=False)
    held = sorted(next(split.split(X))[1])
    with pytest.warns(UserWarning):
        calibration = nirs4all.calibrate(result, (X[held], Y[held], [names[row] for row in held]))
    assert calibration["training_overlap"].startswith("20 of 20 calibration samples were used to train or select this model")
    assert calibration["guarantee"] == "invalidated"
    assert nirs4all.calibrate(result, (X[held], Y[held], [f"new {row}" for row in held]))["training_overlap"] == "none"


def test_a_split_by_a_column_and_a_bare_model_of_n4m_run():
    """The column must exist. The second recipe ends with a model, though PLS can also transform."""
    with pytest.raises(ValueError, match="no column `site`"):
        run_on_core([[{"split": KFold(3), "group_by": "site"}, {"model": Ridge()}]], [(X, Y)])
    bare = nirs4all.run([KFold(3), roles.PLSRegression(n_components=2)], (X, Y, PARTS), save_artifacts=False)
    named = nirs4all.run([KFold(3), {"model": roles.PLSRegression(n_components=2)}], (X, Y, PARTS), save_artifacts=False)
    assert isinstance(bare, Results)
    assert np.isfinite(bare.best.score("test.rmse")) and bare.best.score("test.rmse") == named.best.score("test.rmse")


def test_an_unknown_id_selects_no_model(result):
    with pytest.raises(ValueError, match="another"):
        nirs4all.predict(result.models.get("another"), X[:2])


@pytest.mark.parametrize("value", [False, 0])
def test_an_unknown_prediction_option_is_not_ignored(result, value):
    with pytest.raises(ValueError, match="bad_option"):
        nirs4all.predict(result, X[:2], bad_option=value)


def test_a_prediction_does_not_silently_drop_a_dataset(result):
    data = DatasetConfigs([{"X": X[:2]}, {"X": X[3:5]}])
    with pytest.raises(ValueError, match="exactly one dataset"):
        nirs4all.predict(result, data)


def test_shap_predicts_with_the_name_of_the_row_it_explains():
    pytest.importorskip("shap")
    rows = {"X": X[:, :2], "y": Y, "sample_ids": [f"lot{i}" for i in range(len(X))]}
    run = nirs4all.run([KFold(3), Named()], rows, save_artifacts=False)
    data = {"X": X[:3, :2], "sample_ids": rows["sample_ids"][:3]}
    result = nirs4all.explain(run, data, engine="shap", method="exact", sample_indices=[1])
    expected = Ridge().fit(rows["X"], Y).predict(X[1:2, :2])
    np.testing.assert_allclose(result.base_value + result.values.sum(axis=1), expected)
