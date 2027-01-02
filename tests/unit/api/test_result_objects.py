"""The objects of a run: `Results`, `Models`, `Model`, `Predictions` and `Workspace`.

The models learn nothing. They add a column of the spectra to the measured value, so this column holds their errors, and each score
is a computation by hand.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import make_scorer, mean_absolute_error
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsClassifier

import nirs4all
from nirs4all import Model, Models, Predictions, Results

TRAIN, TEST = [f"t{row}" for row in range(8)], ["a", "b", "c", "d"]
PARTITION = ["train"] * 8 + ["test"] * 4
MEASURED = np.array([0.0, 1, 2, 3, 4, 5, 6, 7, 10, 20, 30, 40])
#: RMSE √2 and largest error 4 in cross-validation, and RMSE 2 on the test rows.
ONE = [0.0, 0, 0, 0, 0, 0, 0, 4, 2, -2, 2, -2]
#: RMSE 2 and largest error 2 in cross-validation, and RMSE √3 on the test rows.
TWO = [2.0, -2, 2, -2, 2, -2, 2, -2, 1, -1, 1, -3]
X = np.column_stack([MEASURED, ONE, TWO])


class Wrong(RegressorMixin, BaseEstimator):
    """The measured value plus the error of one column."""

    def __init__(self, column):
        self.column = column

    def fit(self, X, y):
        self.fitted_ = True
        return self

    def predict(self, X):
        return X[:, 0] + X[:, self.column]


class WrongOnTwo(Wrong):
    """Two targets. Column 1 is wrong by 1 on the first one, and column 2 by 5 on the second one, which is ten times larger."""

    def predict(self, X):
        error = np.array([1.0, 0.0] if self.column == 1 else [0.0, 5.0])
        return np.column_stack([X[:, 0], 10 * X[:, 0]]) + error


def largest(measured, predicted):
    return np.abs(measured - predicted).max()


class Largest:
    """The same metric, as an object."""

    def score(self, measured, predicted):
        return largest(measured, predicted)


def table(**columns):
    return nirs4all.dataset(X, MEASURED, sample_ids=[*TRAIN, *TEST], partition=PARTITION, metadata={"plot": [*TRAIN, "p", "p", "q", "q"]}, **columns)


def run(dataset=None, model=Wrong, **options):
    steps = [KFold(4), {"model": {"_or_": [model(1), model(2)]}}]
    return nirs4all.run(steps, table() if dataset is None else dataset, **{"refit": {"top_k": 2}, "verbose": 0, "save_charts": False, "save_artifacts": False, **options})


@pytest.fixture(scope="module")
def result():
    return run()


def columns(models):
    return [model.params["column"] for model in models]


def by_name(predictions):
    return dict(zip(predictions.sample_ids, predictions.predicted, strict=True))


def test_the_models_of_a_run_are_ranked_by_cross_validation(result):
    assert isinstance(result, Results) and isinstance(result.models, Models) and isinstance(result.best, Model)
    assert len(result.models) == 2 and columns(result.models.sort()) == [1, 2]
    assert result.best.params["column"] == 1 and result.best.chosen and result.best.refitted
    assert result.best.score() == result.best.score("cv.rmse") == pytest.approx(np.sqrt(2))
    # The test rows say the contrary, and they choose nothing.
    assert result.best.score("test.rmse") == result.best.score("rmse", "test") == pytest.approx(2)
    assert columns(result.models.sort("test.rmse")) == [2, 1] and columns(result.models.top(1, by="test.rmse")) == [2]
    (other,) = result.models.filter(params={"column": 2})
    assert other.score("test.rmse") == pytest.approx(np.sqrt(3)) and other.score("test.bias") == pytest.approx(-0.5)
    assert result.models.get(other.id).score("cv.rmse") == pytest.approx(2)
    shown = result.models.sort("test.rmse").table(columns=["params.column", "cv.rmse", "test.rmse"])
    np.testing.assert_allclose(shown.to_numpy(dtype=float), [[2, 2, np.sqrt(3)], [1, np.sqrt(2), 2]])


def test_a_score_that_a_run_does_not_have_is_no_number(result):
    with pytest.warns(UserWarning, match="validation.rmse"):
        assert np.isnan(result.best.score("validation.rmse"))
    with pytest.raises(ValueError, match="test.zz"):
        result.best.score("test.zz")


def test_predictions_keep_the_rows_that_are_asked(result):
    rows = result.best.predictions("test")
    assert isinstance(rows, Predictions) and len(rows) == 4
    assert by_name(rows) == pytest.approx({"a": 12, "b": 18, "c": 32, "d": 38})
    np.testing.assert_allclose(rows.residuals, rows.predicted - rows.measured)
    other = result.models.filter(params={"column": 2})[0].predictions("test")
    assert other.filter(metadata={"plot": "q"}).score("rmse") == pytest.approx(np.sqrt(5))
    assert sorted(other.filter(metadata={"plot": "q"}).sample_ids) == ["c", "d"]
    assert other.filter(sample_ids=["a", "d"]).score("mae") == pytest.approx(2)
    with pytest.raises(ValueError, match="already"):
        other.filter(sample_ids="a").filter(sample_ids="d")


@pytest.mark.parametrize("metric", [largest, Largest()], ids=["function", "object"])
def test_a_metric_of_the_user_scores_and_chooses(result, metric):
    assert result.best.score(metric) == pytest.approx(4)
    assert result.best.score(metric, "test") == pytest.approx(2)
    assert result.best.predictions("test").filter(sample_ids=["a", "b"]).score(metric) == pytest.approx(2)
    other = run(selection={"metric": metric, "objective": "minimize"})
    assert other.best.params["column"] == 2 and other.best.score() == pytest.approx(2)


def test_a_scorer_of_scikit_learn_keeps_its_sign(result):
    assert result.best.score(make_scorer(mean_absolute_error, greater_is_better=False), "test") == pytest.approx(-2)
    assert result.best.score(make_scorer(mean_absolute_error), "test") == pytest.approx(2)
    with pytest.raises(ValueError, match="reads `predict_proba`, and a metric receives the predictions"):
        result.best.score(make_scorer(mean_absolute_error, response_method="predict_proba"), "test")


def test_the_error_of_a_metric_reaches_the_user(result):
    def broken(measured, predicted):
        raise ZeroDivisionError("no scale")

    for score in (lambda: result.best.score(broken, "test"), lambda: result.best.predictions("test").score(broken)):
        with pytest.raises(ValueError, match="no scale") as raised:
            score()
        assert isinstance(raised.value.__cause__, ZeroDivisionError)


def test_the_report_of_a_model_has_its_scores_and_its_measured_values(result):
    report = result.best.report("ml")
    assert report["scores"]["id"].tolist() == [result.best.id]
    rows = report["partitions"].set_index("partition")
    assert rows.loc["CV", "rmse"] == pytest.approx(np.sqrt(2)) and rows.loc["Test", "rmse"] == pytest.approx(2)
    # The test rows measure 10, 20, 30 and 40.
    assert rows.loc["Test", ["n", "measured.mean", "measured.min", "measured.max"]].tolist() == [4, 25, 10, 40]
    assert rows.loc["Test", "measured.sd"] == pytest.approx(np.sqrt(500 / 3))


def test_a_metric_of_a_network_library_scores(result):
    torch = pytest.importorskip("torch")
    assert result.best.score(torch.nn.L1Loss(), "test") == pytest.approx(2)


def test_predictions_of_another_program_are_ranked_beside_the_run(result):
    # The measured values plus 0.5, in another order.
    given = nirs4all.predictions([40.5, 30.5, 20.5, 10.5], ["d", "c", "b", "a"])
    both = result.add(given, name="my network")
    assert len(both.models) == 3 and len(result.models) == 2
    first = both.models.sort("test.rmse")[0]
    assert first.name == "my network" and first.score("test.rmse") == pytest.approx(0.5) and not first.refitted
    assert by_name(first.predictions("test")) == pytest.approx({"a": 10.5, "b": 20.5, "c": 30.5, "d": 40.5})
    assert both.best.id == result.best.id
    (paper,) = result.add(None, name="paper", scores={"test.rmse": 0.31}).models.filter(name="paper")
    assert paper.score("test.rmse") == pytest.approx(0.31)


def test_values_that_are_measured_later_give_the_scores(result):
    new = result.predict(X[8:], sample_ids=TEST)
    assert new.measured is None and by_name(new) == pytest.approx({"a": 12, "b": 18, "c": 32, "d": 38})
    # The errors are 2, 0, 2 and 0.
    for values in ([10.0, 18, 30, 38], {"d": 38.0, "c": 30.0, "b": 18.0, "a": 10.0}):
        assert new.with_measured(values).score("rmse") == pytest.approx(np.sqrt(2))
    assert new.measured is None
    assert result.predict((X[8:], MEASURED[8:])).score("rmse") == pytest.approx(2)


@pytest.mark.parametrize("name", ["folder", "results.zip"])
def test_saved_results_open_with_their_models(result, tmp_path, name):
    opened = nirs4all.open_results(result.save(tmp_path / name))
    assert columns(opened.models.sort()) == [1, 2] and opened.best.id == result.best.id
    assert opened.best.score("test.rmse") == pytest.approx(2)
    assert by_name(opened.best.predictions("test")) == by_name(result.best.predictions("test"))
    np.testing.assert_allclose(opened.predict(X[8:]).predicted, [12, 18, 32, 38])


def test_results_of_several_runs_are_ranked_together(result):
    joined = result.join(run(selection={"metric": "mae"}))
    assert len(joined.models) == 4 and len(joined.runs) == 2
    assert joined.models.sort("test.rmse")[0].params["column"] == 2


def test_a_workspace_keeps_the_results(result, tmp_path):
    kept = run(workspace_path=tmp_path, save_artifacts=True)
    with nirs4all.open_workspace(tmp_path) as workspace:
        stored = workspace.results(run=kept.best.run)
        assert stored.best.id == kept.best.id and stored.best.score("test.rmse") == pytest.approx(2)
        assert by_name(stored.best.predictions("test")) == by_name(kept.best.predictions("test"))
        np.testing.assert_allclose(stored.predict(X[8:]).predicted, [12, 18, 32, 38])
        workspace.add(result)
        assert set(workspace.results().runs["run"]) == {kept.best.run, result.best.run}
        workspace.remove_run(kept.best.run)
        assert list(workspace.results().runs["run"]) == [result.best.run]


def test_the_file_of_a_model_holds_what_the_user_chooses(result, tmp_path):
    plain = nirs4all.load_model(result.export(tmp_path / "plain.n4a"))
    assert isinstance(plain, Model) and plain.score("test.rmse") == pytest.approx(2)
    with pytest.raises(ValueError):
        plain.predictions("test").table()
    whole = nirs4all.load_model(result.export(tmp_path / "whole.n4a", contents="results"))
    assert by_name(whole.predictions("test")) == pytest.approx({"a": 12, "b": 18, "c": 32, "d": 38})
    for model in (plain, whole):
        np.testing.assert_allclose(model.predict(X[8:]).predicted, [12, 18, 32, 38])
    bare = nirs4all.load_model(result.export(tmp_path / "bare.n4a", contents=["model"]))
    np.testing.assert_allclose(bare.predict(X[8:]).predicted, [12, 18, 32, 38])
    with pytest.raises(ValueError, match="`contents` has no preset `everything`"):
        result.export(tmp_path / "no.n4a", contents="everything")


def test_classes_keep_their_names():
    # The nearest neighbour of the last test row is a `high` one.
    spectra = np.array([0.0, 1, 2, 0.1, 1.1, 2.1, 0.2, 1.2, 2.2, 0.05, 1.05, 2.05, 1.95])[:, None]
    classes = [*["low", "medium", "high"] * 4, "low"]
    result = nirs4all.run([KFold(3), KNeighborsClassifier(1)], nirs4all.dataset(spectra, classes, sample_ids=[*"abcdefghi", *"wxyz"], partition=["train"] * 9 + ["test"] * 4),
                          verbose=0, save_charts=False, save_artifacts=False)
    assert result.best.task == "classification" and result.best.classes == ["high", "low", "medium"]
    assert result.best.score("cv.accuracy") == pytest.approx(1) and result.best.score("test.accuracy") == pytest.approx(0.75)
    rows = result.best.predictions("test")
    assert by_name(rows) == {"w": "low", "x": "medium", "y": "high", "z": "high"}
    assert dict(zip(rows.sample_ids, rows.measured, strict=True)) == {"w": "low", "x": "medium", "y": "high", "z": "low"}
    assert rows.classes == ["high", "low", "medium"]
    assert dict(zip(rows.sample_ids, rows.probabilities.tolist(), strict=True)) == {"w": [0, 1, 0], "x": [0, 0, 1], "y": [1, 0, 0], "z": [1, 0, 0]}


def test_two_targets_are_ranked_by_their_scaled_errors():
    targets = np.column_stack([MEASURED, 10 * MEASURED])
    result = run(nirs4all.dataset(X, targets, partition=PARTITION, target_names=["fat", "salt"]), WrongOnTwo)
    # The plain mean of the two errors, 0.5 against 2.5, would choose the other model.
    spread = np.std(MEASURED[:8])
    assert result.best.params["column"] == 2 and result.best.score() == pytest.approx(5 / (10 * spread) / 2)
    assert result.models.sort()[1].score() == pytest.approx(1 / spread / 2)
    assert result.best.score_on(target="salt").score("test.rmse") == pytest.approx(5)
    assert result.best.score_on(target="fat").score("test.rmse") == pytest.approx(0)
    assert [target["name"] for target in result.best.targets] == ["fat", "salt"]
    assert result.best.predictions("test").predicted.shape == (4, 2)


def test_the_scans_of_a_sample_are_averaged():
    data = nirs4all.dataset(np.column_stack([[*range(8), 10, 10, 20, 20], ONE, [*TWO[:8], 1, 2, 3, 0]]), [*range(8), 10.0, 10, 20, 20],
                            metadata={"leaf": [*TRAIN, "p", "p", "q", "q"]}, repetition="leaf", partition=PARTITION)
    result = run(data)
    model, = result.models.filter(params={"column": 2})
    # The errors of the scans are 1 and 2, then 3 and 0: 1.5 for each leaf.
    assert model.score("test.rmse") == pytest.approx(1.5)
    assert model.score_on("scan").score("test.rmse") == pytest.approx(np.sqrt(14 / 4))
    rows = model.predictions("test").average_scans()
    assert by_name(rows) == pytest.approx({"p": 11.5, "q": 21.5}) and rows.n_scans.tolist() == [2, 2]


def test_the_scans_of_another_program_are_averaged():
    scans = nirs4all.predictions([10, 20, 10.2, 22, 9.8, 30, 16, 21], list("ababacab"), measured=[10.5, 20, 10.5, 20, 10.5, 31, 10.5, 20])
    assert by_name(scans.average_scans()) == pytest.approx({"a": 11.5, "b": 21, "c": 30})
    assert scans.average_scans(method="mean").score("rmse") == pytest.approx(1)
    assert scans.average_scans(method="median").score("rmse") == pytest.approx(np.sqrt(0.72))  # 10.1, 21 and 30.


def test_the_objects_print_what_a_person_reads_first(result):
    for one in (result, result.models, result.best, result.best.predictions("test")):
        assert repr(one) == str(one) == one.text() and "Wrong" in one.text()
        assert not hasattr(one, "_repr_html_")
