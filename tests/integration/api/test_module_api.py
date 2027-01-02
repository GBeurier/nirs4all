"""
Integration tests for the nirs4all module-level API.

Tests the new simplified API functions:
- nirs4all.run()
- nirs4all.predict()
- nirs4all.explain()
- nirs4all.retrain()
- nirs4all.session()
"""

import warnings
from pathlib import Path

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold, ShuffleSplit, cross_val_predict
from sklearn.preprocessing import MinMaxScaler

import nirs4all
from tests._core_reads import lines


class TestRunFunction:
    """Tests for nirs4all.run() function."""

    def test_run_with_list_pipeline_and_path_dataset(self, sample_regression_data_path):
        """Test run() with pipeline as list and dataset as path."""

        pipeline = [
            MinMaxScaler(),
            ShuffleSplit(n_splits=2, test_size=0.3),
            {"model": PLSRegression(n_components=5)}
        ]

        result = nirs4all.run(
            pipeline=pipeline,
            dataset=sample_regression_data_path,
            verbose=0,
            save_artifacts=False,
        )

        # Verify result type
        assert isinstance(result, nirs4all.Results)

        # Verify predictions are available
        assert len(result.models) > 0

        # Verify convenience accessors work
        assert result.best is not None
        assert not np.isnan(result.best.score(partition="test"))

    def test_metric_shortcuts_describe_selected_model_regression(self, sample_regression_data_path):
        """Each test score of the best model is the one of its refit, and not of a fold.

        Uses ShuffleSplit so the fold model with the highest validation R² differs from the refit.
        """
        from n4m import roles
        from sklearn.cross_decomposition import PLSRegression
        from sklearn.model_selection import ShuffleSplit


        pipeline = [
            roles.SNV(),
            {"y_processing": MinMaxScaler()},
            ShuffleSplit(n_splits=3, random_state=42),
            {"model": PLSRegression(n_components=10)},
        ]
        result = nirs4all.run(pipeline=pipeline, dataset=sample_regression_data_path, verbose=0, save_artifacts=False)

        best = result.best
        final = best.predictions("test", "refit")
        squares = np.mean((final.measured - final.predicted) ** 2)

        assert best.score("test.rmse") == pytest.approx(best.score(partition="test"), abs=1e-9)
        assert best.score("test.rmse") == pytest.approx(np.sqrt(squares), abs=1e-9)
        assert best.score("test.r2") == pytest.approx(1 - squares / np.var(final.measured), abs=1e-9)

    def test_metric_shortcuts_describe_selected_model_classification(self, sample_classification_data_path):
        """The score without a name is the balanced accuracy, and the accuracy is the one of the same model."""
        from n4m import roles
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import StratifiedKFold


        pipeline = [
            roles.SNV(),
            StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
            {"model": RandomForestClassifier(n_estimators=30, max_depth=6, random_state=42, n_jobs=1)},
        ]
        result = nirs4all.run(pipeline=pipeline, dataset=sample_classification_data_path, verbose=0, save_artifacts=False)

        best = result.best
        final = best.predictions("test", "refit")
        right = final.measured == final.predicted
        assert best.score(partition="test") == pytest.approx(np.mean([right[final.measured == name].mean() for name in np.unique(final.measured)]), abs=1e-9)
        assert best.score("test.accuracy") == pytest.approx(np.mean(right), abs=1e-9)

    def test_run_with_random_state(self, sample_regression_data_path):
        """Test run() with random_state for reproducibility."""

        pipeline = [
            MinMaxScaler(),
            ShuffleSplit(n_splits=2, test_size=0.3, random_state=42),
            {"model": PLSRegression(n_components=5)}
        ]

        result1 = nirs4all.run(
            pipeline=pipeline,
            dataset=sample_regression_data_path,
            verbose=0,
            save_artifacts=False,
            random_state=42,
        )

        result2 = nirs4all.run(
            pipeline=pipeline,
            dataset=sample_regression_data_path,
            verbose=0,
            save_artifacts=False,
            random_state=42,
        )

        # With same random state, results should be similar
        assert abs(result1.best.score(partition="test") - result2.best.score(partition="test")) < 0.01

class TestSessionContextManager:
    """Tests for nirs4all.session() context manager."""

    def test_session_multiple_runs(self):
        """Two recipes in one session read its options, and each has the scores of its own model."""
        x = np.random.default_rng(3).normal(size=(24, 4))
        y = x[:, 0] - x[:, 1] ** 2
        with nirs4all.session(verbose=0, save_artifacts=False, save_charts=False, random_state=5, refit=False) as s:
            results = [nirs4all.run([KFold(3), PLSRegression(n_components=count)], (x, y), session=s) for count in (1, 3)]
        for result, count in zip(results, (1, 3), strict=True):
            expected = cross_val_predict(PLSRegression(n_components=count), x, y, cv=KFold(3))
            assert result.best.score() == pytest.approx(np.sqrt(np.mean((expected - y) ** 2)), rel=1e-9)
            assert result.random_state == 5
            assert not lines(result, fold="refit")

    def test_an_option_of_a_run_wins_over_that_of_the_session(self, tmp_path):
        x = np.random.default_rng(3).normal(size=(24, 4))
        shared = {"verbose": 0, "save_charts": False, "refit": False, "random_state": 5, "workspace_path": tmp_path / "session"}
        with nirs4all.session([MinMaxScaler(), PLSRegression(n_components=2)], "shared", **shared) as s:
            of_session, own = s.run((x, x[:, 0])), s.run((x, x[:, 0]), refit=True, random_state=6, workspace_path=tmp_path / "own")
        for result, seed, refitted, folder in ((of_session, 5, False, "session"), (own, 6, True, "own")):
            assert result.random_state == seed
            assert bool(lines(result, fold="refit")) == refitted
            with nirs4all.open_workspace(tmp_path / folder) as workspace:
                assert list(workspace.results().runs["run"]) == [result.best.run]

    def test_a_session_says_what_is_missing(self):
        with nirs4all.session(verbose=0) as empty, nirs4all.session([PLSRegression(n_components=2)]) as untrained:
            with pytest.raises(ValueError, match="pipeline"):
                empty.run((np.eye(6), np.arange(6.0)))
            with pytest.raises(ValueError, match="no model yet"):
                untrained.predict(np.eye(6))

    def test_a_closed_session_refuses_every_use(self, tmp_path):
        x = np.random.default_rng(3).normal(size=(24, 4))
        data = (x, x[:, 0])
        with nirs4all.session([PLSRegression(n_components=2)], verbose=0, save_charts=False, workspace_path=tmp_path / "runs") as s:
            s.run(data)
        s.close()
        for use in (lambda: s.run(data), lambda: s.predict(x), lambda: s.retrain(data), lambda: s.save(tmp_path / "late.n4a"),
                    s.__enter__, lambda: nirs4all.run([PLSRegression(n_components=2)], data, session=s)):
            with pytest.raises(nirs4all.SessionClosedError):
                use()
        assert not (tmp_path / "late.n4a").exists()

    def test_a_session_keeps_the_model_of_a_file_that_is_replaced(self, tmp_path):
        x = np.random.default_rng(3).normal(size=(24, 4))
        result = nirs4all.run([PLSRegression(n_components=2)], (x, x[:, 0]), verbose=0, save_charts=False, workspace_path=tmp_path / "runs")
        path = result.export(tmp_path / "model.n4a")
        with nirs4all.load_session(path) as s:
            expected = s.predict(x).predicted
            path.write_bytes(b"replaced")
            np.testing.assert_array_equal(s.predict(x).predicted, expected)
        with pytest.raises(ValueError):
            nirs4all.load_session(path)

    @pytest.mark.parametrize("option", [{"name": "cohort"}, {"workspace_path": "runs"}])
    def test_a_prediction_refuses_an_option_before_it_reads_anything(self, option):
        with pytest.raises(ValueError, match=next(iter(option))):
            nirs4all.predict("missing.n4a", "missing_data", **option)

    def test_a_failed_run_keeps_the_model_of_the_session(self):
        x = np.random.default_rng(3).normal(size=(24, 4))
        s = nirs4all.Session([PLSRegression(n_components=2)], verbose=0, save_charts=False, save_artifacts=False)
        assert not s.is_trained
        s.run((x, x[:, 0]))
        expected = s.predict(x).predicted
        with pytest.raises(ValueError, match="n_components"):
            s.run((x[:, :1], x[:, 0]))
        assert s.is_trained
        np.testing.assert_array_equal(s.predict(x).predicted, expected)

    def test_a_plain_dataset_gives_no_warning(self):
        x = np.random.default_rng(3).normal(size=(24, 4))
        data = nirs4all.data.SpectroDataset("plain")
        data.add_samples(x, {"partition": "train"})
        data.add_targets(x[:, 0])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            nirs4all.run([PLSRegression(n_components=2)], data, verbose=0, save_charts=False, save_artifacts=False)

    def test_a_run_changes_neither_the_arrays_nor_the_steps_of_the_caller(self):
        x = np.random.default_rng(3).normal(size=(24, 4))
        y = x[:, 0] * 3 + 1
        arrays, scale, target, model = (x.copy(), y.copy()), MinMaxScaler(), MinMaxScaler(), PLSRegression(n_components=2)
        nirs4all.run([scale, {"y_processing": target}, model], (x, y), verbose=0, save_charts=False, save_artifacts=False)
        np.testing.assert_array_equal(x, arrays[0])
        np.testing.assert_array_equal(y, arrays[1])
        assert not [name for step in (scale, target, model) for name in vars(step) if name.endswith("_")]

    def test_a_quiet_run_prints_nothing(self, capfd):
        x = np.random.default_rng(3).normal(size=(24, 4))
        for verbose in (0, 1):
            nirs4all.run([PLSRegression(n_components=2)], (x, x[:, 0]), verbose=verbose, save_charts=False, save_artifacts=False)
            printed = capfd.readouterr()
            assert bool(printed.out + printed.err) == bool(verbose)

    def test_session_never_creates_a_runner(self):

        with nirs4all.session(verbose=0) as session:
            assert not hasattr(session, "runner")
            assert not hasattr(session, "_runner")


class TestResultClasses:
    """Tests for result classes."""

    def test_the_text_of_results(self, sample_regression_data_path):
        """`text()` says what the run gave, and the object prints it."""

        pipeline = [
            MinMaxScaler(),
            ShuffleSplit(n_splits=2, test_size=0.3),
            {"model": PLSRegression(n_components=5)}
        ]

        result = nirs4all.run(
            pipeline=pipeline,
            dataset=sample_regression_data_path,
            verbose=0,
            save_artifacts=False,
        )

        for shown in (result, result.models, result.best, result.best.predictions("cv")):
            assert repr(shown) == str(shown) == shown.text() != ""
        assert result.best.name in result.text()

    def test_predictions_of_another_program(self):
        predictions = nirs4all.predictions([1.0, 2.0, 3.0], ["a", "b", "c"])
        assert predictions.predicted.tolist() == [1.0, 2.0, 3.0]
        assert predictions.sample_ids.tolist() == ["a", "b", "c"]


class TestPackageExports:
    """Tests for package-level exports."""


    def test_api_module_imports(self):
        """Test that all API functions are importable from nirs4all.api."""
        from nirs4all.api import explain, predict, retrain, run, session

        assert callable(run)
        assert callable(predict)
        assert callable(explain)
        assert callable(retrain)
        assert callable(session)

# Fixtures
@pytest.fixture
def sample_regression_data_path():
    """Path to sample regression data."""
    # Try to find the sample data directory
    candidates = [
        Path(__file__).parent.parent.parent.parent / "examples" / "sample_data" / "regression",
        Path("examples/sample_data/regression"),
        Path("sample_data/regression"),
    ]

    for path in candidates:
        if path.exists():
            return str(path)

    # If no sample data found, create temporary data
    pytest.skip("Sample regression data not found")

@pytest.fixture
def sample_classification_data_path():
    """Path to sample classification data."""
    candidates = [
        Path(__file__).parent.parent.parent.parent / "examples" / "sample_data" / "classification",
        Path("examples/sample_data/classification"),
        Path("sample_data/classification"),
    ]

    for path in candidates:
        if path.exists():
            return str(path)

    pytest.skip("Sample classification data not found")
