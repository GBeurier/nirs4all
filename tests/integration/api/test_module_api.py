"""
Integration tests for the nirs4all module-level API.

Tests the new simplified API functions:
- nirs4all.run()
- nirs4all.predict()
- nirs4all.explain()
- nirs4all.retrain()
- nirs4all.session()
"""

import gc
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit
from sklearn.preprocessing import MinMaxScaler

import nirs4all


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
        assert isinstance(result, nirs4all.RunResult)

        # Verify predictions are available
        assert result.num_predictions > 0

        # Verify convenience accessors work
        assert result.best is not None
        assert not np.isnan(result.best_score)

    def test_run_with_numpy_arrays(self):
        """Test run() with numpy array dataset."""

        # Create sample data
        np.random.seed(42)
        X = np.random.randn(50, 100)
        y = np.random.randn(50)

        pipeline = [
            MinMaxScaler(),
            ShuffleSplit(n_splits=2, test_size=0.3),
            {"model": PLSRegression(n_components=3)}
        ]

        result = nirs4all.run(
            pipeline=pipeline,
            dataset=(X, y),
            verbose=0,
            save_artifacts=False,
        )

        assert result.num_predictions > 0
        assert result.best is not None

    def test_run_with_name_parameter(self, sample_regression_data_path):
        """Test run() with custom pipeline name."""

        pipeline = [
            MinMaxScaler(),
            ShuffleSplit(n_splits=2, test_size=0.3),
            {"model": PLSRegression(n_components=5)}
        ]

        result = nirs4all.run(
            pipeline=pipeline,
            dataset=sample_regression_data_path,
            name="CustomPipelineName",
            verbose=0,
            save_artifacts=False,
        )

        assert result.num_predictions > 0

    def test_run_returns_run_result_with_all_accessors(self, sample_regression_data_path):
        """Test that RunResult has all expected accessor properties."""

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

        # Test all accessors exist and work
        assert hasattr(result, 'predictions')
        assert hasattr(result, 'per_dataset')
        assert hasattr(result, 'best')
        assert hasattr(result, 'best_score')
        assert hasattr(result, 'best_rmse')
        assert hasattr(result, 'best_r2')
        assert hasattr(result, 'num_predictions')

        # Test methods
        top_3 = result.top(n=3)
        assert isinstance(top_3, list)

        datasets = result.get_datasets()
        assert isinstance(datasets, list)

        models = result.get_models()
        assert isinstance(models, list)

    def test_metric_shortcuts_describe_selected_model_regression(self, sample_regression_data_path):
        """best_score / best_rmse / best_r2 all describe the SAME selected (refit) model.

        Locks the cross-validation invariant: ``best_rmse`` equals the selected model's test RMSE
        (== ``best_score`` for an rmse-selected single model) and ``best_r2`` is THAT model's test
        R² — not a per-metric-reranked CV fold's. Uses ShuffleSplit so the highest-val-R² fold model
        differs from the rmse-selected refit (the case that exposed the old ``best_r2`` rerank bug).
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
        assert best, "expected a selected model"
        selected_rmse = best.get("scores", {}).get("test", {}).get("rmse")
        selected_r2 = best.get("scores", {}).get("test", {}).get("r2")
        assert selected_rmse is not None and selected_r2 is not None

        # rmse-selected single model: best_score == best_rmse == the selected model's test rmse.
        assert result.best_rmse == pytest.approx(result.best_score, abs=1e-9)
        assert result.best_rmse == pytest.approx(selected_rmse, abs=1e-9)
        # best_r2 is the SELECTED model's r2 (not a different fold's reranked-by-r2 value).
        assert result.best_r2 == pytest.approx(selected_r2, abs=1e-9)

    def test_metric_shortcuts_describe_selected_model_classification(self, sample_classification_data_path):
        """best_score and best_accuracy describe the SAME selected model.

        The classification selection metric (``balanced_accuracy`` on the legacy engine, ``accuracy``
        on dag-ml) is the model's own ``metric``; ``best_score`` is that metric's value on the
        selected model, and ``best_accuracy`` must be THAT model's plain accuracy — not a different
        CV fold reranked by plain accuracy (the old ``best_accuracy`` bug). Asserted engine-agnostic.
        """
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
        assert best, "expected a selected model"
        selected_test = best.get("scores", {}).get("test", {})
        selected_accuracy = selected_test.get("accuracy")
        assert selected_accuracy is not None
        # best_score is the selection metric's value on the selected model (engine-defined metric).
        selection_metric_value = selected_test.get(best.get("metric", ""))
        assert selection_metric_value is not None
        assert result.best_score == pytest.approx(selection_metric_value, abs=1e-9)
        # best_accuracy is the SELECTED model's plain accuracy, not a reranked fold's.
        assert result.best_accuracy == pytest.approx(selected_accuracy, abs=1e-9)

    def test_run_with_workspace_kwargs(self, sample_regression_data_path):
        """Test run() accepts workspace options on the DAG-ML path."""
        from nirs4all.core.logging import reset_logging

        pipeline = [
            MinMaxScaler(),
            ShuffleSplit(n_splits=2, test_size=0.3),
            {"model": PLSRegression(n_components=5)}
        ]

        # Use ignore_cleanup_errors=True to handle Windows file locking issues
        # where file handles may not be immediately released after close()
        cleanup_errors = sys.version_info >= (3, 10)
        tmpdir_kwargs = {"ignore_cleanup_errors": True} if cleanup_errors else {}

        with tempfile.TemporaryDirectory(**tmpdir_kwargs) as tmpdir:
            result = nirs4all.run(
                pipeline=pipeline,
                dataset=sample_regression_data_path,
                verbose=0,
                save_artifacts=True,
                workspace_path=tmpdir,
            )

            assert result.num_predictions > 0

            # Reset logging to close file handlers before temp directory cleanup
            # This is required on Windows where open file handles prevent deletion
            reset_logging()

            # Force garbage collection to release any lingering file handles
            # This helps on Windows where file handles may be held by cyclic refs
            gc.collect()

            # Small delay to allow OS to release file handles (Windows issue)
            if sys.platform == "win32":
                time.sleep(0.1)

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
        assert abs(result1.best_score - result2.best_score) < 0.01

class TestSessionContextManager:
    """Tests for nirs4all.session() context manager."""

    def test_session_basic_usage(self, sample_regression_data_path):
        """Test basic session usage."""

        pipeline = [
            MinMaxScaler(),
            ShuffleSplit(n_splits=2, test_size=0.3),
            {"model": PLSRegression(n_components=5)}
        ]

        with nirs4all.session(verbose=0, save_artifacts=False) as s:
            assert isinstance(s, nirs4all.Session)

            result = nirs4all.run(
                pipeline=pipeline,
                dataset=sample_regression_data_path,
                session=s,
            )

            assert result.num_predictions > 0

    def test_session_multiple_runs(self, sample_regression_data_path):
        """Test multiple runs within a session."""

        pipeline1 = [
            MinMaxScaler(),
            ShuffleSplit(n_splits=2, test_size=0.3),
            {"model": PLSRegression(n_components=3)}
        ]

        pipeline2 = [
            MinMaxScaler(),
            ShuffleSplit(n_splits=2, test_size=0.3),
            {"model": PLSRegression(n_components=10)}
        ]

        with nirs4all.session(verbose=0, save_artifacts=False) as s:
            result1 = nirs4all.run(pipeline1, sample_regression_data_path, session=s)
            result2 = nirs4all.run(pipeline2, sample_regression_data_path, session=s)

            assert result1.num_predictions > 0
            assert result2.num_predictions > 0

    def test_an_option_of_a_run_wins_over_that_of_the_session(self, tmp_path):
        x = np.random.default_rng(3).normal(size=(24, 4))
        shared = {"verbose": 0, "save_charts": False, "refit": False, "random_state": 5, "workspace_path": tmp_path / "session"}
        with nirs4all.session([MinMaxScaler(), PLSRegression(n_components=2)], "shared", **shared) as s:
            of_session, own = s.run((x, x[:, 0])), s.run((x, x[:, 0]), refit=True, random_state=6, workspace_path=tmp_path / "own")
        for result, seed, refitted, folder in ((of_session, 5, False, "session"), (own, 6, True, "own")):
            assert result.random_state["seed"] == seed
            assert bool(result.filter(fold_id="final")) == refitted
            with nirs4all.workspace.open_workspace(tmp_path / folder) as workspace:
                assert [run["run_id"] for run in workspace.find_runs()] == [result.run_id]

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
            expected = s.predict(x).values
            path.write_bytes(b"replaced")
            np.testing.assert_array_equal(s.predict(x).values, expected)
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
        expected = s.predict(x).values
        with pytest.raises(ValueError, match="n_components"):
            s.run((x[:, :1], x[:, 0]))
        assert s.is_trained
        np.testing.assert_array_equal(s.predict(x).values, expected)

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

    def test_run_result_summary(self, sample_regression_data_path):
        """Test RunResult.summary() method."""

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

        summary = result.summary()
        assert isinstance(summary, str)
        assert "RunResult" in summary

    def test_run_result_str_repr(self, sample_regression_data_path):
        """Test RunResult string representations."""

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

        # __repr__ should work
        repr_str = repr(result)
        assert "RunResult" in repr_str

        # __str__ should work (calls summary)
        str_str = str(result)
        assert len(str_str) > 0


    def test_predict_result_to_list(self):
        """Test PredictResult.to_list()."""
        from nirs4all import PredictResult

        y_pred = np.array([1.0, 2.0, 3.0])
        result = PredictResult(y_pred=y_pred)

        as_list = result.to_list()
        assert isinstance(as_list, list)
        assert as_list == [1.0, 2.0, 3.0]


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
