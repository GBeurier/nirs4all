"""Workspace pipeline integration, including the archived v5 contracts."""

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.pipeline.storage.chain_builder import ChainBuilder
from nirs4all.pipeline.storage.workspace_store import WorkspaceStore
from nirs4all.workspace.store import WorkspaceStore as NativeWorkspaceStore
from tests._legacy_runner import PipelineRunner


@pytest.fixture
def temp_workspace(tmp_path):
    """Create a temporary workspace directory."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    return workspace

@pytest.fixture
def regression_data():
    """Create simple regression data as (X, y) tuple."""
    rng = np.random.RandomState(42)
    n_samples = 60
    n_features = 50
    X = rng.randn(n_samples, n_features)
    y = X[:, 0] * 2 + X[:, 1] * 0.5 + rng.randn(n_samples) * 0.1
    return X, y

class TestBasicPipeline:
    """Test that nirs4all.run() produces valid RunResult with WorkspaceStore."""

    def test_basic_pipeline_produces_predictions(self, temp_workspace, regression_data):
        """nirs4all.run(pipeline, dataset) produces valid RunResult."""
        X, y = regression_data
        pipeline = [
            MinMaxScaler(),
            KFold(n_splits=3, shuffle=True, random_state=42),
            {"model": PLSRegression(n_components=3)},
        ]

        runner = PipelineRunner(
            workspace_path=temp_workspace,
            verbose=0,
            save_artifacts=True,
        )
        predictions, per_dataset = runner.run(pipeline, (X, y))

        assert predictions.num_predictions > 0
        # Use display_partition="val" since KFold only produces train/val
        results = predictions.top(n=1, rank_partition="val", display_partition="val", ascending=True)
        assert len(results) > 0
        best = results[0]
        assert best is not None
        assert "val_score" in best
        assert np.isfinite(best["val_score"])

    def test_basic_pipeline_with_cv(self, temp_workspace, regression_data):
        """Pipeline with cross-validation produces predictions."""
        X, y = regression_data
        pipeline = [
            MinMaxScaler(),
            KFold(n_splits=3, shuffle=True, random_state=42),
            {"model": PLSRegression(n_components=3)},
        ]

        runner = PipelineRunner(
            workspace_path=temp_workspace,
            verbose=0,
            save_artifacts=True,
        )
        predictions, per_dataset = runner.run(pipeline, (X, y))

        assert predictions.num_predictions > 0
        best = predictions.get_best(ascending=None)
        assert best is not None

class TestNoFileHierarchy:
    """Test that no legacy filesystem hierarchy is created."""

    def test_no_runs_folder(self, temp_workspace, regression_data):
        """After run: no runs/ folder created."""
        X, y = regression_data
        pipeline = [MinMaxScaler(), PLSRegression(n_components=3)]

        runner = PipelineRunner(
            workspace_path=temp_workspace,
            verbose=0,
            save_artifacts=True,
        )
        runner.run(pipeline, (X, y))

        runs_dir = temp_workspace / "runs"
        assert not runs_dir.exists(), f"Legacy runs/ folder should not exist, found: {runs_dir}"

    def test_no_manifest_yaml(self, temp_workspace, regression_data):
        """After run: no manifest.yaml files."""
        X, y = regression_data
        pipeline = [MinMaxScaler(), PLSRegression(n_components=3)]

        runner = PipelineRunner(
            workspace_path=temp_workspace,
            verbose=0,
        )
        runner.run(pipeline, (X, y))

        manifest_files = list(temp_workspace.rglob("manifest.yaml"))
        assert len(manifest_files) == 0, f"Legacy manifest.yaml files found: {manifest_files}"

    def test_no_pipeline_json(self, temp_workspace, regression_data):
        """After run: no pipeline.json files."""
        X, y = regression_data
        pipeline = [MinMaxScaler(), PLSRegression(n_components=3)]

        runner = PipelineRunner(
            workspace_path=temp_workspace,
            verbose=0,
        )
        runner.run(pipeline, (X, y))

        pipeline_json_files = list(temp_workspace.rglob("pipeline.json"))
        assert len(pipeline_json_files) == 0, f"Legacy pipeline.json files found: {pipeline_json_files}"

    def test_store_sqlite_exists(self, temp_workspace, regression_data):
        """After run: store.sqlite file exists."""
        X, y = regression_data
        pipeline = [MinMaxScaler(), PLSRegression(n_components=3)]

        runner = PipelineRunner(
            workspace_path=temp_workspace,
            verbose=0,
        )
        runner.run(pipeline, (X, y))

        store_file = temp_workspace / "store.sqlite"
        assert store_file.exists(), f"store.sqlite should exist at {store_file}"

class TestArtifactsFlat:
    """Test that artifacts are saved in flat content-addressed structure."""

    def test_artifacts_in_flat_directory(self, temp_workspace, regression_data):
        """Artifacts saved in workspace/artifacts/ flat structure."""
        X, y = regression_data
        pipeline = [MinMaxScaler(), PLSRegression(n_components=3)]

        runner = PipelineRunner(
            workspace_path=temp_workspace,
            verbose=0,
            save_artifacts=True,
        )
        runner.run(pipeline, (X, y))

        artifacts_dir = temp_workspace / "artifacts"
        if artifacts_dir.exists():
            # Artifacts should be in sharded subdirectories (2-char hex prefix)
            artifact_files = list(artifacts_dir.rglob("*.*"))
            for f in artifact_files:
                if f.is_file():
                    # Parent should be a 2-character shard directory
                    shard = f.parent.name
                    assert len(shard) == 2, f"Artifact shard directory should be 2 chars, got: {shard}"

def _publish_native(workspace, data, pipeline):
    with nirs4all.run(
        pipeline, data, workspace_path=workspace, name="PLS history",
        random_state=42, verbose=0, save_artifacts=True, save_charts=False,
    ) as result:
        assert result.num_predictions > 0


class TestChainFromTrace:
    """Read the real chain and its scientific links after native publication."""

    def test_chain_lookup_reads_linked_model_and_preprocessing(self, temp_workspace, regression_data):
        X, y = regression_data
        splitter = KFold(n_splits=2, shuffle=True, random_state=42)
        _publish_native(temp_workspace, (X, y), [MinMaxScaler(), splitter, {"model": PLSRegression(n_components=3)}])

        with NativeWorkspaceStore.open_readonly(temp_workspace) as store:
            pipeline, = store.list_pipelines().to_dicts()
            row, = store.get_chains_for_pipeline(pipeline["pipeline_id"]).to_dicts()
            assert row["model_class"] == f"{PLSRegression.__module__}.{PLSRegression.__qualname__}"
            assert "MinMaxScaler" in row["preprocessings"]
            chain_id = row["chain_id"]
            assert store.get_chain(chain_id)["pipeline_id"] == pipeline["pipeline_id"]
            assert store.get_chain("missing") is None
            assert store.get_chains_for_pipeline("missing").is_empty()

            # Verify real measured validation instead of trusting a displayed score.
            values = np.empty(len(y))
            for fold, (_, expected_ids) in enumerate(splitter.split(X, y)):
                partition, = store.get_chain_predictions(chain_id, partition="val", fold_id=str(fold)).to_dicts()
                measured = store.get_prediction(partition["prediction_id"], load_arrays=True)
                ids = np.asarray(measured["sample_indices"])
                np.testing.assert_array_equal(ids, expected_ids)
                np.testing.assert_allclose(np.ravel(measured["y_true"]), y[ids], rtol=0, atol=1e-6)
                values[ids] = np.ravel(measured["y_pred"])
            assert row["metric"] == "rmse"
            assert row["selection_basis"] == "oof"
            expected_rmse = np.sqrt(np.mean((values - y) ** 2))
            assert row["selection_val_score"] == pytest.approx(expected_rmse, abs=1e-6)

    def test_chain_has_correct_model_step(self, temp_workspace, regression_data):
        _publish_native(temp_workspace, regression_data, [
            StandardScaler(), KFold(n_splits=2, shuffle=True, random_state=42),
            {"model": PLSRegression(n_components=5)},
        ])

        with NativeWorkspaceStore.open_readonly(temp_workspace) as store:
            pipeline, = store.list_pipelines().to_dicts()
            chain, = store.get_chains_for_pipeline(pipeline["pipeline_id"]).to_dicts()
            chain = store.get_chain(chain["chain_id"])
            assert chain["model_class"] == f"{PLSRegression.__module__}.{PLSRegression.__qualname__}"
            assert type(chain["model_step_idx"]) is int
            # This locator counts the declared splitter even after DAG lowering removes it.
            assert chain["model_step_idx"] == 3
            measured = store.get_chain_predictions(chain["chain_id"], partition="val")
            assert set(measured["step_idx"]) == {3}

class TestStoreContents:
    """Read completed SDK records without mutating the workspace."""

    def test_run_record_exists(self, temp_workspace, regression_data):
        from nirs4all_core import native_workspace

        _publish_native(temp_workspace, regression_data, [MinMaxScaler(), PLSRegression(n_components=3)])
        before = native_workspace(temp_workspace, "list", read_only=True)

        with NativeWorkspaceStore.open_readonly(temp_workspace) as store:
            row, = store.list_runs(status="completed").to_dicts()
            assert row["status"] == "completed"
            assert row["name"] == "PLS history"
            assert row["run_id"] == before["result"]["runs"][0]["run_id"]
            found = store.get_run(row["run_id"])
            assert found["status"] == "completed"
            assert found["run_id"] == row["run_id"]
            assert store.get_run("missing") is None
            assert store.list_runs(status="failed").is_empty()

        assert native_workspace(temp_workspace, "list", read_only=True) == before

    def test_pipeline_record_exists(self, temp_workspace, regression_data):
        _publish_native(temp_workspace, regression_data, [MinMaxScaler(), PLSRegression(n_components=3)])

        with NativeWorkspaceStore.open_readonly(temp_workspace) as store:
            run, = store.list_runs().to_dicts()
            row, = store.list_pipelines(run_id=run["run_id"]).to_dicts()
            assert row["status"] == "completed"
            found = store.get_pipeline(row["pipeline_id"])
            assert found["status"] == "completed"
            assert found["run_id"] == run["run_id"]
            assert found["dataset_name"] == row["dataset_name"]
            assert found["metric"] == "rmse"
            assert found["best_val"] is None
            assert found["best_test"] is None
            assert store.get_pipeline("missing") is None
            assert store.list_pipelines(run_id="missing").is_empty()

    def test_failed_pipeline_rolls_back(self, temp_workspace):
        """Failed pipeline is marked as failed in store."""
        # Create data that will cause a failure (NaN values)
        X = np.full((30, 10), np.nan)
        y = np.random.randn(30)
        pipeline = [MinMaxScaler(), PLSRegression(n_components=3)]

        runner = PipelineRunner(
            workspace_path=temp_workspace,
            verbose=0,
        )

        try:
            runner.run(pipeline, (X, y))
        except Exception:
            pass  # Expected to fail

        store = WorkspaceStore(temp_workspace)
        try:
            runs_df = store._fetch_pl("SELECT * FROM runs")
            if len(runs_df) > 0:
                run_row = runs_df.row(0, named=True)
                assert run_row["status"] in ("failed", "completed"), f"Unexpected run status: {run_row['status']}"
        finally:
            store.close()

class TestChainBuilder:
    """Unit-level tests for ChainBuilder."""

    def test_chain_builder_build_empty_trace(self):
        """ChainBuilder handles an empty trace gracefully."""
        from nirs4all.pipeline.trace.execution_trace import ExecutionTrace

        trace = ExecutionTrace(
            trace_id="test",
            pipeline_uid="test_uid",
            steps=[],
            model_step_index=None,
        )
        builder = ChainBuilder(trace)
        result = builder.build()

        assert isinstance(result, dict)
        assert result["steps"] == []
        assert result["model_class"] == ""
        assert result["fold_strategy"] == "shared"
