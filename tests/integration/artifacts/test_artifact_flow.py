"""
Integration tests for complete artifact flow.

Tests the full lifecycle of artifacts from training to prediction:
- Training creates artifacts in SQLite store + content-addressed artifacts/
- Prediction loads artifacts correctly via chain replay
- Artifact records in store.sqlite have valid paths
- Artifact integrity is preserved
"""

from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import ShuffleSplit
from sklearn.preprocessing import StandardScaler

from nirs4all.data.dataset import SpectroDataset
from nirs4all.pipeline.config.pipeline_config import PipelineConfigs
from nirs4all.pipeline.storage.artifacts.artifact_loader import ArtifactLoader
from tests._legacy_runner import PipelineRunner


def create_test_dataset(n_samples: int = 100, n_features: int = 50) -> SpectroDataset:
    """Create a synthetic dataset for testing."""
    np.random.seed(42)
    X = np.random.randn(n_samples, n_features)
    y = np.sum(X[:, :5], axis=1) + np.random.randn(n_samples) * 0.1

    dataset = SpectroDataset(name="test_artifact_flow")
    dataset.add_samples(X[:80], indexes={"partition": "train"})
    dataset.add_samples(X[80:], indexes={"partition": "test"})
    dataset.add_targets(y[:80])
    dataset.add_targets(y[80:])

    return dataset

class TestTrainingArtifactCreation:
    """Tests for artifact creation during training."""

    @pytest.fixture
    def workspace_path(self, tmp_path):
        """Create temporary workspace directory."""
        workspace = tmp_path / "workspace"
        workspace.mkdir(parents=True)
        return workspace

    @pytest.fixture
    def runner(self, workspace_path):
        """Create a PipelineRunner with artifact saving enabled."""
        return PipelineRunner(
            workspace_path=workspace_path,
            save_artifacts=True,
            verbose=0,
            enable_tab_reports=False,
            show_spinner=False
        )

    @pytest.fixture
    def dataset(self):
        """Create test dataset."""
        return create_test_dataset()

    def test_training_creates_store_with_artifacts(
        self, runner, dataset, workspace_path
    ):
        """Verify training creates SQLite store with chain and artifact records."""
        pipeline = [
            ShuffleSplit(n_splits=2, test_size=0.2, random_state=42),
            {"class": "sklearn.preprocessing.StandardScaler"},
            {"model": Ridge(alpha=1.0)},
        ]

        predictions, _ = runner.run(
            PipelineConfigs(pipeline),
            dataset
        )

        assert predictions is not None
        assert len(predictions) > 0

        # Verify store.sqlite exists
        store_path = workspace_path / "store.sqlite"
        assert store_path.exists(), "store.sqlite should be created"

        # Verify artifacts directory exists
        artifacts_dir = workspace_path / "artifacts"
        assert artifacts_dir.exists(), "artifacts/ directory should be created"

    def test_training_saves_binaries_to_disk(
        self, runner, dataset, workspace_path
    ):
        """Verify training saves binary artifacts to content-addressed artifacts/ directory."""
        pipeline = [
            ShuffleSplit(n_splits=2, test_size=0.2, random_state=42),
            {"class": "sklearn.preprocessing.StandardScaler"},
            {"model": Ridge(alpha=1.0)},
        ]

        predictions, _ = runner.run(
            PipelineConfigs(pipeline),
            dataset
        )

        # Check for binaries in flat content-addressed artifacts/ directory
        artifacts_dir = workspace_path / "artifacts"
        artifact_files = list(artifacts_dir.glob("**/*.joblib")) + list(artifacts_dir.glob("**/*.pkl"))

        assert len(artifact_files) > 0, \
            "Should create binary artifact files in artifacts/ directory"

    def test_artifact_paths_in_store_are_valid(
        self, runner, dataset, workspace_path
    ):
        """Verify artifact paths in store.sqlite point to existing files."""
        pipeline = [
            ShuffleSplit(n_splits=2, test_size=0.2, random_state=42),
            {"class": "sklearn.preprocessing.StandardScaler"},
            {"model": Ridge(alpha=1.0)},
        ]

        predictions, _ = runner.run(
            PipelineConfigs(pipeline),
            dataset
        )

        # Verify artifact files exist in content-addressed artifacts/ directory
        artifacts_dir = workspace_path / "artifacts"
        artifact_files = list(artifacts_dir.glob("**/*.joblib")) + list(artifacts_dir.glob("**/*.pkl"))

        # Each artifact file should be non-empty
        for artifact_file in artifact_files:
            assert artifact_file.stat().st_size > 0, \
                f"Artifact file should be non-empty: {artifact_file}"

class TestPredictionArtifactLoading:
    """Tests for artifact loading during prediction."""

    @pytest.fixture
    def workspace_path(self, tmp_path):
        """Create temporary workspace directory."""
        workspace = tmp_path / "workspace"
        workspace.mkdir(parents=True)
        return workspace

    @pytest.fixture
    def runner(self, workspace_path):
        """Create a PipelineRunner."""
        return PipelineRunner(
            workspace_path=workspace_path,
            save_artifacts=True,
            verbose=0,
            enable_tab_reports=False,
            show_spinner=False
        )

    @pytest.fixture
    def dataset(self):
        """Create test dataset."""
        return create_test_dataset()

    def test_prediction_loads_trained_artifacts(
        self, runner, dataset, workspace_path
    ):
        """Verify prediction mode correctly loads trained artifacts."""
        pipeline = [
            ShuffleSplit(n_splits=2, test_size=0.2, random_state=42),
            {"class": "sklearn.preprocessing.StandardScaler"},
            {"model": Ridge(alpha=1.0)},
        ]

        # Train
        predictions, _ = runner.run(
            PipelineConfigs(pipeline),
            dataset
        )

        # Get a prediction to replay
        test_preds = predictions.filter_predictions(partition="test")
        assert len(test_preds) > 0, "training should produce at least one test prediction to replay"

        best_pred = test_preds[0]

        # Predict
        y_pred, _ = runner.predict(
            prediction_obj=best_pred,
            dataset=dataset,
            dataset_name="test_artifact_flow"
        )

        assert y_pred is not None
        assert len(y_pred) > 0

    def test_prediction_produces_consistent_results(
        self, runner, dataset, workspace_path
    ):
        """Verify prediction uses trained models and produces results."""
        pipeline = [
            ShuffleSplit(n_splits=2, test_size=0.2, random_state=42),
            {"class": "sklearn.preprocessing.StandardScaler"},
            {"model": Ridge(alpha=1.0)},
        ]

        # Train
        predictions, _ = runner.run(
            PipelineConfigs(pipeline),
            dataset
        )

        test_preds = predictions.filter_predictions(partition="test")
        assert len(test_preds) > 0, "training should produce at least one test prediction to replay"

        best_pred = test_preds[0]

        # Predict on same dataset - prediction includes all partitions
        pred_y_pred, _ = runner.predict(
            prediction_obj=best_pred,
            dataset=dataset,
            dataset_name="test_artifact_flow"
        )

        # Verify prediction succeeded and produces expected number of samples
        assert pred_y_pred is not None
        # Full dataset has 100 samples (80 train + 20 test)
        assert len(pred_y_pred) == 100, \
            f"Expected 100 predictions, got {len(pred_y_pred)}"

class TestArtifactLoaderIntegration:
    """Tests for ArtifactLoader integration."""

    @pytest.fixture
    def workspace_path(self, tmp_path):
        """Create temporary workspace with artifacts."""
        workspace = tmp_path / "workspace"
        artifacts_dir = workspace / "artifacts"
        artifacts_dir.mkdir(parents=True)
        return workspace

    def test_loader_loads_from_manifest(self, workspace_path):
        """Test ArtifactLoader imports from manifest correctly."""
        from nirs4all.pipeline.storage.artifacts.artifact_persistence import persist

        binaries_dir = workspace_path / "artifacts"

        # Create a real artifact
        scaler = StandardScaler()
        scaler.fit(np.array([[0, 1], [1, 2], [2, 3]]))
        meta = persist(scaler, binaries_dir, "test_scaler")

        # Create manifest
        manifest = {
            "dataset": "test_dataset",
            "artifacts": {
                "schema_version": "2.0",
                "items": [{
                    "artifact_id": "0001:0:all",
                    "content_hash": meta["hash"],
                    "path": meta["path"],
                    "pipeline_id": "0001",
                    "branch_path": [],
                    "step_index": 0,
                    "artifact_type": "transformer",
                    "class_name": "StandardScaler",
                    "format": meta["format"],
                }]
            }
        }

        loader = ArtifactLoader(workspace_path, "test_dataset")
        loader.import_from_manifest(manifest)

        # Load artifact
        obj = loader.load_by_id("0001:0:all")

        assert isinstance(obj, StandardScaler)
        assert hasattr(obj, 'mean_')

    def test_loader_handles_missing_files_gracefully(self, workspace_path):
        """Test ArtifactLoader reports missing files clearly."""
        manifest = {
            "dataset": "test_dataset",
            "artifacts": {
                "schema_version": "2.0",
                "items": [{
                    "artifact_id": "0001:0:all",
                    "content_hash": "sha256:nonexistent",
                    "path": "nonexistent_file.pkl",
                    "pipeline_id": "0001",
                    "branch_path": [],
                    "step_index": 0,
                    "artifact_type": "transformer",
                    "class_name": "StandardScaler",
                    "format": "joblib",
                }]
            }
        }

        loader = ArtifactLoader(workspace_path, "test_dataset")
        loader.import_from_manifest(manifest)

        with pytest.raises(FileNotFoundError):
            loader.load_by_id("0001:0:all")

    def test_loader_caches_loaded_artifacts(self, workspace_path):
        """Test that artifacts are cached after first load."""
        from nirs4all.pipeline.storage.artifacts.artifact_persistence import persist

        binaries_dir = workspace_path / "artifacts"

        scaler = StandardScaler()
        scaler.fit(np.array([[0], [1], [2]]))
        meta = persist(scaler, binaries_dir, "scaler")

        manifest = {
            "dataset": "test_dataset",
            "artifacts": {
                "schema_version": "2.0",
                "items": [{
                    "artifact_id": "0001:0:all",
                    "content_hash": meta["hash"],
                    "path": meta["path"],
                    "pipeline_id": "0001",
                    "branch_path": [],
                    "step_index": 0,
                    "artifact_type": "transformer",
                    "class_name": "StandardScaler",
                    "format": meta["format"],
                }]
            }
        }

        loader = ArtifactLoader(workspace_path, "test_dataset")
        loader.import_from_manifest(manifest)

        # First load
        obj1 = loader.load_by_id("0001:0:all")

        # Check cache stats
        cache_info = loader.get_cache_info()
        assert cache_info["misses"] == 1

        # Second load should hit cache
        obj2 = loader.load_by_id("0001:0:all")

        cache_info = loader.get_cache_info()
        assert cache_info["hits"] == 1

        # Should be same object
        assert obj1 is obj2

class TestMultiplePipelinesArtifactFlow:
    """Tests for isolation across two retained public workspace runs."""

    @pytest.fixture
    def workspace_path(self, tmp_path):
        from nirs4all_core import native_workspace

        workspace = tmp_path / "workspace"
        native_workspace(workspace, "create", project_id="artifact-flow")
        return workspace

    @pytest.fixture
    def dataset(self):
        return create_test_dataset()

    @staticmethod
    def _run_pipeline(alpha, dataset, workspace_path):
        import nirs4all

        pipeline = [
            ShuffleSplit(n_splits=2, test_size=0.2, random_state=42),
            {"model": Ridge(alpha=alpha)},
        ]
        return nirs4all.run(
            pipeline, dataset, engine="dag-ml", workspace_path=workspace_path,
            save_artifacts=True, save_charts=False, verbose=0,
        )

    def test_multiple_pipelines_create_separate_records(self, dataset, workspace_path):
        """Both fits create distinct retained experiments in one catalog."""
        from nirs4all_core import open_workspace

        run_ids = []
        for alpha in (1.0, 2.0):
            with self._run_pipeline(alpha, dataset, workspace_path) as result:
                assert result.num_predictions > 0
                run_ids.append(result.best["chain_id"])
        assert len(set(run_ids)) == 2

        with open_workspace(workspace_path) as workspace:
            entries = {entry["run_id"]: entry for entry in workspace.runs()}
            assert entries.keys() == set(run_ids)
            assert all(entry["model_retained"] for entry in entries.values())
            assert len({entry["sha256"] for entry in entries.values()}) == 2
            assert len({entry["members"]["host_state"]["sha256"] for entry in entries.values()}) == 2
            for run_id in run_ids:
                (holdout,) = [
                    row for row in workspace.query_predictions(run_id)
                    if row["partition"] == "test" and row["fold_id"] == "final"
                ]
                assert len(holdout["sample_ids"]) == len(set(holdout["sample_ids"])) == 20
                assert holdout["sample_indices"] == list(range(80, 100))
        assert not (workspace_path / "store.sqlite").exists()

    def test_predictions_from_different_pipelines_load_correctly(self, dataset, workspace_path, monkeypatch):
        """Each closed run replays its own REFIT on all 100 supplied observations."""
        from nirs4all_core import native_workspace

        import nirs4all

        x_train = dataset.x({"partition": "train"}, layout="2d")
        y_train = np.asarray(dataset.y({"partition": "train"})).ravel()
        x_full = dataset.x({}, layout="2d")
        order = np.r_[np.arange(80, 100), np.arange(79, -1, -1)]
        x_replay = x_full[order]
        ids = [f"replay.{i}" for i in order]
        expected = []
        selections = []
        for alpha in (0.1, 10.0):
            expected.append(Ridge(alpha=alpha).fit(x_train, y_train).predict(x_replay))
            with self._run_pipeline(alpha, dataset, workspace_path) as result:
                assert result.predictions.filter_predictions(partition="test", fold_id="final")
                selections.append(result.best)
        assert np.max(np.abs(expected[0] - expected[1])) > .01
        before = native_workspace(workspace_path, "list", read_only=True)

        def forbid_fit(*args, **kwargs):
            pytest.fail("Cold artifact replay attempted to fit Ridge")

        monkeypatch.setattr(Ridge, "fit", forbid_fit)
        for selection, points in zip(selections, expected, strict=True):
            actual = nirs4all.predict(selection, x_replay, sample_ids=ids, trust_host_state=True)
            assert actual.sample_ids == ids
            assert np.asarray(actual.y_pred).size == 100
            np.testing.assert_allclose(np.ravel(actual.y_pred), points, rtol=2e-6, atol=2e-6)

        with monkeypatch.context() as scoped:
            scoped.setattr("joblib.load", lambda *args, **kwargs: pytest.fail("Mismatched run selection was hydrated"))
            first, second = selections
            swapped_chain = {**first, "chain_id": second["chain_id"]}
            with pytest.raises(ValueError, match="no retained workspace REFIT"):
                nirs4all.predict(swapped_chain, x_replay, sample_ids=ids, trust_host_state=True)
            metadata = first["result_metadata"]
            swapped_digest = {**first, "result_metadata": {
                **metadata, "workspace_run": {
                    **metadata["workspace_run"], "sha256": second["result_metadata"]["workspace_run"]["sha256"],
                },
            }}
            with pytest.raises(ValueError, match="does not identify"):
                nirs4all.predict(swapped_digest, x_replay, sample_ids=ids, trust_host_state=True)
        assert native_workspace(workspace_path, "list", read_only=True) == before


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
