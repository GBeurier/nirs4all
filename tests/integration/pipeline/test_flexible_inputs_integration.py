"""
Integration tests for flexible input formats (Q11 example).

Tests direct numpy arrays, tuple inputs, and different pipeline formats.
Based on Q11_flexible_inputs.py example.
"""

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data import DatasetConfigs
from nirs4all.pipeline import PipelineConfigs


def _run(pipeline, dataset, *, name="", save_artifacts=False):
    return nirs4all.run(
        pipeline, dataset, name=name, engine="dag-ml", save_artifacts=save_artifacts, verbose=0, save_charts=False,
    )


def _ridge_oracle(X, y, training, request, *, alpha=1.0, scaled=True):
    fit, predict = X[training].astype(np.float32), X[request].astype(np.float32)
    if scaled:
        scaler = StandardScaler().fit(fit)
        fit, predict = scaler.transform(fit), scaler.transform(predict)
    return Ridge(alpha=alpha).fit(fit, y[training]).predict(predict)


def _assert_held_out(result, X, y, train_count, *, test_start=None, alpha=1.0, scaled=True):
    with result:
        assert result.execution_engine == "dag-ml"
        assert result.predictions.num_predictions > 0
        row = result.final
        indices = np.asarray(row["sample_indices"])
        expected_indices = np.arange(train_count if test_start is None else test_start, len(X))
        np.testing.assert_array_equal(indices, expected_indices)
        assert len(set(row["metadata"]["physical_sample_id"])) == len(indices)
        np.testing.assert_array_equal(np.asarray(row["y_true"]).ravel(), y[expected_indices])
        expected = _ridge_oracle(X, y, slice(train_count), expected_indices, alpha=alpha, scaled=scaled)
        np.testing.assert_allclose(np.asarray(row["y_pred"]).ravel(), expected, rtol=0, atol=1e-6)


class TestFlexibleInputsIntegration:
    """Integration tests for flexible input format handling."""

    @pytest.fixture
    def sample_numpy_data(self):
        """Generate sample numpy arrays for testing."""
        np.random.seed(42)
        n_samples = 100
        n_features = 50

        X = np.random.randn(n_samples, n_features)
        y = np.random.randn(n_samples)

        return X, y

    def test_traditional_approach_with_configs(self, sample_numpy_data):
        """Test traditional approach with PipelineConfigs + DatasetConfigs."""
        X, y = sample_numpy_data

        pipeline_steps = [
            {"preprocessing": StandardScaler()},
            {"model": Ridge(alpha=1.0)}
        ]

        pipeline_configs = PipelineConfigs(pipeline_steps, name="traditional")
        dataset_configs = DatasetConfigs({
            "name": "traditional_dataset",
            "train_x": X[:80],
            "train_y": y[:80],
            "test_x": X[80:],
            "test_y": y[80:]
        })

        result = _run(pipeline_configs, dataset_configs)

        # Verify results
        assert result is not None
        _assert_held_out(result, X, y, 80)

    def test_direct_list_and_tuple_approach(self, sample_numpy_data):
        """Test direct approach with list of steps + tuple (X, y, partition_info)."""
        X, y = sample_numpy_data

        pipeline_steps = [
            {"preprocessing": StandardScaler()},
            {"model": Ridge(alpha=1.0)}
        ]

        # Direct tuple with partition info
        partition_info = {"train": 80}  # First 80 samples for training
        result = _run(
            pipeline=pipeline_steps,
            dataset=(X, y, partition_info),
            name="direct",
        )

        _assert_held_out(result, X, y, 80)

    def test_dict_pipeline_with_tuple_dataset(self, sample_numpy_data):
        """Test dict pipeline format with tuple dataset."""
        X, y = sample_numpy_data

        pipeline_dict = {
            "pipeline": [
                {"preprocessing": StandardScaler()},
                {"model": Ridge(alpha=0.5)}
            ]
        }

        partition_info = {"train": 70}
        result = _run(
            pipeline=pipeline_dict,
            dataset=(X, y, partition_info),
            name="dict_pipeline"
        )

        _assert_held_out(result, X, y, 70, alpha=0.5)

    def test_numpy_arrays_without_partition_info(self, sample_numpy_data):
        """Test using numpy arrays without explicit partition info."""
        X, y = sample_numpy_data

        pipeline_steps = [
            StandardScaler(),
            Ridge(alpha=1.0)
        ]

        # Need to provide at least train partition to avoid empty validation set
        result = _run(
            pipeline=pipeline_steps,
            dataset=(X, y, {"train": 80}),
            name="no_partition"
        )

        _assert_held_out(result, X, y, 80)

    def test_dict_with_named_partitions(self, sample_numpy_data):
        """Test dict format with explicitly named partitions."""
        X, y = sample_numpy_data

        pipeline_steps = [
            StandardScaler(),
            Ridge(alpha=1.0)
        ]

        # Dict format with named partitions
        dataset_dict = {
            "train_x": X[:70],
            "train_y": y[:70],
            "val_x": X[70:85],
            "val_y": y[70:85],
            "test_x": X[85:],
            "test_y": y[85:]
        }

        result = _run(
            pipeline=pipeline_steps,
            dataset=dataset_dict,
            name="named_partitions"
        )

        validation = np.arange(70, 85)
        val_rows = result.predictions.filter_predictions(partition="val", load_arrays=True)
        measured = [row for row in val_rows if str(row["fold_id"]) == "0"]
        assert len(measured) == 1, "The explicit validation observations must be evaluated separately"
        row, = measured
        np.testing.assert_array_equal(row["sample_indices"], validation)
        np.testing.assert_array_equal(np.asarray(row["y_true"]).ravel(), y[validation])
        assert all(set(item["sample_indices"]) == set(validation) for item in val_rows)
        assert len(set(row["metadata"]["physical_sample_id"])) == len(validation)
        expected = _ridge_oracle(X, y, slice(70), validation)
        np.testing.assert_allclose(np.asarray(row["y_pred"]).ravel(), expected, rtol=0, atol=1e-6)
        _assert_held_out(result, X, y, 70, test_start=85)

    def test_cross_validation_with_numpy(self, sample_numpy_data):
        """Test cross-validation with numpy arrays."""
        X, y = sample_numpy_data

        pipeline_steps = [
            StandardScaler(),
            KFold(n_splits=3),
            Ridge(alpha=1.0)
        ]

        result = _run(
            pipeline=pipeline_steps,
            dataset=(X, y, {"train": 80}),
            name="cv_numpy"
        )

        with result:
            assert result.predictions.num_predictions >= 3
            for fold, (train, validation) in enumerate(KFold(n_splits=3).split(X[:80])):
                record, = result.predictions.filter_predictions(partition="val", fold_id=str(fold), load_arrays=True)
                np.testing.assert_array_equal(record["sample_indices"], validation)
                np.testing.assert_array_equal(np.asarray(record["y_true"]).ravel(), y[validation])
                expected = _ridge_oracle(X, y, train, validation)
                np.testing.assert_allclose(np.asarray(record["y_pred"]).ravel(), expected, rtol=0, atol=1e-6)

    def test_minimal_numpy_input(self, sample_numpy_data):
        """Test minimal input with just X and y."""
        X, y = sample_numpy_data

        pipeline = [Ridge(alpha=1.0)]

        result = _run(
            pipeline=pipeline,
            dataset=(X, y, {"train": 80}),
            name="minimal"
        )

        _assert_held_out(result, X, y, 80, scaled=False)

    def test_prediction_with_numpy_arrays(self, sample_numpy_data):
        """Test prediction using numpy arrays."""
        X, y = sample_numpy_data

        # Train model
        pipeline = [
            StandardScaler(),
            Ridge(alpha=1.0)
        ]

        # Provide partition info - without it, the system doesn't know how to split the data
        result = _run(
            pipeline=pipeline,
            dataset=(X[:80], y[:80], {"train": 70}),  # Use first 70 for train, rest for val/test
            name="train_for_predict", save_artifacts=True
        )

        with result:
            best_pred = result.predictions.get_best(ascending=True).copy()

        X_new = X[80:]
        expected = _ridge_oracle(X, y, slice(70), slice(80, None))
        raw = nirs4all.predict(best_pred, X_new, trust_host_state=True)
        assert len(raw) == len(X_new)
        np.testing.assert_allclose(np.asarray(raw.y_pred).ravel(), expected, rtol=0, atol=1e-6)

        ids = [f"fresh.{i}" for i in reversed(range(len(X_new)))]
        labelled = nirs4all.predict(
            best_pred, {"X": X_new[::-1], "sample_ids": ids}, trust_host_state=True,
        )
        assert labelled.sample_ids == ids
        np.testing.assert_allclose(np.asarray(labelled.y_pred).ravel(), expected[::-1], rtol=0, atol=1e-6)

    def test_mixed_input_formats(self, sample_numpy_data):
        """Test mixing different input formats."""
        X, y = sample_numpy_data

        # Pipeline as list
        pipeline = [StandardScaler(), Ridge(alpha=1.0)]

        # Dataset as dict
        dataset = {
            "train_x": X[:70],
            "train_y": y[:70],
            "test_x": X[70:],
            "test_y": y[70:]
        }

        result = _run(
            pipeline=pipeline,
            dataset=dataset,
            name="mixed_formats"
        )

        _assert_held_out(result, X, y, 70)

    def test_backward_compatibility(self, sample_numpy_data):
        """Test that traditional configs still work (backward compatibility)."""
        X, y = sample_numpy_data

        # Traditional approach should still work
        pipeline_config = PipelineConfigs(
            [StandardScaler(), Ridge(alpha=1.0)],
            name="backward_compat"
        )

        dataset_config = DatasetConfigs({
            "train_x": X[:80],
            "train_y": y[:80],
            "test_x": X[80:],
            "test_y": y[80:]
        })

        result = _run(pipeline_config, dataset_config)

        _assert_held_out(result, X, y, 80)

    def test_validation_of_inconsistent_shapes(self, sample_numpy_data, tmp_path, monkeypatch):
        """Refuse inconsistent feature/target rows at the input boundary."""
        from nirs4all_core import native_workspace

        X, y = sample_numpy_data
        project = tmp_path / "workspace"
        native_workspace(project, "create", project_id="bad-array-shapes")
        before = native_workspace(project, "list", read_only=True, verify_objects=True)

        def unexpected_fit(*args, **kwargs):
            pytest.fail("A malformed dataset must be refused before fitting")

        monkeypatch.setattr(Ridge, "fit", unexpected_fit)
        with pytest.raises(ValueError):
            nirs4all.run(
                [Ridge(alpha=1.0)], (X[:80], y[:60], {"train": 50}), name="bad_shapes",
                engine="dag-ml", workspace_path=project, save_artifacts=False,
                save_charts=False, verbose=0,
            )
        assert native_workspace(project, "list", read_only=True, verify_objects=True) == before
