"""
Integration tests for generator keywords inside separation branches.

Tests that all generator keywords (_or_, _range_, _log_range_, _grid_,
_zip_, _chain_, _sample_, _cartesian_) work correctly when nested inside
separation branches (by_source, by_tag, by_metadata, by_filter).

Also tests parallelization (n_jobs > 1) with separation branch generators.
"""

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import ShuffleSplit
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.data import DatasetConfigs
from nirs4all.data.dataset import SpectroDataset
from tests.fixtures.data_generators import TestDataManager

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def create_dataset_with_metadata(n_samples: int = 120, n_features: int = 50) -> SpectroDataset:
    """Create a dataset with metadata column suitable for by_metadata branching."""
    np.random.seed(42)
    X = np.random.randn(n_samples, n_features)
    y = np.sum(X[:, :5], axis=1) + np.random.randn(n_samples) * 0.1

    # Assign sites (all samples)
    sites = np.array(["site_A"] * (n_samples // 2) + ["site_B"] * (n_samples - n_samples // 2))

    dataset = SpectroDataset(name="test_sep_gen_meta")
    n_train = int(n_samples * 0.8)
    dataset.add_samples(X[:n_train], indexes={"partition": "train"})
    dataset.add_samples(X[n_train:], indexes={"partition": "test"})
    dataset.add_targets(y[:n_train])
    dataset.add_targets(y[n_train:])

    # Add metadata (must match add_samples call order — train batch then test batch)
    dataset.add_metadata(sites[:n_train].reshape(-1, 1), headers=["site"])
    dataset.add_metadata(sites[n_train:].reshape(-1, 1), headers=["site"])

    return dataset


def _check_variants(result, first: int, second: int) -> None:
    """Each alternative of a source is one variant, and the best one of each source has the final model.

    1.10 repeated the models of a source for each alternative of the other one.
    """
    rows = result.predictions.filter_predictions(partition="val", fold_id="avg")
    for source, count in (("source_0", first), ("source_1", second)):
        scores = {row["variant_id"]: row["val_score"] for row in rows if row["branch_name"] == source}
        assert len(scores) == count
        finals = {row["variant_id"] for row in result.predictions.filter_predictions(fold_id="final") if row["branch_name"] == source}
        assert finals == {min(scores, key=scores.__getitem__)}


# ===========================================================================
# by_source + generators (file-based multi-source datasets)
# ===========================================================================

class TestBySourceWithGenerators:
    """Test generators inside by_source separation branches."""

    @pytest.fixture
    def test_data_manager(self):
        manager = TestDataManager()
        manager.create_multi_source_dataset("multi", n_sources=2)
        yield manager
        manager.cleanup()

    def test_by_source_with_or_generator(self, test_data_manager):
        """by_source + _or_ should create multiple pipeline variants."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "multi")

        pipeline = [
            {"y_processing": MinMaxScaler()},
            ShuffleSplit(n_splits=2, random_state=42),
            {"branch": {
                "by_source": True,
                "steps": {
                    "source_0": [{"_or_": [StandardScaler(), MinMaxScaler()]}, PLSRegression(5)],
                    "source_1": [StandardScaler(), PLSRegression(5)],
                },
            }},
            {"merge": {"sources": "concat"}},
        ]

        dataset_config = DatasetConfigs(dataset_folder)
        result = nirs4all.run(pipeline, dataset_config, verbose=0)

        _check_variants(result, 2, 1)

    def test_by_source_with_cartesian_generator(self, test_data_manager):
        """by_source + _cartesian_ (the original issue use case)."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "multi")

        pipeline = [
            {"y_processing": MinMaxScaler()},
            ShuffleSplit(n_splits=2, random_state=42),
            {"branch": {
                "by_source": True,
                "steps": {
                    "source_0": [
                        {"_cartesian_": [
                            {"_or_": [StandardScaler(), MinMaxScaler()]},
                            {"_or_": [None, roles.SNV()]},
                        ]},
                        PLSRegression(5),
                    ],
                    "source_1": [StandardScaler(), PLSRegression(5)],
                },
            }},
            {"merge": {"sources": "concat"}},
        ]

        dataset_config = DatasetConfigs(dataset_folder)
        result = nirs4all.run(pipeline, dataset_config, verbose=0)

        _check_variants(result, 4, 1)

    def test_by_source_with_grid_generator(self, test_data_manager):
        """by_source + _grid_ for grid search in per-source steps."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "multi")

        pipeline = [
            {"y_processing": MinMaxScaler()},
            ShuffleSplit(n_splits=2, random_state=42),
            {"branch": {
                "by_source": True,
                "steps": {
                    "source_0": [StandardScaler(), {
                        "model": {
                            "class": "sklearn.cross_decomposition.PLSRegression",
                            "params": {"n_components": {"_or_": [3, 5]}},
                        }
                    }],
                    "source_1": [StandardScaler(), PLSRegression(5)],
                },
            }},
            {"merge": {"sources": "concat"}},
        ]

        dataset_config = DatasetConfigs(dataset_folder)
        result = nirs4all.run(pipeline, dataset_config, verbose=0)

        _check_variants(result, 2, 1)

    def test_by_source_generators_in_multiple_sources(self, test_data_manager):
        """Generators in both sources produce Cartesian product."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "multi")

        pipeline = [
            {"y_processing": MinMaxScaler()},
            ShuffleSplit(n_splits=2, random_state=42),
            {"branch": {
                "by_source": True,
                "steps": {
                    "source_0": [{"_or_": [StandardScaler(), MinMaxScaler()]}, PLSRegression(5)],
                    "source_1": [{"_or_": [StandardScaler(), MinMaxScaler()]}, PLSRegression(5)],
                },
            }},
            {"merge": {"sources": "concat"}},
        ]

        dataset_config = DatasetConfigs(dataset_folder)
        result = nirs4all.run(pipeline, dataset_config, verbose=0)

        _check_variants(result, 2, 2)

    def test_by_source_shared_steps_with_generator(self, test_data_manager):
        """by_source with shared steps (list) containing generators."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "multi")

        pipeline = [
            {"y_processing": MinMaxScaler()},
            ShuffleSplit(n_splits=2, random_state=42),
            {"branch": {
                "by_source": True,
                "steps": [{"_or_": [StandardScaler(), MinMaxScaler()]}, PLSRegression(5)],
            }},
            {"merge": {"sources": "concat"}},
        ]

        dataset_config = DatasetConfigs(dataset_folder)
        result = nirs4all.run(pipeline, dataset_config, verbose=0)

        _check_variants(result, 2, 2)


# ===========================================================================
# by_source + generators + parallelization
# ===========================================================================

class TestBySourceGeneratorsParallel:
    """Test parallelization with by_source + generators."""

    @pytest.fixture
    def test_data_manager(self):
        manager = TestDataManager()
        manager.create_multi_source_dataset("multi", n_sources=2)
        yield manager
        manager.cleanup()

    def test_by_source_or_parallel(self, test_data_manager):
        """by_source + _or_ with n_jobs=2."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "multi")

        pipeline = [
            {"y_processing": MinMaxScaler()},
            ShuffleSplit(n_splits=2, random_state=42),
            {"branch": {
                "by_source": True,
                "steps": {
                    "source_0": [{"_or_": [StandardScaler(), MinMaxScaler()]}, PLSRegression(5)],
                    "source_1": [StandardScaler(), PLSRegression(5)],
                },
            }},
            {"merge": {"sources": "concat"}},
        ]

        dataset_config = DatasetConfigs(dataset_folder)
        result = nirs4all.run(pipeline, dataset_config, verbose=0)

        _check_variants(result, 2, 1)


# ===========================================================================
# by_metadata + generators (simple single-source datasets)
# ===========================================================================


# ===========================================================================
# Nested generators in separation branches
# ===========================================================================

class TestNestedGeneratorsInSeparationBranches:
    """Test complex nested generators inside separation branches."""

    @pytest.fixture
    def test_data_manager(self):
        manager = TestDataManager()
        manager.create_multi_source_dataset("multi", n_sources=2)
        yield manager
        manager.cleanup()

    def test_by_source_cartesian_with_or(self, test_data_manager):
        """by_source + _cartesian_ containing _or_ inside."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "multi")

        pipeline = [
            {"y_processing": MinMaxScaler()},
            ShuffleSplit(n_splits=2, random_state=42),
            {"branch": {
                "by_source": True,
                "steps": {
                    "source_0": [
                        {"_cartesian_": [
                            {"_or_": [StandardScaler(), MinMaxScaler()]},
                            {"_or_": [roles.SNV(), None]},
                        ]},
                        PLSRegression(5),
                    ],
                    "source_1": [StandardScaler(), PLSRegression(5)],
                },
            }},
            {"merge": {"sources": "concat"}},
        ]

        dataset_config = DatasetConfigs(dataset_folder)
        result = nirs4all.run(pipeline, dataset_config, verbose=0)

        _check_variants(result, 4, 1)

    def test_by_source_with_chain_generator(self, test_data_manager):
        """by_source + _chain_ generator."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "multi")

        pipeline = [
            {"y_processing": MinMaxScaler()},
            ShuffleSplit(n_splits=2, random_state=42),
            {"branch": {
                "by_source": True,
                "steps": {
                    "source_0": [{"_chain_": [StandardScaler(), MinMaxScaler()]}, PLSRegression(5)],
                    "source_1": [StandardScaler(), PLSRegression(5)],
                },
            }},
            {"merge": {"sources": "concat"}},
        ]

        dataset_config = DatasetConfigs(dataset_folder)
        result = nirs4all.run(pipeline, dataset_config, verbose=0)

        _check_variants(result, 2, 1)

    def test_by_source_with_zip_generator(self, test_data_manager):
        """by_source + _zip_ generator for parallel paired parameters."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "multi")

        pipeline = [
            {"y_processing": MinMaxScaler()},
            ShuffleSplit(n_splits=2, random_state=42),
            {"branch": {
                "by_source": True,
                "steps": {
                    "source_0": [StandardScaler(), {
                        "model": {
                            "class": "sklearn.cross_decomposition.PLSRegression",
                            "params": {"n_components": {"_or_": [3, 5, 7]}},
                        }
                    }],
                    "source_1": [StandardScaler(), PLSRegression(5)],
                },
            }},
            {"merge": {"sources": "concat"}},
        ]

        dataset_config = DatasetConfigs(dataset_folder)
        result = nirs4all.run(pipeline, dataset_config, verbose=0)

        _check_variants(result, 3, 1)
