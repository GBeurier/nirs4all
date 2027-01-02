"""
Integration tests for sample augmentation (Q12 example).

Tests standard and balanced augmentation with leak prevention in CV.
Based on Q12_sample_augmentation.py example.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from n4m import roles
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

import nirs4all
from nirs4all.data import DatasetConfigs
from tests._core_reads import lines
from tests.fixtures.data_generators import TestDataManager


class TestSampleAugmentationIntegration:
    """Integration tests for sample augmentation functionality."""

    @pytest.fixture
    def test_data_manager(self):
        """Create test data manager with regression dataset including Sample_ID."""
        manager = TestDataManager()
        manager.create_regression_dataset("regression")

        # Add Sample_ID as metadata (not in X)
        temp_dir = manager.get_temp_directory()
        data_dir = temp_dir / "regression"

        # Load X to get sample count
        X_cal = pd.read_csv(data_dir / "Xcal.csv.gz", sep=';')  # Auto-detect headers
        n_samples = len(X_cal)
        sample_ids = [f"Sample_{i//2:03d}" for i in range(n_samples)]  # 2 measurements per sample

        # Create metadata file
        M_cal = pd.DataFrame({'Sample_ID': sample_ids})
        M_cal.to_csv(data_dir / "Mcal.csv.gz", sep=';', index=False, header=True)

        yield manager
        manager.cleanup()

    def test_standard_augmentation(self, test_data_manager):
        """A chart shows the rows of the dataset, so it stands before the copies."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "regression")

        pipeline = [
            "fold_chart",
            {
                "sample_augmentation": {
                    "transformers": [roles.RotateTranslate(p_range=2, y_factor=3)],
                    "count": 2,
                    "selection": "random",
                    "random_state": 42
                }
            },
            {"split": GroupKFold(n_splits=2), "group_by": "Sample_ID"},
            {"model": Ridge()},
        ]

        pipeline_config = pipeline
        dataset_config = DatasetConfigs(dataset_folder)

        result = nirs4all.run(pipeline_config, dataset_config, verbose=0)

        assert len(result.models) > 0
        later = nirs4all.run([*pipeline[1:2], "fold_chart", *pipeline[2:]], dataset_config, verbose=0)
        assert later.best.score("test.rmse") == result.best.score("test.rmse")

    def test_augmentation_leak_prevention(self, test_data_manager, monkeypatch):
        """Test that augmentation doesn't leak into validation folds."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "regression")

        pipeline = [
            {
                "sample_augmentation": {
                    "transformers": [roles.RotateTranslate()],
                    "count": 3,
                    "random_state": 42,
                }
            },
            {"split": GroupKFold(n_splits=2), "group_by": "Sample_ID"},
            Ridge(),
        ]

        # Each original has a distinct target, inherited by all three children.
        # Observe the actual fit inputs, including rows omitted from OOF scores.
        dataset = DatasetConfigs(dataset_folder).get_dataset_at(0)
        targets = np.asarray(dataset.y({"partition": "train"})).ravel()
        assert len(np.unique(targets)) == len(targets)
        groups = pd.read_csv(Path(dataset_folder) / "Mcal.csv.gz", sep=";")["Sample_ID"].to_numpy()
        assert len(np.unique(groups)) < len(groups) == len(targets)
        fitted = []
        fit = Ridge.fit

        def capture_fit(model, X, y, **kwargs):
            fitted.append(sorted(np.ravel(y)))
            return fit(model, X, y, **kwargs)

        monkeypatch.setattr(Ridge, "fit", capture_fit)
        expected = [sorted(np.repeat(targets, 4))]  # Full refit.
        with nirs4all.run(pipeline, dataset_folder, save_artifacts=False, verbose=0) as result:
            rows = lines(result, partition="cv")
            for fold, (train, valid) in enumerate(GroupKFold(2).split(targets, groups=groups)):
                row, = [r for r in rows if str(r["fold"]) == f"fold{fold}"]
                indices = np.asarray(row["positions"])
                np.testing.assert_array_equal(np.sort(indices), valid)
                np.testing.assert_array_equal(np.ravel(row["measured"]), targets[indices])
                expected.append(sorted(np.repeat(targets[train], 4)))
        assert sorted(fitted) == sorted(expected)
