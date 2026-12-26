"""Public preprocessing and PCA geometry on aligned calibration spectra."""

from pathlib import Path

import numpy as np
import pytest
from n4m import roles
from n4m.roles import FirstDerivative, Gaussian, Haar, SecondDerivative
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

import nirs4all
from nirs4all.data import DatasetConfigs
from nirs4all.visualization.analysis import PreprocPCAEvaluator
from tests.fixtures.data_generators import TestDataManager as DataManager


class TestPCAAnalysisIntegration:
    """Exercise the standalone PCA analyzer with materialized preprocessing."""

    @pytest.fixture
    def test_data_manager(self):
        manager = DataManager()
        manager.create_regression_dataset("regression", n_train=48, n_val=16)
        manager.create_classification_dataset("classification", n_train=54, n_val=18)
        yield manager
        manager.cleanup()


