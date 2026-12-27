"""Stacks in a run: the scores of their rows, the saved file, and the refusal of an unknown model."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler

import nirs4all
from nirs4all.data.config import DatasetConfigs
from nirs4all.operators.models import MetaModel

# =============================================================================
# Helper Functions
# =============================================================================

def filter_by_model_name(predictions, name_contains: str) -> list[dict[str, Any]]:
    """Filter predictions by model name containing a substring."""
    all_preds = predictions.filter_predictions()
    return [p for p in all_preds if name_contains in p.get('model_name', '')]

def _copy_reduced_regression_dataset(source: Path, target: Path) -> None:
    """Create a lightweight copy of regression sample data for smoke integration tests."""
    target.mkdir(parents=True, exist_ok=True)

    max_features = 320
    train_rows = 64
    val_rows = 24

    # These legacy sample files are header-less CSVs.
    xcal = pd.read_csv(source / "Xcal.csv.gz", sep=";", header=None)
    ycal = pd.read_csv(source / "Ycal.csv.gz", sep=";", header=None)
    xval = pd.read_csv(source / "Xval.csv.gz", sep=";", header=None)
    yval = pd.read_csv(source / "Yval.csv.gz", sep=";", header=None)

    xcal = xcal.iloc[:train_rows, :max_features]
    xval = xval.iloc[:val_rows, :max_features]
    ycal = ycal.iloc[:train_rows]
    yval = yval.iloc[:val_rows]

    xcal.to_csv(target / "Xcal.csv.gz", sep=";", index=False, header=False, compression="gzip")
    ycal.to_csv(target / "Ycal.csv.gz", sep=";", index=False, header=False, compression="gzip")
    xval.to_csv(target / "Xval.csv.gz", sep=";", index=False, header=False, compression="gzip")
    yval.to_csv(target / "Yval.csv.gz", sep=";", index=False, header=False, compression="gzip")

# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture(scope="session")
def sample_data_path(tmp_path_factory):
    """Reduced regression sample data path for faster smoke integration coverage."""
    source = Path("examples/sample_data/regression")
    if not source.exists():
        pytest.skip("Sample data not available")

    reduced_path = tmp_path_factory.mktemp("stacking_regression") / "regression_small"
    _copy_reduced_regression_dataset(source, reduced_path)
    return str(reduced_path)

@pytest.fixture
def temp_workspace(tmp_path):
    """Create a temporary workspace directory."""
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True)
    return str(workspace)

@pytest.fixture
def regression_dataset(sample_data_path):
    """Load regression dataset."""
    return DatasetConfigs(sample_data_path)

# =============================================================================
# Basic Stacking Pipeline Tests
# =============================================================================

class TestBasicStackingPipeline:
    """Test basic stacking pipeline end-to-end."""

    def test_stacking_validates_metrics(self, regression_dataset, temp_workspace):
        """The score of a stack is the error of its validation rows."""
        pipeline = [
            MinMaxScaler(),
            KFold(n_splits=2, shuffle=True, random_state=42),
            PLSRegression(n_components=3),
            RandomForestRegressor(n_estimators=4, random_state=42),
            {"model": MetaModel(model=Ridge(alpha=1.0))},
        ]

        result = nirs4all.run(pipeline, regression_dataset, workspace_path=temp_workspace, verbose=0)

        # The models that a stack reads are not ranked beside it.
        top, = result.top(n=5)
        assert top["model_name"].startswith("MetaModel")
        rows = [p for p in filter_by_model_name(result.predictions, "MetaModel") if (p["partition"], p["fold_id"]) == ("val", "avg")]
        error = np.sqrt(np.mean((np.ravel(rows[0]["y_true"]) - np.ravel(rows[0]["y_pred"])) ** 2))
        assert top["val_score"] == pytest.approx(error, rel=1e-9)

# =============================================================================
# Branching Integration Tests
# =============================================================================

# =============================================================================
# Sample Partitioner / Excluder Tests
# =============================================================================

# =============================================================================
# Classification Stacking Tests
# =============================================================================

# =============================================================================
# Mixed Framework Tests
# =============================================================================

# =============================================================================
# Roundtrip / Persistence Tests
# =============================================================================

class TestStackingRoundtrip:
    """Test save/reload/predict consistency for meta-models."""

    def test_save_reload_predict_consistency(self, regression_dataset, temp_workspace):
        """Test that reloaded meta-model produces consistent predictions."""
        pipeline = [
            MinMaxScaler(),
            KFold(n_splits=2, shuffle=True, random_state=42),
            PLSRegression(n_components=5),
            {"model": MetaModel(model=Ridge(alpha=1.0))},
        ]

        # First run - training
        result = nirs4all.run(pipeline, regression_dataset, workspace_path=temp_workspace, verbose=0)

        original_test_preds = [p for p in filter_by_model_name(result.predictions, "MetaModel")
                               if p.get('partition') == 'test' and p['fold_id'] == 'final']

        assert len(original_test_preds) > 0

        # Store original predictions for comparison
        original_y_pred = original_test_preds[0].get('y_pred')
        best_prediction = original_test_preds[0]

        # Second run - load and predict using the prediction entry
        new_y_pred = nirs4all.predict(best_prediction, regression_dataset).y_pred

        if original_y_pred is not None and new_y_pred is not None:
            # Predictions should be very close (may have floating point diff)
            np.testing.assert_allclose(original_y_pred, new_y_pred[best_prediction["sample_indices"]], rtol=1e-5, atol=1e-8)

# =============================================================================
# Edge Cases
# =============================================================================

class TestStackingEdgeCases:
    """Test edge cases for stacking pipelines."""

    def test_stacking_without_a_splitter_learns_from_two_folds(self, regression_dataset, temp_workspace):
        """The final model of a stack never reads the predictions of a model for its own training rows."""
        pipeline = [MinMaxScaler(), PLSRegression(n_components=5), {"model": MetaModel(model=Ridge(alpha=1.0))}]
        result = nirs4all.run(pipeline, regression_dataset, workspace_path=temp_workspace, verbose=0)
        folds = [p["fold_id"] for p in filter_by_model_name(result.predictions, "MetaModel") if p["partition"] == "val"]
        assert {"fold0", "fold1", "avg"} <= set(folds) and "fold2" not in folds
        assert any("fold" in notice for notice in result.notices)

    def test_stacking_nonexistent_source_model(self, regression_dataset, temp_workspace):
        """Test error handling for nonexistent source model."""
        pipeline = [
            MinMaxScaler(),
            KFold(n_splits=2, shuffle=True, random_state=42),
            PLSRegression(n_components=5),
            {"model": MetaModel(
                model=Ridge(),
                source_models=["NonExistentModel"],  # This doesn't exist
            )},
        ]


        with pytest.raises(ValueError, match='"NonExistentModel" is no model before this merge'):
            nirs4all.run(pipeline, regression_dataset, workspace_path=temp_workspace, verbose=0)

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
