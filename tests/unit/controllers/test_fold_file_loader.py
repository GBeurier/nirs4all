"""Fold files of a recipe, and the folds of a dataset configuration."""

from unittest.mock import MagicMock

import pytest
from sklearn.model_selection import KFold

from nirs4all.controllers.splitters.fold_file_loader import is_fold_file
from nirs4all.controllers.splitters.split import CrossValidatorController
from nirs4all.data.dataset import SpectroDataset
from nirs4all.pipeline.config.context import ExecutionContext
from nirs4all.pipeline.steps.parser import StepParser
from nirs4all.pipeline.steps.router import ControllerRouter
from tests._legacy_splitters import legacy_splitter


@pytest.mark.parametrize("split, expected", [
    ("path/to/folds.csv", True),
    ("folds.JSON", True),
    ("folds.yaml", True),
    ("sklearn.model_selection.KFold", False),
    ("file.unknown", False),
    (KFold(n_splits=5), False),
])
def test_a_fold_file_is_told_from_a_splitter(split, expected):
    assert is_fold_file(split) is expected


@pytest.mark.parametrize("operator", [KFold(n_splits=2), "missing.csv"])
@pytest.mark.parametrize("mode", ["train", "predict", "explain"])
def test_split_steps_refuse_local_execution(operator, mode):
    step = {"split": operator}
    parsed = StepParser().parse(step)
    controller = ControllerRouter().route(parsed, step)
    assert type(controller) is CrossValidatorController
    witness = legacy_splitter(CrossValidatorController)
    assert witness is not CrossValidatorController and issubclass(witness, CrossValidatorController)
    assert legacy_splitter(witness) is witness

    dataset = SpectroDataset("test_dataset")
    with pytest.raises(NotImplementedError, match=r"nirs4all\.run.*dag-ml"):
        controller.execute(parsed, dataset, ExecutionContext(), MagicMock(), mode=mode)
    assert dataset.num_folds == 0


class TestFoldConfigSchema:
    """Tests for FoldConfig schema."""

    def test_inline_fold_definition(self):
        """Test creating FoldConfig with inline fold definitions."""
        from nirs4all.data.schema.config import FoldConfig, FoldDefinition

        config = FoldConfig(
            folds=[
                FoldDefinition(train=[0, 1, 2], val=[3, 4, 5]),
                FoldDefinition(train=[3, 4, 5], val=[0, 1, 2])
            ]
        )

        fold_list = config.to_fold_list()
        assert fold_list is not None
        assert len(fold_list) == 2
        assert fold_list[0] == ([0, 1, 2], [3, 4, 5])

    def test_file_reference(self):
        """Test creating FoldConfig with file reference."""
        from nirs4all.data.schema.config import FoldConfig

        config = FoldConfig(file="path/to/folds.csv")

        assert config.file == "path/to/folds.csv"
        assert config.to_fold_list() is None  # No inline folds

    def test_column_reference(self):
        """Test creating FoldConfig with column reference."""
        from nirs4all.data.schema.config import FoldConfig

        config = FoldConfig(column="cv_fold")

        assert config.column == "cv_fold"
        assert config.to_fold_list() is None

    def test_multiple_sources_error(self):
        """Test that specifying multiple sources raises error."""
        from nirs4all.data.schema.config import FoldConfig, FoldDefinition

        with pytest.raises(ValueError, match="Multiple fold sources"):
            FoldConfig(
                folds=[FoldDefinition(train=[0, 1], val=[2, 3])],
                file="folds.csv"
            )
