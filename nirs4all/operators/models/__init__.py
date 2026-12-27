"""The models of nirs4all: stacks, residual models, models on several sources, and networks for spectra.

The networks are in `models.pytorch`, `models.tensorflow` and `models.jax`, which load their library.
"""

from .meta import BranchScope, MetaModel, StackingConfig, TestAggregation
from .multimodal import MultimodalClassifier, MultimodalRegressor, TensorPCA
from .residual import ResidualModel
from .selection import AllPreviousModelsSelector, DiversitySelector, ExplicitModelSelector, SourceModelSelector, TopKByMetricSelector
from .sklearn import TabPFNNIRSRegressor

__all__ = [
    "AllPreviousModelsSelector",
    "BranchScope",
    "DiversitySelector",
    "ExplicitModelSelector",
    "MetaModel",
    "MultimodalClassifier",
    "MultimodalRegressor",
    "ResidualModel",
    "SourceModelSelector",
    "StackingConfig",
    "TabPFNNIRSRegressor",
    "TensorPCA",
    "TestAggregation",
    "TopKByMetricSelector",
]
