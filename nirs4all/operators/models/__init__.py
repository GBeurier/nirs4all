"""The models of nirs4all: stacks, residual models, models on several sources, and networks for spectra.

The networks are in `models.pytorch`, `models.tensorflow` and `models.jax`, which load their library.
"""

from .meta import BranchScope, MetaModel, StackingConfig, TestAggregation
from .multimodal import MultimodalClassifier, MultimodalRegressor, TensorPCA
from .residual import ResidualModel
from .selection import AllPreviousModelsSelector, DiversitySelector, ExplicitModelSelector, SourceModelSelector, TopKByMetricSelector
from .sklearn import (
    FCKPLS,
    OKLMPLS,
    FractionalConvFeaturizer,
    IdentityFeaturizer,
    PolynomialFeaturizer,
    RBFFeaturizer,
    TabPFNNIRSRegressor,
)

__all__ = [
    "FCKPLS",
    "OKLMPLS",
    "AllPreviousModelsSelector",
    "BranchScope",
    "DiversitySelector",
    "ExplicitModelSelector",
    "FractionalConvFeaturizer",
    "IdentityFeaturizer",
    "MetaModel",
    "MultimodalClassifier",
    "MultimodalRegressor",
    "PolynomialFeaturizer",
    "RBFFeaturizer",
    "ResidualModel",
    "SourceModelSelector",
    "StackingConfig",
    "TabPFNNIRSRegressor",
    "TensorPCA",
    "TestAggregation",
    "TopKByMetricSelector",
]
