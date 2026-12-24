"""
Models module for presets.

This module contains model definitions and references organized by framework.
TensorFlow and PyTorch models are loaded lazily to avoid importing heavy
frameworks at package load time.
"""
import sys
from typing import TYPE_CHECKING

from .._removed_names import missing_name
from .base import BaseModelOperator

# TensorFlow models are loaded lazily to avoid importing TensorFlow at startup
# Use: from nirs4all.operators.models.tensorflow import nicon, generic
# Or access via __getattr__ below
# Import meta-model stacking
from .meta import BranchScope, CoverageStrategy, MetaModel, StackingConfig, StackingLevel, TestAggregation
from .multimodal import MultimodalClassifier, MultimodalRegressor, TensorPCA
from .residual import ResidualModel
from .selection import (
    AllPreviousModelsSelector,
    DiversitySelector,
    ExplicitModelSelector,
    ModelCandidate,
    SelectorFactory,
    SourceModelSelector,
    TopKByMetricSelector,
)

# Import sklearn models (lightweight, always available)
from .sklearn.fckpls import FCKPLS, FractionalConvFeaturizer
from .sklearn.oklmpls import OKLMPLS, IdentityFeaturizer, PolynomialFeaturizer, RBFFeaturizer
from .sklearn.tabpfn_nirs import TabPFNNIRSRegressor

# Lazy loading for TensorFlow models
_tensorflow_exports = None

def _get_tensorflow_exports():
    """Lazily load TensorFlow model exports."""
    global _tensorflow_exports
    if _tensorflow_exports is None:
        from nirs4all.utils.backend import is_available
        if is_available('tensorflow'):
            from .tensorflow import generic, nicon
            _tensorflow_exports = {}
            # Collect all exported names from tensorflow modules
            for mod in [nicon, generic]:
                for name in getattr(mod, '__all__', []):
                    _tensorflow_exports[name] = getattr(mod, name)
        else:
            _tensorflow_exports = {}
    return _tensorflow_exports

def __getattr__(name):
    """Lazy attribute access for TensorFlow models."""
    tf_exports = _get_tensorflow_exports()
    if name in tf_exports:
        return tf_exports[name]
    return missing_name(__name__, stacklevel=3)(name)

__all__ = [
    "BaseModelOperator",
    "MultimodalClassifier",
    "MultimodalRegressor",
    "TensorPCA",
    "OKLMPLS",
    "IdentityFeaturizer",
    "PolynomialFeaturizer",
    "RBFFeaturizer",
    "FCKPLS",
    "FractionalConvFeaturizer",
    # TabPFN NIRS-tuned regressor (fixed AGG preprocessing, no HPO)
    "TabPFNNIRSRegressor",
    # Meta-model stacking
    "MetaModel",
    "ResidualModel",
    "StackingConfig",
    "CoverageStrategy",
    "TestAggregation",
    "BranchScope",
    "StackingLevel",
    # Source model selection
    "SourceModelSelector",
    "AllPreviousModelsSelector",
    "ExplicitModelSelector",
    "TopKByMetricSelector",
    "DiversitySelector",
    "SelectorFactory",
    "ModelCandidate",
]
