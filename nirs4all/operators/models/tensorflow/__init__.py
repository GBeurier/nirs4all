"""TensorFlow model operators.

This module provides TensorFlow/Keras neural network models for use in nirs4all pipelines.
"""

from nirs4all.utils.backend import load_tensorflow

load_tensorflow()

from .generic import *  # noqa: E402
from .nicon import *  # noqa: E402

__all__ = [
    # Exports from nicon and generic will be added here
]
