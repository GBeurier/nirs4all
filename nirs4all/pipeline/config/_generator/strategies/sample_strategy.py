"""Sample strategy for statistical sampling.

This module handles _sample_ nodes that generate values using statistical
distributions - useful for random hyperparameter search.

Syntax:
    {"_sample_": {"distribution": "uniform", "from": 0, "to": 1, "num": 10}}
    {"_sample_": {"distribution": "log_uniform", "from": 0.001, "to": 1, "num": 10}}
    {"_sample_": {"distribution": "normal", "mean": 0, "std": 1, "num": 10}}
    {"_sample_": {"distribution": "choice", "values": [...], "num": 5}}

Examples:
    {"_sample_": {"distribution": "uniform", "from": 0.1, "to": 1.0, "num": 5}}
    -> [0.234, 0.567, 0.891, 0.123, 0.456]  (5 random uniform values)
"""

from collections.abc import Callable
from typing import Any

import numpy as np

from ..keywords import COUNT_KEYWORD, PURE_SAMPLE_KEYS, SAMPLE_KEYWORD
from .base import BuiltinStrategy, GeneratorNode
from .registry import register_strategy


@register_strategy
class SampleStrategy(BuiltinStrategy):
    """Strategy for handling _sample_ nodes.

    Generates values using statistical sampling from various distributions.
    Supports uniform, log-uniform, normal, and choice distributions.

    Supported distributions:
        - uniform: Uniform distribution between from and to
        - log_uniform: Log-uniform distribution (common for learning rates)
        - normal/gaussian: Normal distribution with mean and std
        - choice: Random selection from a list of values

    Attributes:
        keywords: {_sample_, count, seed}
        priority: 24 (between log_range and range)
    """

    keyword = SAMPLE_KEYWORD
    spec_type = dict
    keywords: frozenset[str] = PURE_SAMPLE_KEYS
    priority: int = 24

    SUPPORTED_DISTRIBUTIONS = {"uniform", "log_uniform", "normal", "gaussian", "choice"}

    @classmethod
    def handles(cls, node: GeneratorNode) -> bool:
        """Check if node is a pure sample node.

        Args:
            node: Dictionary node to check.

        Returns:
            True if node contains _sample_ and only sample-related keys.
        """
        if not isinstance(node, dict):
            return False
        return SAMPLE_KEYWORD in node and set(node.keys()).issubset(PURE_SAMPLE_KEYS)

    def _project(self, spec: dict[str, Any], child: Callable[[Any, bool], Any]) -> dict[str, Any]:
        """Keep choice values literal, including opaque Python objects."""
        mapped = {key: value.item() if isinstance(value, np.generic) else value for key, value in spec.items()}
        values = mapped.get("values")
        if mapped.get("distribution") == "choice" and isinstance(values, (list, tuple)):
            mapped["values"] = [child(value, False) for value in values]
        return mapped

    def validate(self, node: GeneratorNode) -> list[str]:
        """Validate sample node specification.

        Args:
            node: Sample node to validate.

        Returns:
            List of error messages. Empty if valid.
        """
        errors = []
        sample_spec = node.get(SAMPLE_KEYWORD)

        if sample_spec is None:
            errors.append("Missing _sample_ key")
            return errors

        if not isinstance(sample_spec, dict):
            errors.append(f"_sample_ must be a dict, got {type(sample_spec).__name__}")
            return errors

        distribution = sample_spec.get("distribution", "uniform")
        if distribution not in self.SUPPORTED_DISTRIBUTIONS:
            errors.append(
                f"Unknown distribution: {distribution}. "
                f"Supported: {self.SUPPORTED_DISTRIBUTIONS}"
            )

        # Validate distribution-specific parameters
        if distribution == "uniform":
            for key in ("from", "to"):
                if key in sample_spec and not isinstance(sample_spec[key], (int, float)):
                    errors.append(f"uniform '{key}' must be numeric")

        elif distribution == "log_uniform":
            for key in ("from", "to"):
                if key in sample_spec:
                    val = sample_spec[key]
                    if not isinstance(val, (int, float)):
                        errors.append(f"log_uniform '{key}' must be numeric")
                    elif val <= 0:
                        errors.append(f"log_uniform '{key}' must be positive")

        elif distribution in ("normal", "gaussian"):
            for key in ("mean", "std"):
                if key in sample_spec and not isinstance(sample_spec[key], (int, float)):
                    errors.append(f"normal '{key}' must be numeric")
            if "std" in sample_spec and sample_spec["std"] < 0:
                errors.append("normal 'std' must be non-negative")

        elif distribution == "choice":
            values = sample_spec.get("values")
            if values is not None and not isinstance(values, list):
                errors.append("choice 'values' must be a list")

        # Validate num
        num = sample_spec.get("num")
        if num is not None and (not isinstance(num, int) or num < 0):
            errors.append("num must be a non-negative integer")

        # Validate count
        count = node.get(COUNT_KEYWORD)
        if count is not None and not isinstance(count, int):
            errors.append(f"count must be an integer, got {type(count).__name__}")

        return errors
