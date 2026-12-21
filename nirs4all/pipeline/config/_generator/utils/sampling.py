"""Sampling utilities for generator module.

This module provides deterministic sampling functions with seed support
for reproducible pipeline generation.
"""

import random
from math import isfinite
from numbers import Real
from operator import index
from typing import TypeVar

import dag_ml

T = TypeVar('T')

def sample_with_seed(
    population: list[T],
    k: int,
    seed: int | None = None,
    weights: list[float] | None = None
) -> list[T]:
    """Sample k items from population with optional seed for reproducibility.

    Unweighted draws use Python's `random.sample`. Weighted draws use the
    ordered DAG-ML profile to select occurrences without replacement, with
    uniform draws once no positive weights remain. An active weighted draw
    requires a built-in int with magnitude at most 2**64 - 1 or None.
    Boolean, float and string seeds are refused for weighted draws.

    Args:
        population: List of items to sample from.
        k: Number of items to sample.
        seed: Optional random seed for reproducibility. None uses fresh entropy.
        weights: Optional list of weights for weighted random selection.
            Must have the same length as population. If None, uniform
            sampling is used.

    Returns:
        List of k sampled items from population.

    Raises:
        ValueError: If weights length does not match, or an active weighted
            draw has an unsupported seed or invalid weights.

    Examples:
        >>> sample_with_seed(["A", "B", "C", "D"], 2, seed=42)
        ['A', 'D']
        >>> sample_with_seed(["A", "B", "C"], 2, seed=42)
        ['C', 'A']
        >>> sample_with_seed(["A", "B", "C"], 5, seed=42)  # k > len(population)
        ['C', 'A', 'B']
    """
    if not population:
        return []

    # Cap k at population size to avoid errors
    k = min(k, len(population))

    if k <= 0:
        return []

    if weights is None:
        return random.Random(seed).sample(population, k)
    if len(weights) != len(population):
        raise ValueError(
            f"Weights length ({len(weights)}) must match "
            f"population length ({len(population)})"
        )
    if k == len(population):
        return list(population)
    if any(isinstance(weight, bool) or not isinstance(weight, Real) for weight in weights):
        raise ValueError("Weights must be numeric")
    try:
        numeric_weights = [float(weight) for weight in weights]
    except OverflowError as error:
        raise ValueError("Weights must be finite") from error
    if not all(map(isfinite, numeric_weights)):
        raise ValueError("Weights must be finite")

    plan = dag_ml.OrderedTemplate(
        {"_or_": list(range(len(population))), "count": index(k), "_weights_": numeric_weights},
        profile="ordered-python-v1",
        seed=seed,
    )
    return [population[variant["value"]] for variant in plan.page()["variants"]]


def shuffle_with_seed(items: list[T], seed: int | None = None) -> list[T]:
    """Shuffle a list with optional seed for reproducibility.

    Args:
        items: List of items to shuffle.
        seed: Optional random seed for reproducibility.

    Returns:
        A new shuffled list (original is not modified).

    Examples:
        >>> shuffle_with_seed([1, 2, 3, 4, 5], seed=42)
        [4, 5, 2, 1, 3]  # Deterministic result with seed=42
    """
    result = list(items)
    if seed is not None:
        rng = random.Random(seed)
        rng.shuffle(result)
    else:
        random.shuffle(result)
    return result

def random_choice_with_seed(
    population: list[T],
    seed: int | None = None,
    weights: list[float] | None = None
) -> T:
    """Choose a single random item from population.

    Args:
        population: List of items to choose from.
        seed: Optional random seed for reproducibility.
        weights: Optional list of weights for weighted selection.

    Returns:
        A single randomly selected item.

    Raises:
        IndexError: If population is empty.
        ValueError: If weights length doesn't match population length.

    Examples:
        >>> random_choice_with_seed(["A", "B", "C"], seed=42)
        'C'  # Deterministic with seed
    """
    if not population:
        raise IndexError("Cannot choose from an empty population")

    rng = random.Random(seed) if seed is not None else random

    if weights is not None:
        if len(weights) != len(population):
            raise ValueError(
                f"Weights length ({len(weights)}) must match "
                f"population length ({len(population)})"
            )
        return rng.choices(population, weights=weights, k=1)[0]
    else:
        return rng.choice(population)
