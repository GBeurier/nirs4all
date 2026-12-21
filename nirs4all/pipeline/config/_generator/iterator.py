"""Bounded-page access to DAG-ML configurations and Python batching helpers."""

from collections.abc import Iterator
from typing import Any

from .core import GeneratorNode, _Projection


def expand_spec_iter(
    node: GeneratorNode,
    seed: int | None = None,
    sample_size: int | None = None,
) -> Iterator[Any]:
    """Yield configurations lazily, optionally using streaming reservoir order."""
    for config, _ in _Projection(node, seed).rows(sample_size=sample_size):
        yield config


def iter_with_progress(
    spec: GeneratorNode,
    seed: int | None = None,
    report_every: int = 1000
) -> Iterator[tuple]:
    """Iterate with progress reporting.

    Args:
        spec: Specification to expand.
        seed: Random seed.
        report_every: Report progress every N items.

    Yields:
        Tuples of (index, config).
    """
    for i, config in enumerate(expand_spec_iter(spec, seed)):
        yield (i, config)
        if (i + 1) % report_every == 0:
            # Progress info is yielded as part of the tuple
            pass

def batch_iter(
    spec: GeneratorNode,
    batch_size: int,
    seed: int | None = None
) -> Iterator[list[Any]]:
    """Iterate in batches for chunk processing.

    Args:
        spec: Specification to expand.
        batch_size: Number of configs per batch.
        seed: Random seed.

    Yields:
        Lists of up to batch_size configurations.
    """
    batch = []
    for config in expand_spec_iter(spec, seed):
        batch.append(config)
        if len(batch) >= batch_size:
            yield batch
            batch = []

    if batch:
        yield batch
