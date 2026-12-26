"""The recipes of this folder. Each `cases_*` module registers its own when `conftest.py` imports it."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class PipelineCase:
    """A recipe and its dataset.

    Attributes:
        name: Its name, unique.
        description: What it shows, in one line.
        dataset_key: The dataset, a key of `_datasets.dataset_path`.
        pipeline_factory: Makes the steps, new ones at each call, because an operator can change.
        dataset_kwargs: The options of `DatasetConfigs`.
        task: Whether the target is a number or a class.
        tags: What other tests do with it, as `round_trip`.
    """

    name: str
    description: str
    dataset_key: str
    pipeline_factory: Callable[[], list[Any]]
    dataset_kwargs: dict[str, Any] = field(default_factory=dict)
    task: Literal["regression", "classification"] = "regression"
    tags: frozenset[str] = field(default_factory=frozenset)

    @property
    def pipeline(self) -> list[Any]:
        return self.pipeline_factory()


_REGISTRY: dict[str, PipelineCase] = {}


def register(case: PipelineCase) -> PipelineCase:
    assert case.name not in _REGISTRY, f"two recipes are named {case.name}"
    _REGISTRY[case.name] = case
    return case


def all_cases() -> list[PipelineCase]:
    return list(_REGISTRY.values())


def by_tag(tag: str) -> list[PipelineCase]:
    return [case for case in _REGISTRY.values() if tag in case.tags]


def get(name: str) -> PipelineCase:
    return _REGISTRY[name]
