"""Upstream metadata for cross-language checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class Upstream:
    key: str
    candidates: tuple[str, ...]
    role: str


upstreams: Mapping[str, Upstream] = {
    "dag_ml": Upstream(
        key="dag_ml",
        candidates=("dag_ml",),
        role="Leakage-safe DAG/ML execution coordinator",
    ),
    "dag_ml_data": Upstream(
        key="dag_ml_data",
        candidates=("dag_ml_data",),
        role="Sample-aligned data contracts for DAG/ML runtimes",
    ),
    "formats": Upstream(
        key="formats",
        candidates=("nirs4all_formats", "nirs4all.formats"),
        role="Spectroscopy/NIRS vendor file readers",
    ),
    "io": Upstream(
        key="io",
        candidates=("nirs4all_io", "nirs4all.io"),
        role="Dataset assembly bridge",
    ),
    "datasets": Upstream(
        key="datasets",
        candidates=("nirs4all_datasets", "nirs4all.datasets"),
        role="DOI-pinned NIRS dataset catalog",
    ),
    "methods": Upstream(
        key="methods",
        candidates=("nirs4all_methods", "pls4all", "n4m", "nirs4all.methods"),
        role="Portable C ABI PLS/NIRS numerical engine",
    ),
}
