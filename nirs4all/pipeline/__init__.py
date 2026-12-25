"""
Pipeline module for nirs4all package.

This module contains pipeline classes for processing workflows.

Phase 5 Additions:
    - TraceBasedExtractor: Extracts minimal pipeline from execution trace
    - MinimalPipeline: Minimal pipeline ready for prediction replay
    - MinimalPipelineStep: A single step in the minimal pipeline

Phase 6 Additions:
    - BundleGenerator: Creates standalone prediction bundles (.n4a)
    - BundleLoader: Loads and predicts from exported bundles
    - BundleFormat: Enumeration of supported bundle formats
    - BundleMetadata: Bundle metadata structure
"""

# Keep package initialization free of child imports: API and storage clients
# may import separate pipeline modules concurrently during application startup.
from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .bundle import (
        BundleFormat,
        BundleGenerator,
        BundleLoader,
        BundleMetadata,
    )
    from .config import PipelineConfigs
    from .config.context import (
        ArtifactProvider,
        LoaderArtifactProvider,
        MapArtifactProvider,
    )
    from .resolver import FoldStrategy, PredictionResolver, ResolvedPrediction, SourceType
    from .storage.library import PipelineLibrary
    from .trace import (
        ExecutionStep,
        ExecutionTrace,
        MinimalPipeline,
        MinimalPipelineStep,
        StepArtifacts,
        TraceBasedExtractor,
        TraceRecorder,
    )

_LAZY_EXPORTS = {
    'BundleFormat': ('.bundle', 'BundleFormat'),
    'BundleGenerator': ('.bundle', 'BundleGenerator'),
    'BundleLoader': ('.bundle', 'BundleLoader'),
    'BundleMetadata': ('.bundle', 'BundleMetadata'),
    'PipelineConfigs': ('.config', 'PipelineConfigs'),
    'ArtifactProvider': ('.config.context', 'ArtifactProvider'),
    'LoaderArtifactProvider': ('.config.context', 'LoaderArtifactProvider'),
    'MapArtifactProvider': ('.config.context', 'MapArtifactProvider'),
    'FoldStrategy': ('.resolver', 'FoldStrategy'),
    'PredictionResolver': ('.resolver', 'PredictionResolver'),
    'ResolvedPrediction': ('.resolver', 'ResolvedPrediction'),
    'SourceType': ('.resolver', 'SourceType'),
    'PipelineLibrary': ('.storage.library', 'PipelineLibrary'),
    'ExecutionStep': ('.trace', 'ExecutionStep'),
    'ExecutionTrace': ('.trace', 'ExecutionTrace'),
    'MinimalPipeline': ('.trace', 'MinimalPipeline'),
    'MinimalPipelineStep': ('.trace', 'MinimalPipelineStep'),
    'StepArtifacts': ('.trace', 'StepArtifacts'),
    'TraceBasedExtractor': ('.trace', 'TraceBasedExtractor'),
    'TraceRecorder': ('.trace', 'TraceRecorder'),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute = target
    value = getattr(import_module(module_name, __name__), attribute)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_EXPORTS))

__all__ = [
    "PipelineConfigs",
    "PredictionResolver",
    "ResolvedPrediction",
    "SourceType",
    "FoldStrategy",
    "ArtifactProvider",
    "MapArtifactProvider",
    "LoaderArtifactProvider",
    "PipelineLibrary",
    # Phase 5: Minimal Pipeline Execution
    "TraceBasedExtractor",
    "MinimalPipeline",
    "MinimalPipelineStep",
    "ExecutionTrace",
    "ExecutionStep",
    "StepArtifacts",
    "TraceRecorder",
    # Phase 6: Bundle Export
    "BundleGenerator",
    "BundleLoader",
    "BundleFormat",
    "BundleMetadata",
]
