"""Keep DAG-only tests independent of the historical runner's availability."""

import sys

import pytest


def forbid_pipeline_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    """Block fresh imports, cached constructors and calls on existing runners."""
    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("The public SDK used the historical PipelineRunner")

    for name in ("nirs4all.pipeline.runner", "tests._legacy_runner"):
        module = sys.modules.get(name)
        if module is not None:
            for method in ("__init__", "run", "predict"):
                monkeypatch.setattr(module.PipelineRunner, method, forbidden)
        monkeypatch.setitem(sys.modules, name, None)
