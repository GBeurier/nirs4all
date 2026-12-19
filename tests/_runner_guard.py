"""Keep DAG-only tests independent of the historical runner's availability."""

import sys

import pytest


def forbid_pipeline_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    """Block fresh imports and catch constructors cached by other tests."""
    name = "nirs4all.pipeline.runner"
    module = sys.modules.get(name)
    if module is not None:
        def forbidden(*args: object, **kwargs: object) -> None:
            pytest.fail("The public SDK constructed the historical PipelineRunner")

        monkeypatch.setattr(module.PipelineRunner, "__init__", forbidden)
    monkeypatch.setitem(sys.modules, name, None)
