"""Focused tests for dag-ml operator routing special cases."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture(autouse=True)
def _isolated_workspace(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Override tests/unit's workspace fixture; this module never imports real nirs4all."""
    monkeypatch.setenv("NIRS4ALL_WORKSPACE", str(tmp_path / "_test_workspace"))


def _load_operator_routing() -> ModuleType:
    path = Path(__file__).parents[3] / "nirs4all" / "pipeline" / "dagml" / "operator_routing.py"
    spec = importlib.util.spec_from_file_location("_n4a_operator_routing_under_test", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load operator_routing.py from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_transform_callback_accepts_transformers_and_refuses_classifier_only_roles():
    routing = _load_operator_routing()
    from n4m import roles

    assert isinstance(routing.route_operator("transform", "n4m.roles.SNV"), roles.NativeTransformer)
    with pytest.raises(ValueError, match="Core Methods controller"):
        routing.route_operator("transform", "n4m.roles.PLSDA")


def test_pls_short_alias_stays_sklearn_until_methods_route_has_pipeline_parity() -> None:
    """``PLSRegression`` names the scikit-learn class; ``n4m.roles.PLSRegression`` is an explicit choice."""
    routing = _load_operator_routing()

    model = routing.route_operator("model", "PLSRegression", {"n_components": 2})

    assert type(model).__name__ == "PLSRegression"
    assert type(model).__module__.startswith("sklearn.cross_decomposition")
