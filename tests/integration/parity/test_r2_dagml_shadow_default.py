"""Exercise the DAG-ML default with a real dataset and block historical dispatch."""

from __future__ import annotations

import importlib

import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.api.result import RunResult
from nirs4all.operators.transforms import StandardNormalVariate as SNV
from nirs4all.pipeline.engine import resolve_engine
from tests._runner_guard import forbid_pipeline_runner

from ._datasets import dataset_path

pytestmark = [pytest.mark.parity]


def test_dagml_shadow_default_never_constructs_legacy_or_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise automatic routing without an explicit selector."""
    monkeypatch.delenv("N4A_ENGINE", raising=False)
    engine_module = importlib.import_module("nirs4all.pipeline.engine")
    monkeypatch.setattr(engine_module, "DEFAULT_ENGINE", "dag-ml")

    assert resolve_engine() == "dag-ml"

    forbid_pipeline_runner(monkeypatch)

    result = nirs4all.run(
        [SNV(), KFold(n_splits=3, shuffle=True, random_state=42), {"model": PLSRegression(n_components=2)}],
        dataset_path("regression"),
        verbose=0,
        save_artifacts=False,
        save_charts=False,
    )

    assert isinstance(result, RunResult)
    assert result._is_dagml_engine()  # noqa: SLF001
