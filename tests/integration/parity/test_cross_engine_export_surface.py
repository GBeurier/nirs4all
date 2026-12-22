"""Check engine identity and export refusals on detached results.

Run-based numerical checks live in ``test_conformance_export_roundtrip`` and
``test_dagml_native_export_model``. These unit checks exercise public export
methods and guard their selector and retired compatibility errors.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from nirs4all.api.result import RunResult
from nirs4all.data.predictions import Predictions
from nirs4all.pipeline.dagml.rt import RtError
from tests._runner_guard import forbid_pipeline_runner

pytestmark = [pytest.mark.parity]


def _result(*, engine: str, export_spec: dict[str, Any] | None = None) -> RunResult:
    """A minimal detached ``RunResult`` tagged for ``engine``, with no workspace and no runner.

    Mirrors how the dag-ml backend builds its in-memory result (empty :class:`Predictions`, a
    ``per_dataset[name]["engine"]`` marker, an optional ``_dagml_export_spec``) and how a detached legacy
    result looks once its runner/store are gone — so an export call lands on the no-workspace branch
    deterministically. ``engine`` is the marker the export gating reads; ``export_spec`` (dag-ml only) is the
    frozen input payload used only by ``compatibility="legacy-refit"``.
    """
    return RunResult(
        predictions=Predictions(),
        per_dataset={"toy": {"engine": engine}},
        _dagml_export_spec=export_spec,
    )


# ---------------------------------------------------------------------------
# A. _is_dagml_engine(): the workspace-marker predicate that gates every export branch.
# ---------------------------------------------------------------------------


def test_is_dagml_engine_detects_dagml_marker() -> None:
    """A ``per_dataset`` value tagged ``engine == "dag-ml"`` makes the result a dag-ml result."""
    assert _result(engine="dag-ml")._is_dagml_engine() is True  # noqa: SLF001


def test_is_dagml_engine_false_for_legacy_marker() -> None:
    """A ``legacy`` engine marker is NOT a dag-ml result — the predicate must not over-trigger and route a real legacy run through the dag-ml export gap."""
    assert _result(engine="legacy")._is_dagml_engine() is False  # noqa: SLF001


def test_is_dagml_engine_false_for_empty_per_dataset() -> None:
    """An empty ``per_dataset`` (no datasets executed) is NOT a dag-ml result — ``any(...)`` over nothing is ``False``."""
    result = RunResult(predictions=Predictions(), per_dataset={})
    assert result._is_dagml_engine() is False  # noqa: SLF001


def test_is_dagml_engine_true_if_any_dataset_is_dagml() -> None:
    """A MIXED multi-dataset result (one legacy, one dag-ml) is a dag-ml result — the ``any(...)`` semantic.

    Export of such a result cannot rely on a workspace for the dag-ml dataset, so gating to the dag-ml path
    (native artifacts or structured refusal) is the safe direction; a per-dataset value flipping to dag-ml
    must never be masked by a sibling legacy dataset.
    """
    result = RunResult(
        predictions=Predictions(),
        per_dataset={"a": {"engine": "legacy"}, "b": {"engine": "dag-ml"}},
    )
    assert result._is_dagml_engine() is True  # noqa: SLF001


def test_is_dagml_engine_ignores_non_mapping_entries() -> None:
    """A non-dict ``per_dataset`` value must not crash the predicate (the ``isinstance(info, dict)`` guard).

    Real ``per_dataset`` values are dicts, but the predicate guards each entry so a stray string/``None``
    payload yields a clean boolean instead of an ``AttributeError`` from ``.get`` on a non-mapping. A dag-ml
    dict among non-dict entries is still detected; non-dict-only entries are simply not dag-ml.
    """
    detected = RunResult(predictions=Predictions(), per_dataset={"a": "legacy", "b": None, "c": {"engine": "dag-ml"}})
    assert detected._is_dagml_engine() is True  # noqa: SLF001
    not_detected = RunResult(predictions=Predictions(), per_dataset={"a": "legacy", "b": None})
    assert not_detected._is_dagml_engine() is False  # noqa: SLF001


# ---------------------------------------------------------------------------
# B. The no-workspace ERROR contract: dag-ml gets a structured refusal, while legacy
#    keeps a plain misuse RuntimeError.
# ---------------------------------------------------------------------------


def test_no_workspace_export_diverges_by_engine() -> None:
    """The no-workspace export error remains engine-specific.

    dag-ml gets the structured V1 export refusal; legacy keeps a plain RuntimeError because a detached legacy
    result with no workspace is genuine misuse, not a compatibility opportunity.
    """
    dagml_error = _result(engine="dag-ml")._no_workspace_export_error()  # noqa: SLF001
    assert isinstance(dagml_error, RtError)
    dagml_payload = dagml_error.to_dict()
    assert dagml_payload["cause"] == "unsupported_capability"
    assert dagml_payload["unsupported_capability"] == "dagml_native_export"
    assert "nirs4all-tools" in dagml_payload["mitigation"]
    assert "compatibility='legacy-refit'" in dagml_payload["mitigation"]

    legacy_error = _result(engine="legacy")._no_workspace_export_error()  # noqa: SLF001
    assert isinstance(legacy_error, RuntimeError)
    assert not isinstance(legacy_error, NotImplementedError)
    assert "no workspace path available" in str(legacy_error)


# ---------------------------------------------------------------------------
# C. export_model selector fast-rejection: parity with the existing export() test, and proof of NO refit.
# ---------------------------------------------------------------------------


def test_dagml_export_model_rejects_source_before_legacy_refit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An explicit ``source=`` on a dag-ml ``export_model`` fails fast and does NOT materialize the legacy refit.

    ``source=`` names a legacy workspace record; a dag-ml run has none, so the export path must raise before
    any explicit compatibility refit could run. This is the ``export_model`` companion to
    ``test_conformance_export_roundtrip``'s ``export()`` selector-rejection test — the same fail-fast
    contract, on the lightweight model-only entry point.
    """
    result = _result(engine="dag-ml", export_spec={"pipeline": [], "dataset": object()})

    forbid_pipeline_runner(monkeypatch)

    with pytest.raises(NotImplementedError, match="export_model does not support an explicit source") as excinfo:
        result.export_model(tmp_path / "model.joblib", source={"prediction_id": "p0"})

    assert not hasattr(result, "_dagml_legacy_result")
    assert RtError.invalid_request(excinfo.value, verb="export").to_dict()["cause"] == "invalid_request"


def test_dagml_export_legacy_refit_is_retired(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The legacy refit bridge refuses ``compatibility="legacy-refit"``."""
    result = _result(engine="dag-ml", export_spec={"pipeline": [], "dataset": object()})
    calls: list[tuple[str, Path, str | None, int | None]] = []

    with pytest.raises(ValueError, match="unsupported dag-ml export compatibility"):
        result.export(tmp_path / "compat.n4a", compatibility="legacy-refit")
    with pytest.raises(ValueError, match="unsupported dag-ml export compatibility"):
        result.export_model(tmp_path / "compat.joblib", format="joblib", fold=2, compatibility="legacy-refit")
