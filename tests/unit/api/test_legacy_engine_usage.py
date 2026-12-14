"""CUT-002 visibility contract for explicitly selected legacy-bearing engines."""

from __future__ import annotations

import importlib
import warnings
from typing import Any

import pytest

from nirs4all.api.session import Session
from nirs4all.pipeline.engine import (
    LEGACY_USAGE_COUNTER_ENV_VAR,
    ExecutionProfileError,
    LegacyEngineUsageWarning,
    get_legacy_engine_usage_counts,
)

run_api = importlib.import_module("nirs4all.api.run")
predict_api = importlib.import_module("nirs4all.api.predict")
native_training = importlib.import_module("nirs4all.api.native_archive_training")


@pytest.fixture(autouse=True)
def _isolate_engine_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Legacy telemetry tests select their own engine independently of suite defaults."""
    monkeypatch.delenv("N4A_ENGINE", raising=False)


class _StoppedBeforeExecution(RuntimeError):
    """Sentinel proving a dispatch boundary was reached without real work."""


def _legacy_warnings(caught: list[warnings.WarningMessage]) -> list[LegacyEngineUsageWarning]:
    return [warning.message for warning in caught if isinstance(warning.message, LegacyEngineUsageWarning)]


@pytest.mark.parametrize("engine", ["legacy", "dual"])
@pytest.mark.parametrize("count", ["0", "1"])
def test_retired_selectors_never_start_or_count(monkeypatch, engine, count):
    from nirs4all.pipeline import PipelineRunner

    monkeypatch.setenv(LEGACY_USAGE_COUNTER_ENV_VAR, count)
    monkeypatch.setattr(PipelineRunner, "__init__", lambda *a, **k: pytest.fail("runner constructed"))
    baseline = get_legacy_engine_usage_counts()
    for call in (
        lambda: run_api.run([], object(), engine=engine),
        lambda: Session(engine=engine),
        lambda: Session().run(object(), engine=engine),
        lambda: Session().predict(object(), engine=engine),
        lambda: predict_api.predict(engine=engine),
    ):
        with pytest.raises(ExecutionProfileError):
            call()
    assert get_legacy_engine_usage_counts() == baseline


def test_native_defaults_and_strict_preflight_are_silent_and_never_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Untouchable:
        def __getattribute__(self, name: str) -> Any:
            raise AssertionError(f"input was inspected through {name}")

    monkeypatch.setenv(LEGACY_USAGE_COUNTER_ENV_VAR, "1")
    baseline = get_legacy_engine_usage_counts()

    def fail_native(*_args: Any, **_kwargs: Any) -> None:
        raise _StoppedBeforeExecution("native failure")

    def legacy_runner_forbidden(**_kwargs: Any) -> None:
        raise AssertionError("native exception reached PipelineRunner")

    monkeypatch.setattr(native_training, "run_native_methods_archive", fail_native)
    monkeypatch.setattr(run_api, "PipelineRunner", legacy_runner_forbidden)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(_StoppedBeforeExecution, match="native failure"):
            # Arbitrary objects are not a portable request. Keep this test on
            # the explicit strict profile; automatic capability selection is
            # covered by test_run_selection.py with valid declarations.
            run_api.run(object(), object(), engine="native")
        with pytest.raises(ValueError, match="either 'model' or 'chain_id'"):
            predict_api.predict()
        with pytest.raises(ValueError, match="No pipeline defined"):
            Session().run(object())
        with pytest.raises(ValueError, match="must be trained"):
            Session().predict(object())
        with pytest.raises(ExecutionProfileError) as error:
            run_api._run_strict_product(
                Untouchable(),
                Untouchable(),
                engine="legacy",
                allow_fallback=False,
            )

    assert error.value.code == "legacy_execution_forbidden"
    assert _legacy_warnings(caught) == []
    assert get_legacy_engine_usage_counts() == baseline
