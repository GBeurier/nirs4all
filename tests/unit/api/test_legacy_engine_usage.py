"""Rejected selectors must fail before dispatch or data access."""

from __future__ import annotations

import importlib
import warnings
from typing import Any

import pytest

from nirs4all.api.session import Session
from nirs4all.pipeline.engine import ExecutionProfileError
from tests._runner_guard import forbid_pipeline_runner

run_api = importlib.import_module("nirs4all.api.run")
predict_api = importlib.import_module("nirs4all.api.predict")
native_training = importlib.import_module("nirs4all.api.native_archive_training")


@pytest.fixture(autouse=True)
def _isolate_engine_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check the same selectors regardless of the suite default."""
    monkeypatch.delenv("N4A_ENGINE", raising=False)


class _StoppedBeforeExecution(RuntimeError):
    """Sentinel proving a dispatch boundary was reached without real work."""


@pytest.mark.parametrize("engine", ["legacy", "dual"])
@pytest.mark.parametrize("ambient", [False, True])
def test_retired_selectors_never_start(monkeypatch: pytest.MonkeyPatch, engine: str, ambient: bool) -> None:
    forbid_pipeline_runner(monkeypatch)
    if ambient:
        monkeypatch.setenv("N4A_ENGINE", engine)
    selected = None if ambient else engine
    for call in (
        lambda: run_api.run([], object(), engine=selected),
        lambda: Session(engine=selected),
        lambda: Session().run(object(), engine=selected),
        lambda: Session().predict(object(), engine=selected),
        lambda: predict_api.predict(engine=selected),
    ):
        with pytest.raises(ExecutionProfileError):
            call()


def test_native_defaults_and_strict_preflight_are_silent_and_never_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Untouchable:
        def __getattribute__(self, name: str) -> Any:
            raise AssertionError(f"input was inspected through {name}")

    def fail_native(*_args: Any, **_kwargs: Any) -> None:
        raise _StoppedBeforeExecution("native failure")

    monkeypatch.setattr(native_training, "run_native_methods_archive", fail_native)
    forbid_pipeline_runner(monkeypatch)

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
    assert not caught
