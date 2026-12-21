"""Public host objective trial evidence in a Core native workspace."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from nirs4all_core import native_workspace
from sklearn.linear_model import Ridge

import nirs4all

_TRAIN = (np.array([[0.0], [1.0], [2.0]]), np.array([0.0, 1.0, 2.0]))
_DEV = (np.array([[3.0], [4.0]]), np.array([3.0, 4.0]))
_STUDY_ID = "ridge-study"


@pytest.fixture
def project(tmp_path: Path) -> Path:
    path = tmp_path / "core"
    native_workspace(path, "create", project_id="objective-tuning")
    return path


def _run(path: Path | None, **options: Any) -> nirs4all.RunResult:
    tuning = {
        "engine": "optuna", "sampler": "grid", "seed": 19, "n_trials": 2,
        "space": {"alpha": [0.1, 10.0]}, "metric": "rmse", "direction": "minimize",
        "score_data": {"X": _DEV[0], "y": _DEV[1]}, "workspace_tuning_id": _STUDY_ID,
        **options,
    }
    return nirs4all.run([{"model": Ridge()}], _TRAIN, engine="dag-ml", verbose=0,
                        save_charts=False, workspace_path=path, tuning=tuning)


def _assert_ridge_trials(result: Any) -> None:
    assert [trial.state for trial in result.trials] == ["COMPLETE", "COMPLETE"]
    observed = {trial.params["alpha"]: trial.value for trial in result.trials}
    assert observed.keys() == {0.1, 10.0}
    for alpha in observed:
        residuals = Ridge(alpha=alpha).fit(*_TRAIN).predict(_DEV[0]) - _DEV[1]
        assert observed[alpha] == pytest.approx(np.sqrt(np.mean(residuals**2)))
    assert result.best_params == {"alpha": 0.1}
    assert result.best_value == observed[0.1]


def test_native_objective_tuning_reopens_and_resumes_exact_history(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with _run(project) as run:
        assert run.tuning_id == _STUDY_ID
        assert not run.tuning_resumed
        result = run.tuning_result
        _assert_ridge_trials(result)
        history = result.to_dict()

    with _run(None) as reference:
        assert reference.tuning_result.to_dict() == history

    # A new Python interpreter has no access to the prior RunResult or fitted objects.
    cold = subprocess.run(
        [sys.executable, "-B", "-c",
         "import json, sys, nirs4all; print(json.dumps(nirs4all.load_workspace_tuning_result(sys.argv[1], sys.argv[2]).to_dict()))",
         str(project), _STUDY_ID],
        check=True, capture_output=True, text=True,
    )
    assert json.loads(cold.stdout) == history
    assert nirs4all.load_workspace_tuning_result(project, result.fingerprint).to_dict() == history

    original_fit = Ridge.fit
    fits: list[float] = []

    def record_fit(estimator, *args, **kwargs):
        fits.append(estimator.alpha)
        return original_fit(estimator, *args, **kwargs)

    monkeypatch.setattr(Ridge, "fit", record_fit)
    before_resume = native_workspace(project, "list", read_only=True)
    with _run(project, resume=True) as resumed:
        assert resumed.tuning_id == _STUDY_ID
        assert resumed.tuning_resumed
        assert resumed.tuning_result.to_dict() == history
    assert fits == [0.1]
    assert native_workspace(project, "list", read_only=True) == before_resume
    assert not (project / "store.sqlite").exists()


def test_resume_identifies_original_scores_when_the_development_set_changes(project: Path) -> None:
    new_data = {"X": _DEV[0], "y": np.ones_like(_DEV[1])}
    with _run(project) as initial:
        original = initial.tuning_best_value
        assert initial.tuning_best_params == {"alpha": 0.1}
    with _run(None, score_data=new_data) as fresh:
        assert fresh.tuning_best_params == {"alpha": 10.0}
        assert fresh.tuning_best_value != original
        assert not fresh.tuning_resumed
    with _run(project, resume=True, score_data=new_data) as resumed:
        assert resumed.tuning_resumed
        assert resumed.tuning_best_value == original
        assert resumed.tuning_best_params == {"alpha": 0.1}


def test_native_objective_tuning_public_save_helper_roundtrips(project: Path) -> None:
    with _run(None) as run:
        result = run.tuning_result
        tuning_id = nirs4all.save_workspace_tuning_result(project, result, tuning_id=_STUDY_ID)
        assert tuning_id == _STUDY_ID
        assert nirs4all.load_workspace_tuning_result(project, tuning_id).to_dict() == result.to_dict()
    assert not (project / "store.sqlite").exists()


def test_native_objective_tuning_preserves_all_failed_trials(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with _run(project, space={"alpha": [-1.0, -2.0]}) as run:
        result = run.tuning_result
        assert result.best_params == {}
        assert result.best_value == 1.0e308
        assert [trial.state for trial in result.trials] == ["FAIL", "FAIL"]
        assert {trial.params["alpha"] for trial in result.trials} == {-1.0, -2.0}
        assert nirs4all.load_workspace_tuning_result(project, _STUDY_ID).to_dict() == result.to_dict()

    monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("No winning trial to refit"))
    with _run(project, space={"alpha": [-1.0, -2.0]}, resume=True) as resumed:
        assert resumed.tuning_resumed
        assert resumed.tuning_result.to_dict() == result.to_dict()


def test_native_objective_tuning_persists_before_terminal_refit_failure(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    original_fit = Ridge.fit
    fits: list[float] = []

    def fail_refit(estimator, *args, **kwargs):
        fits.append(estimator.alpha)
        if len(fits) == 3:
            raise RuntimeError("terminal refit failed")
        return original_fit(estimator, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Ridge, "fit", fail_refit)
        with pytest.raises(RuntimeError, match="terminal refit failed"):
            _run(project)

    assert set(fits[:2]) == {0.1, 10.0}
    assert fits[2:] == [0.1]
    _assert_ridge_trials(nirs4all.load_workspace_tuning_result(project, _STUDY_ID))
