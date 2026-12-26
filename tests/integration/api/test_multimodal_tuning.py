"""Durable multimodal search with real DAG scheduling and native N4M state."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from nirs4all_io import MultimodalDataset
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold

import nirs4all
from nirs4all.operators.models.multimodal import MultimodalRegressor
from nirs4all.pipeline.dagml.multimodal_tuning import MultimodalTuningStopped
from tests.integration.api.test_multimodal_dagml import _cohort, _model


def _tuning(directory: Path, *, resume: bool = False, failed_candidate: bool = False) -> dict[str, Any]:
    return {
        "engine": "n4m", "sampler": "random", "seed": 7 if failed_candidate else 19,
        "metric": "rmse", "direction": "minimize", "n_trials": 4,
        "storage": directory.as_uri(), "study_name": "multimodal", "resume": resume,
        "space": {
            "model__alpha": [0.1, 1.0],
            "source_weights__image": [0.5, 1.0],
            "transformers__image__n_components": [1, 2, 99] if failed_candidate else [1, 2],
        },
    }


def _run(cohort: MultimodalDataset, tuning: dict[str, Any], workspace: Path, *, n_splits: int = 3) -> Any:
    return nirs4all.run(
        [GroupKFold(n_splits), {"model": _model()}], cohort, tuning=tuning,
        engine="dag-ml", workspace_path=workspace, verbose=0, save_charts=False,
        random_state=19, refit=True,
    )


def _checkpoint(directory: Path) -> dict[str, Any]:
    checkpoint: dict[str, Any] = json.loads((directory / "multimodal.n4mopt.json").read_text(encoding="utf-8"))
    return checkpoint


def _stop_after(count: int, events: list[dict[str, Any]]) -> Any:
    def callback(event: dict[str, Any]) -> bool:
        events.append(copy.deepcopy(event))
        return len(event["checkpoint"]["trials"]) < count

    return callback


def test_parallel_hpo_resumes_pending_native_proposal_after_hard_interruption(tmp_path: Path) -> None:
    """An asked but unterminated N4M trial keeps its ID after process death."""
    study = tmp_path / "parallel-hard-stop"
    script = """
import os
from pathlib import Path
import nirs4all
from sklearn.model_selection import GroupKFold
from tests.integration.api.test_multimodal_tuning import _cohort, _model, _tuning
root = Path(os.environ['N4A_TEST_ROOT'])
def stop(event):
    if len(event['checkpoint']['trials']) == 1:
        os._exit(86)
    return True
nirs4all.run(
    [GroupKFold(3), {'model': _model()}], _cohort(),
    tuning={**_tuning(root / 'parallel-hard-stop'), 'n_trials': 3,
            'n_jobs': 2, 'progress_callback': stop},
    engine='dag-ml', results_path=root / 'interrupted-results', random_state=19,
    refit=True, save_artifacts=False, save_charts=False, verbose=0,
)
"""
    completed = subprocess.run(
        [sys.executable, "-c", script], env={**os.environ, "N4A_TEST_ROOT": str(tmp_path)},
        capture_output=True, text=True, timeout=90, check=False,
    )
    assert completed.returncode == 86, completed.stderr
    first = _checkpoint(study)["native_checkpoint"]["trials"]
    assert len(first) == 1

    controls = {**_tuning(study), "n_trials": 3, "n_jobs": 2, "resume": True}
    resumed = _run(_cohort(), controls, tmp_path / "resumed-workspace")
    continuous = _run(
        _cohort(), {**controls, "storage": (tmp_path / "continuous-study").as_uri(), "resume": False},
        tmp_path / "continuous-workspace",
    )
    try:
        assert [trial.to_dict() for trial in resumed.tuning_result.trials] == [
            trial.to_dict() for trial in continuous.tuning_result.trials
        ]
        assert _checkpoint(study)["native_checkpoint"]["trials"][:1] == first
        assert resumed.tuning_best_params == continuous.tuning_best_params
    finally:
        resumed.close()
        continuous.close()


def test_search_can_stop_before_first_trial_without_fitting(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    directory = tmp_path / "empty-study"
    events: list[dict[str, Any]] = []

    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("search stopped before its first trial reached estimator.fit")

    monkeypatch.setattr(MultimodalRegressor, "fit", forbidden)
    with pytest.raises(MultimodalTuningStopped) as stopped:
        _run(_cohort(), {**_tuning(directory), "progress_callback": _stop_after(0, events)}, tmp_path / "stopped")
    assert stopped.value.evidence["status"] == "cancelled"
    assert stopped.value.evidence["checkpoint"]["trials"] == []
    assert _checkpoint(directory)["native_checkpoint"]["trials"] == []
    assert events and all(event["checkpoint"]["trials"] == [] for event in events)


@pytest.mark.parametrize("mutation", ["features", "training_labels", "schema", "folds"])
def test_resume_refuses_changed_training_contract_before_fit(mutation: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cohort = _cohort(unequal_groups=True)
    directory = tmp_path / mutation
    with pytest.raises(MultimodalTuningStopped):
        _run(cohort, {**_tuning(directory), "progress_callback": _stop_after(1, [])}, tmp_path / "initial")
    checkpoint_path = directory / "multimodal.n4mopt.json"
    before = checkpoint_path.read_bytes()
    sources = dict(cohort.sources)
    targets = np.array(cohort.y, copy=True)
    if mutation == "features":
        source = sources["nir"]
        values = np.array(source.values, copy=True)
        values[0, 0] += 10
        sources["nir"] = replace(source, values=values)
    elif mutation == "training_labels":
        targets[0] += 1000
    elif mutation == "schema":
        sources["nir"] = replace(sources["nir"], axis_units={"wavelength": "um"})
    changed = MultimodalDataset(
        sources, sample_ids=cohort.sample_ids, y=targets,
        groups=cohort.groups, partitions=cohort.partitions, name=cohort.name,
    )

    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("changed training contract reached estimator.fit")

    monkeypatch.setattr(MultimodalRegressor, "fit", forbidden)
    with pytest.raises(Exception, match="(?i)(checkpoint|fingerprint|mismatch|contract)"):
        _run(changed, _tuning(directory, resume=True), tmp_path / "invalid-resume", n_splits=2 if mutation == "folds" else 3)
    assert checkpoint_path.read_bytes() == before


def _run_stochastic(tuning: dict[str, Any], workspace: Path, *, random_state: int = 23) -> Any:
    # An unset estimator RNG must follow the public run seed on each native task.
    model = _model().set_params(model=RandomForestRegressor(n_estimators=9, max_depth=3, n_jobs=1))
    config = {**tuning, "space": {"model__max_depth": [2, 3, 4], "source_weights__image": [0.5, 1.0]}}
    return nirs4all.run(
        [GroupKFold(3), {"model": model}], _cohort(unequal_groups=True), tuning=config,
        engine="dag-ml", workspace_path=workspace, verbose=0, save_charts=False,
        random_state=random_state, refit=True,
    )


def test_stochastic_resume_refuses_changed_public_run_seed_before_fit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    directory = tmp_path / "stochastic-seed"
    with pytest.raises(MultimodalTuningStopped):
        _run_stochastic({**_tuning(directory), "progress_callback": _stop_after(1, [])}, tmp_path / "initial")
    checkpoint_path = directory / "multimodal.n4mopt.json"
    before = checkpoint_path.read_bytes()

    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("changed public run seed reached stochastic estimator.fit")

    monkeypatch.setattr(RandomForestRegressor, "fit", forbidden)
    with pytest.raises(Exception, match="(?i)(checkpoint|fingerprint|mismatch|contract)"):
        _run_stochastic(_tuning(directory, resume=True), tmp_path / "invalid-resume", random_state=24)
    assert checkpoint_path.read_bytes() == before
