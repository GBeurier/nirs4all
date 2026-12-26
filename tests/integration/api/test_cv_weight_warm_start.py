"""Real public SGD CV-weight transfer, native ownership and zero-fit archive replay."""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
import os
import pickle
import shutil
import subprocess
import sys
import textwrap
from contextvars import ContextVar
from pathlib import Path
from typing import Any

import dag_ml
import numpy as np
import pytest
from sklearn.linear_model import Ridge, SGDRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data import SpectroDataset


def _dataset(*, offset: float = 0.0) -> SpectroDataset:
    rng = np.random.default_rng(41)
    X = rng.normal(scale=0.5, size=(30, 3)).astype(np.float32)
    X[:, 0] = np.linspace(-0.6, 0.6, 30, dtype=np.float32)
    y = (3 * X[:, 0] - 2 * X[:, 1] + 0.7 * X[:, 2] + 0.25 + offset).astype(np.float32)
    dataset = SpectroDataset("cv-weight-transfer")
    dataset.add_samples(X[:24], {"partition": "train"})
    dataset.add_samples(X[24:], {"partition": "test"})
    dataset.add_targets(y)
    return dataset


def _model(**params: Any) -> SGDRegressor:
    return SGDRegressor(**{
        "loss": "squared_error", "penalty": "l2", "alpha": 0.01,
        "learning_rate": "constant", "eta0": 0.01,
        "random_state": 19, "shuffle": False, "max_iter": 2, "tol": None, **params,
    })


def _pipeline(fold: str = "fold1", **model_params: Any) -> list[Any]:
    return [KFold(3, shuffle=True, random_state=31), {
        "model": _model(**model_params),
        "refit_params": {"warm_start": True, "warm_start_fold": fold, "max_iter": 3},
    }]


def _run(pipeline: list[Any], dataset: SpectroDataset, workspace: Path, **kwargs: Any) -> Any:
    return nirs4all.run(
        pipeline, dataset, workspace_path=workspace,
        save_charts=False, save_artifacts=True, verbose=0, random_state=19, **kwargs,
    )


@pytest.mark.parametrize("mutation", ["missing_selector", "best", "last", "ridge", "average", "early_stopping", "optimal", "transform", "target_transform", "local_hpo"])
def test_closed_public_profile_refuses_unsupported_requests_before_fit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str) -> None:
    pipeline = _pipeline()
    step = pipeline[-1]
    if mutation == "missing_selector":
        del step["refit_params"]["warm_start_fold"]
    elif mutation in {"best", "last"}:
        step["refit_params"]["warm_start_fold"] = mutation
    elif mutation == "ridge":
        step["model"] = Ridge()
    elif mutation in {"average", "early_stopping"}:
        step["model"].set_params(**{mutation: True})
    elif mutation == "optimal":
        step["model"].set_params(learning_rate="optimal")
    elif mutation == "transform":
        pipeline.insert(0, StandardScaler())
    elif mutation == "target_transform":
        pipeline.insert(0, {"y_processing": StandardScaler()})
    else:
        step["finetune_params"] = {"approach": "single", "sampler": "grid", "n_trials": 2, "model_params": {"alpha": [0.01, 0.2]}}
    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("unsupported warm-start profile reached a numerical fit")
    monkeypatch.setattr(SGDRegressor, "fit", forbidden)
    monkeypatch.setattr(Ridge, "fit", forbidden)
    monkeypatch.setattr(StandardScaler, "fit", forbidden)
    diagnostics = {"missing_selector": "explicit warm_start_fold", "best": "best", "last": "last", "ridge": "closed SGDRegressor",
                   "average": "average=False", "early_stopping": "early_stopping=False", "optimal": "schedules",
                   "transform": "preprocessing", "target_transform": "preprocessing", "local_hpo": "finetune_params"}
    with pytest.raises(ValueError, match=f"(?i){diagnostics[mutation]}"):
        _run(pipeline, _dataset(), tmp_path / "invalid")
