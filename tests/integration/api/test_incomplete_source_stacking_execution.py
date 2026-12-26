"""Real native grouped nested OOF, search, masked fits and cold public replay."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from nirs4all_io import MultimodalDataset, TensorSource
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, f1_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from tests._core_reads import score_set


def _cohort(*, classification: bool, source_count: int = 2, prediction: bool = False,
            hidden: float = np.nan, integer_labels: bool = False) -> MultimodalDataset:
    size = 8 if prediction else 108
    rows = np.arange(size)
    ids = [f"{'new' if prediction else 'train'}-{row}" for row in rows]
    rng = np.random.default_rng(301 if prediction else 300)
    latent = rng.normal(size=(size, 3))
    sources = {}
    for index in range(source_count):
        values = latent + index / 7 + rng.normal(scale=0.05, size=latent.shape)
        present = (rows + index) % (11 + index * 2) != 0
        if prediction:
            present[:] = False if index == 0 else True
            present[0] = False  # all sources absent: genuine meta prediction remains admitted
        values[~present] = hidden
        sources[f"source{index}"] = TensorSource(values, ids, representation_id="signal_1d", presence_mask=present)
    if classification:
        vocabulary = np.array([-(2 ** 62), 2 ** 53 + 17, 2 ** 62 - 1], dtype=np.int64) if integer_labels else np.array(["class🧬", "classé", "class水"])
        y = vocabulary[rows % 3]
        names = ["class"]
    else:
        y = np.column_stack([latent @ [1.5, 0.4, -0.7], latent @ [-0.2, 2, 0.9]])
        names = ["sugar", "protein"]
    return MultimodalDataset(
        sources, sample_ids=ids, y=None if prediction else y,
        target_names=names, task_type="classification" if classification else "regression",
        groups=None if prediction else [f"group-{row // 6}" for row in rows],
        partitions=["predict"] * size if prediction else ["train"] * 96 + ["test"] * 12,
        name="incomplete-class" if classification else "incomplete-targets",
    )


def _pipeline(cohort: MultimodalDataset) -> list[Any]:
    classifier = cohort.task_type == "classification"
    def head():
        return LogisticRegression(C=0.7, max_iter=1000, solver="lbfgs") if classifier else Ridge(alpha=0.4)
    return [GroupKFold(3), {"branch": {"by_source": True,
        "missing_source_policy": "zero_with_indicator", "target_policy": "complete",
        "steps": {name: [StandardScaler(), head()] for name in reversed(tuple(cohort.sources))}}},
        {"merge": "predictions"}, LogisticRegression(C=0.9, max_iter=1000, solver="lbfgs") if classifier else Ridge(alpha=0.5)]


def _run(cohort: MultimodalDataset, workspace: Path, *, tuning: dict[str, Any] | None = None):
    return nirs4all.run(_pipeline(cohort), cohort, random_state=41, refit=True,
                        save_artifacts=True, save_charts=False, verbose=0, workspace_path=workspace, tuning=tuning)


def _assert_same_rows(left, right, fold: str) -> None:
    """The models of the two sources and the final model predict the same values."""
    before, after = (run.predictions.filter_predictions(fold_id=fold, partition="val") for run in (left, right))
    assert len({row["model_id"] for row in before}) == 3
    for expected, actual in zip(before, after, strict=True):
        assert expected["model_id"] == actual["model_id"]
        np.testing.assert_array_equal(expected["sample_indices"], actual["sample_indices"])
        np.testing.assert_array_equal(expected["y_pred"], actual["y_pred"])


def test_all_scope_admission_refuses_empty_intersection_before_any_fit_or_trial(tmp_path, monkeypatch):
    cohort = _cohort(classification=False)
    source = cohort.sources["source0"]
    presence = np.zeros(len(cohort), dtype=bool)
    broken = TensorSource(source.values, source.sample_ids, representation_id="signal_1d", presence_mask=presence)
    invalid = MultimodalDataset({**cohort.sources, "source0": broken}, sample_ids=cohort.sample_ids,
                               y=cohort.y, target_names=cohort.target_names,
                               task_type="regression", groups=cohort.groups, partitions=cohort.partitions)
    monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("inadmissible native scope reached model FIT"))
    monkeypatch.setattr(StandardScaler, "fit", lambda *args, **kwargs: pytest.fail("inadmissible native scope reached encoder FIT"))
    with pytest.raises(Exception, match="source0"):
        _run(invalid, tmp_path / "workspace")


@pytest.mark.parametrize("classification", [False, True])
def test_hidden_source_cells_cannot_change_native_oof(classification, tmp_path):
    before = _run(_cohort(classification=classification), tmp_path / "before")
    after = _run(_cohort(classification=classification, hidden=1e25), tmp_path / "after")
    try:
        for left, right in zip(before.runs, after.runs, strict=True):
            for fold in range(3):
                _assert_same_rows(left, right, f"fold{fold}")
    finally:
        before.close()
        after.close()


def test_outer_validation_labels_never_enter_their_inner_encoders_or_meta_fit(tmp_path):
    cohort = _cohort(classification=False)
    validation = next(GroupKFold(3).split(np.zeros((96, 1)), groups=cohort.groups[:96]))[1]
    targets = cohort.y.copy()
    targets[validation] += 1e7
    poisoned = MultimodalDataset(cohort.sources, sample_ids=cohort.sample_ids, y=targets,
                                 target_names=cohort.target_names,
                                 task_type="regression", groups=cohort.groups, partitions=cohort.partitions)
    before, after = _run(cohort, tmp_path / "before"), _run(poisoned, tmp_path / "after")
    try:
        for left, right in zip(before.runs, after.runs, strict=True):
            _assert_same_rows(left, right, "fold0")
    finally:
        before.close()
        after.close()


def test_a_fit_for_each_target_is_one_run_for_each_target(tmp_path):
    """1.10 fitted each target on its own observed cells with `per_target`."""
    cohort = _cohort(classification=False)
    pipeline = _pipeline(cohort)
    pipeline[1]["branch"]["target_policy"] = "per_target"
    with pytest.raises(ValueError, match="run the recipe once for each target"):
        nirs4all.run(pipeline, cohort, save_charts=False, verbose=0, workspace_path=tmp_path)
