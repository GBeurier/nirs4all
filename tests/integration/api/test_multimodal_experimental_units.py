"""Real native unit influence and scoring, independently compared to sklearn."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import textwrap
from collections import Counter
from copy import deepcopy
from functools import wraps
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from nirs4all_io import MultimodalDataset, TensorSource
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import LabelEncoder, StandardScaler

import nirs4all
from nirs4all.operators.models.multimodal import MultimodalClassifier, MultimodalRegressor
from tests._core_reads import score_set


def _cohort(*, conflicting_truth: bool = False, grouped: bool = True, names: list[str] | None = None) -> MultimodalDataset:
    rng = np.random.default_rng(817)
    repeats = [1, 2, 3, 4] * 4
    units = np.repeat(np.arange(16), repeats)
    scan = np.concatenate([np.arange(count) for count in repeats])
    ids = [f"observation.{index:03d}" for index in range(len(units))]
    latent = rng.normal(size=(16, 3))
    nir = latent[units] + rng.normal(scale=.7, size=(len(units), 3))
    metadata = latent[units, :2] + rng.normal(scale=.5, size=(len(units), 2))
    y = latent[units] @ [2., -1.5, .7]
    if conflicting_truth:
        y[2] += 10.  # The two observations of unit.01 now contradict.
    sources = {
        "nir": TensorSource(nir, ids, representation_id="signal_1d"),
        "metadata": TensorSource(metadata, ids, representation_id="tabular_numeric"),
    }
    return MultimodalDataset(
        sources, sample_ids=ids, y=y, task_type="regression", target_names=["a"],
        partitions=["train" if unit < 12 else "test" for unit in units],
        groups=[names[unit] for unit in units] if names else [f"split_batch.{unit // 2:02d}" for unit in units] if grouped else None,
        independent_unit_ids=[names[unit] if names else f"unit.{unit:02d}" for unit in units], repetition_ids=[f"scan.{index}" for index in scan],
        name="explicit_experimental_units",
    )


def _pipeline(*, split: bool = True) -> list[Any]:
    prefix: list[Any] = [GroupKFold(3)] if split else []
    return [*prefix, {"model": MultimodalRegressor(
        {"nir": StandardScaler(), "metadata": StandardScaler()}, Ridge(alpha=.4))}]


def _weight_oracle(cohort: Any, ids: list[str]) -> np.ndarray:
    """One divided by the number of rows of the unit."""
    positions = {sample: row for row, sample in enumerate(cohort.sample_ids)}
    units = [cohort.independent_unit_ids[positions[sample]] for sample in ids]
    counts = Counter(units)
    return np.asarray([1. / counts[unit] for unit in units])


def test_ordinary_folds_keep_every_unit_whole(tmp_path: Path) -> None:
    """KFold over observations would cut units. The run keeps the observations of a unit in one fold."""
    cohort = _cohort(grouped=False)
    units = np.asarray(cohort.independent_unit_ids)
    train = np.flatnonzero(np.asarray(cohort.partitions) == "train")
    assert any(set(units[train[fit]]) & set(units[train[held_out]]) for fit, held_out in KFold(5).split(train))

    result = nirs4all.run([KFold(5), *_pipeline(split=False)], cohort, save_artifacts=False,
                          save_charts=False, verbose=0, workspace_path=tmp_path)
    try:
        rows = result.predictions.filter_predictions(partition="val")
        held_out = [set(units[np.asarray(row["sample_indices"], dtype=int)]) for row in rows if str(row["fold_id"]).removeprefix("fold").isdigit()]
        observations = [int(sample) for row in rows if str(row["fold_id"]).removeprefix("fold").isdigit() for sample in row["sample_indices"]]
    finally:
        result.close()
    assert len(held_out) == 5 and sorted(observations) == sorted(train)
    # Each unit is validated in exactly one fold, so it is never in training at the same time.
    assert sum(map(len, held_out)) == len(set().union(*held_out)) == len(set(units[train]))


def test_group_folds_follow_the_names_of_the_units(tmp_path: Path) -> None:
    """GroupKFold orders equal groups by name. Units declared as groups too must keep the folds of scikit-learn."""
    cohort = _cohort(names=[f"unit.{unit * 7 % 16:02d}" for unit in range(16)])
    units = np.asarray(cohort.independent_unit_ids)
    train = np.flatnonzero(np.asarray(cohort.partitions) == "train")

    result = nirs4all.run([GroupKFold(3), *_pipeline(split=False)], cohort, save_artifacts=False,
                          save_charts=False, verbose=0, workspace_path=tmp_path)
    try:
        rows = result.predictions.filter_predictions(partition="val")
        folds = {int(row["fold_id"].removeprefix("fold")): sorted(map(int, row["sample_indices"])) for row in rows if str(row["fold_id"]).removeprefix("fold").isdigit()}
    finally:
        result.close()
    expected = [sorted(train[held_out].tolist()) for _, held_out in GroupKFold(3).split(train, groups=units[train])]
    assert [folds[index] for index in range(3)] == expected


@pytest.mark.parametrize("metric", ["rmse", "mae"])
def test_tuning_scores_each_candidate_on_the_units(metric: str, tmp_path: Path) -> None:
    """A trial fits with one total weight per unit, and scores the mean prediction of each held-out unit."""
    cohort, values = _cohort(), [0.05, 3., 300.]
    train = np.flatnonzero(np.asarray(cohort.partitions) == "train")
    units, truth, groups = (np.asarray(column)[train] for column in (cohort.independent_unit_ids, np.ravel(cohort.y), cohort.groups))
    blocks = [block[train] for block in cohort.source_values(source_names=["nir", "metadata"])]
    weights = _weight_oracle(cohort, [cohort.sample_ids[row] for row in train])

    def score(alpha: float) -> float:
        folds = []
        for fit, held_out in GroupKFold(3).split(truth, groups=groups):
            encoders = [StandardScaler().fit(block[fit], sample_weight=weights[fit]) for block in blocks]
            encoded = np.hstack([encoder.transform(block) for encoder, block in zip(encoders, blocks, strict=True)])
            predicted = Ridge(alpha=alpha).fit(encoded[fit], truth[fit], sample_weight=weights[fit]).predict(encoded)
            errors = np.array([np.mean((predicted - truth)[held_out][units[held_out] == unit]) for unit in np.unique(units[held_out])])
            folds.append(np.sqrt(np.mean(errors ** 2)) if metric == "rmse" else np.mean(np.abs(errors)))
        return float(np.mean(folds))

    result = nirs4all.run(_pipeline(), cohort, save_charts=False, verbose=0, random_state=0, workspace_path=tmp_path, tuning={
        "engine": "n4m", "sampler": "random", "seed": 3, "n_trials": 8, "metric": metric, "space": {"model__alpha": values},
    })
    try:
        trials = {next(iter(trial["params"].values())): trial["score"] for trial in result.searches[0]["trials"]}
        best = result.tuning_best_params
    finally:
        result.close()
    assert set(trials) == set(values)
    assert trials == pytest.approx({alpha: score(alpha) for alpha in values}, rel=1e-9)
    assert list(best.values()) == [min(values, key=score)]


@pytest.mark.parametrize("case", ["unsupported_encoder", "conflicting_truth"])
def test_unit_contract_refusals_precede_all_numerical_fit(case: str, tmp_path: Path,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    cohort = _cohort(conflicting_truth=case == "conflicting_truth")
    pipeline = _pipeline()
    if case == "unsupported_encoder":
        pipeline[-1]["model"].set_params(transformers={"nir": PCA(1), "metadata": StandardScaler()})
    fitted: list[str] = []
    for model in (Ridge, StandardScaler, PCA):
        original = model.fit

        @wraps(original)
        def observed(self: Any, *args: Any, _original: Any = original, **kwargs: Any) -> Any:
            fitted.append(type(self).__name__)
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(model, "fit", observed)
    with pytest.raises((ValueError, RuntimeError), match="sample_weight|independent unit|contradict|PCA"):
        nirs4all.run(pipeline, cohort, save_artifacts=False,
                     save_charts=False, verbose=0, workspace_path=tmp_path / case)
    assert fitted == []
