"""Bind retained group identities without changing the training authority."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from nirs4all_io import MultimodalDataset, TensorSource
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

import nirs4all


def _shared_cohort(new_names: bool) -> MultimodalDataset:
    """Twelve plants with three training rows and one later test row each, in mixed order."""
    rng = np.random.default_rng(3)
    order = rng.permutation(48)
    x, noise = rng.normal(size=(48, 4)), rng.normal(size=48)
    later = order >= 36
    groups = [f"new.{row % 12}" if new_names and row >= 36 else f"plant.{row % 12}" for row in order]
    ids = [f"s{i}" for i in range(48)]
    return MultimodalDataset(
        {"t": TensorSource(x, ids, representation_id="tabular_numeric")}, sample_ids=ids,
        y=x @ [1.0, -2.0, 0.5, 0.0] + 0.5 * (order % 12) + 0.3 * noise, groups=groups,
        partitions=["test" if row else "train" for row in later], task_type="regression", name="plants",
    )


@pytest.mark.parametrize("group_by", [{}, {"group_by": "group_id"}])
def test_a_training_group_in_the_test_data_changes_only_the_warning(tmp_path: Path, group_by: dict[str, str]) -> None:
    pipeline = [
        {"split": {"class": "sklearn.model_selection.GroupKFold", "params": {"n_splits": 3}}, **group_by},
        {"model": {"class": "nirs4all.operators.models.multimodal.MultimodalRegressor", "params": {
            "transformers": {"t": {"class": "sklearn.preprocessing.FunctionTransformer"}},
            "model": {"class": "sklearn.linear_model.Ridge", "params": {"alpha": 1.0}},
        }}},
    ]
    scores, messages = [], []
    for new_names in (False, True):
        cohort = _shared_cohort(new_names)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = nirs4all.run(pipeline, cohort, verbose=0, workspace_path=tmp_path / str(new_names))
        messages.append([str(item.message) for item in caught if "group(s)" in str(item.message)])
        rows = result.predictions.filter_predictions()
        scores.append([(row["fold_id"], row["partition"], row["val_score"], row["test_score"], list(row["sample_indices"])) for row in rows])
        # The values by scikit-learn alone, from the training rows and their own groups.
        x, y = cohort.sources["t"].values, cohort.y
        train, test = (np.flatnonzero(cohort.partitions == name) for name in ("train", "test"))
        names = cohort.groups[train]
        errors = np.empty(len(train))
        for fit, val in GroupKFold(3).split(x[train], y[train], names):
            errors[val] = Ridge().fit(x[train[fit]], y[train[fit]]).predict(x[train[val]]) - y[train[val]]
        assert result.cv_best_score == pytest.approx(np.sqrt(np.mean(errors**2)), rel=1e-12)
        final = Ridge().fit(x[train], y[train]).predict(x[test]) - y[test]
        assert result.best["test_score"] == pytest.approx(np.sqrt(np.mean(final**2)), rel=1e-12)
        folds = [set(row["sample_indices"]) for row in rows if row["partition"] == "val" and row["fold_id"] in ("fold0", "fold1", "fold2")]
        assert len(folds) == 3 and set.union(*folds) == set(train)
        for fold in folds:  # Whole groups, and no test row.
            assert fold == {row for row in train if cohort.groups[row] in {cohort.groups[held] for held in fold}}
    assert scores[0] == scores[1]
    assert messages[1] == []
    message, = messages[0]
    assert message.startswith("12 group(s) of 'group_id' are in both the training and the test partition.")
