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
from nirs4all.data.multimodal import MultimodalSpectroDataset
from nirs4all.pipeline.dagml.envelope import build_envelope
from nirs4all.pipeline.dagml.folds import _group_ids_for_pool
from nirs4all.pipeline.dagml.identity import mint_identity
from nirs4all.pipeline.dagml.in_process_runner import attach_test_cohort
from nirs4all.pipeline.dagml.methods_process import _check_data
from nirs4all.pipeline.dagml.mixed_process import _regression_envelope


def _envelope(test_group: str) -> dict[str, Any]:
    ids = ["s9", "s5", "s2", "s4", "s3", "s7", "s1"]
    cohort = MultimodalDataset(
        {
            "nir": TensorSource(np.arange(21.0).reshape(7, 3), ids, representation_id="signal_1d"),
            "image": TensorSource(np.zeros((7, 2, 3, 3), dtype=np.uint8), ids, representation_id="rgb_image", presence_mask=[True, False, True, True, True, True, True]),
        },
        sample_ids=ids, groups=["group-0", test_group, "tree-2", "tree-3", "group-0", test_group, "tree-2"],
        partitions=["train", "test", "train", "test", "train", "test", "train"], y=np.arange(7.0), task_type="regression",
    )
    dataset = MultimodalSpectroDataset(cohort)
    pool = dataset.index_column("sample", {"partition": "train"})
    assert cohort.groups is not None
    envelope = build_envelope(dataset, mint_identity(dataset), sample_ints=pool, group_by_sample=_group_ids_for_pool(pool, cohort.groups[pool]))
    attach_test_cohort(dataset, {"metadata": {"prediction_availability": {}}}, envelope)
    return envelope


def test_external_group_relations_are_signed_separately_from_training() -> None:
    first, second = _envelope("tree-7"), _envelope("tree-8")
    assert first["coordinator_relations"] == second["coordinator_relations"]
    assert first["relation_fingerprint"] == second["relation_fingerprint"]
    initial, changed = first["predict_cohort"], second["predict_cohort"]
    rows = {row["sample_id"]: row for row in initial["relations"]["records"]}
    assert {key: row.get("group_id") for key, row in rows.items()} == {"s5": "tree-7", "s4": "tree-3", "s7": "tree-7"}
    assert rows["s5"]["metadata"]["prediction_source_presence"] == {"nir": True, "image": False}
    for key in ("physical_sample_ids", "origin_sample_ids", "data_content_fingerprint", "target_content_fingerprint"):
        assert initial[key] == changed[key]
    for key in ("relation_fingerprint", "cohort_fingerprint"):
        assert initial[key] != changed[key]


@pytest.mark.parametrize("test_group", ["tree with spaces", "group-0"])
def test_external_group_surrogates_cannot_alias_a_training_group(test_group: str) -> None:
    envelope = _envelope(test_group)
    train = {r["group_id"] for r in envelope["coordinator_relations"]["records"]}
    test = {r["sample_id"]: r.get("group_id") for r in envelope["predict_cohort"]["relations"]["records"]}
    assert test["s5"] == test["s7"] != test["s4"]
    assert None not in test.values() and train.isdisjoint(test.values())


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
        rows = result.predictions.filter_predictions(load_arrays=True)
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
        folds = [set(row["sample_indices"]) for row in rows if row["partition"] == "val" and row["fold_id"] in ("0", "1", "2")]
        assert len(folds) == 3 and set.union(*folds) == set(train)
        for fold in folds:  # Whole groups, and no test row.
            assert fold == {row for row in train if cohort.groups[row] in {cohort.groups[held] for held in fold}}
    assert scores[0] == scores[1]
    assert messages[1] == []
    message, = messages[0]
    assert message.startswith("12 group(s) of 'group_id' are in both the training and the test partition.")


def test_the_methods_worker_accepts_a_training_group_in_the_test_data() -> None:
    cohort = _shared_cohort(new_names=False)
    dataset = MultimodalSpectroDataset(cohort)
    pool = dataset.index_column("sample", {"partition": "train"})
    envelope = _regression_envelope(dataset, mint_identity(dataset), pool, _group_ids_for_pool(pool, cohort.groups[pool]))
    _check_data(cohort, {"x": envelope}, True)
    with pytest.raises(ValueError, match="does not match"):
        _check_data(_shared_cohort(new_names=True), {"x": envelope}, True)
