"""Bind retained group identities without changing the training authority."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from nirs4all_io import MultimodalDataset, TensorSource

from nirs4all.data.multimodal import MultimodalSpectroDataset
from nirs4all.pipeline.dagml.envelope import build_envelope
from nirs4all.pipeline.dagml.folds import _group_ids_for_pool
from nirs4all.pipeline.dagml.identity import mint_identity
from nirs4all.pipeline.dagml.in_process_runner import attach_test_cohort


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


def test_external_group_surrogates_cannot_alias_a_training_group() -> None:
    envelope = _envelope("tree with spaces")
    train = {r["group_id"] for r in envelope["coordinator_relations"]["records"]}
    test = {r["sample_id"]: r.get("group_id") for r in envelope["predict_cohort"]["relations"]["records"]}
    assert test["s5"] == test["s7"] != test["s4"]
    assert None not in test.values() and train.isdisjoint(test.values())
    with pytest.raises(ValueError, match="crosses partitions"):
        _envelope("group-0")
