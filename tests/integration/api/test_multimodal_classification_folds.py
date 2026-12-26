"""Reject repeated classification validation before encoded labels can be averaged."""

from __future__ import annotations


import pytest
from sklearn.model_selection import StratifiedKFold

from nirs4all.data.multimodal import MultimodalSpectroDataset
from nirs4all.pipeline.dagml.folds import _build_folds
from nirs4all.pipeline.dagml.steps import FrozenDagMlSplitStep
from tests.integration.api.test_multimodal_targets import _classification_cohort


def test_frozen_classification_folds_cannot_bypass_overlap_validation() -> None:
    dataset = MultimodalSpectroDataset(_classification_cohort())
    pool = list(range(12))
    frozen = FrozenDagMlSplitStep(
        splitter=StratifiedKFold(3), sample_pool=tuple(pool),
        folds=(((4, 5, 6, 7, 8, 9, 10, 11), (0, 1, 2, 3)), ((4, 5, 6, 7, 8, 9, 10, 11), (0, 1, 2, 3))),
    )
    with pytest.raises(ValueError, match="classification requires non-overlapping validation folds"):
        _build_folds(frozen, dataset, pool, set())
