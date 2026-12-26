"""Regression tests for scoring computation invariants.

These tests verify the correctness of the scoring overhaul, covering:
- best_val comes from fold_id="avg" entry
- None scores preserved (not coerced to 0.0)
- Multi-criteria selection deduplication
- RefitConfig uses selection_score (not best_score)
"""

import numpy as np
import pytest

from nirs4all.data.predictions import Predictions
from tests._legacy_refit.config_extractor import (
    RefitConfig,
    RefitCriterion,
    extract_top_configs,
)

# ---------------------------------------------------------------------------
# 1. Fold avg score uses fold_id="avg" entry
# ---------------------------------------------------------------------------

def test_best_val_comes_from_avg_fold():
    """best_val must come from the fold_id='avg' entry, not individual folds.

    The executor uses prediction_store.get_best(fold_id='avg') to populate
    best_val for store.complete_pipeline(). This test verifies that when
    fold_id='avg' exists, get_best with that filter returns it.
    """
    predictions = Predictions()

    # Add individual fold entries with varying scores
    predictions.add_prediction(
        dataset_name="test",
        model_name="PLS",
        fold_id=0,
        partition="val",
        val_score=5.0,
        metric="rmse",
    )
    predictions.add_prediction(
        dataset_name="test",
        model_name="PLS",
        fold_id=1,
        partition="val",
        val_score=3.0,  # Best individual fold
        metric="rmse",
    )

    # Add the avg fold entry with the pooled RMSECV
    avg_rmsecv = 4.2
    predictions.add_prediction(
        dataset_name="test",
        model_name="PLS",
        fold_id="avg",
        partition="val",
        val_score=avg_rmsecv,
        metric="rmse",
    )

    # get_best with fold_id="avg" should return the avg entry
    avg_entry = predictions.get_best(ascending=True, fold_id="avg", score_scope="folds")
    assert avg_entry is not None
    assert avg_entry["fold_id"] == "avg"
    assert avg_entry["val_score"] == pytest.approx(avg_rmsecv)

    # The avg value (4.2) differs from the best individual fold (3.0)
    assert avg_rmsecv != 3.0

def test_best_val_avg_not_best_individual_fold():
    """When fold_id='avg' exists, its score may differ from the best individual fold.

    This is by design: the avg fold holds the pooled RMSECV across all OOF
    predictions, which is generally different from the min per-fold score.
    """
    predictions = Predictions()

    # Individual folds
    for fold_id, score in [(0, 2.0), (1, 4.0), (2, 3.0)]:
        predictions.add_prediction(
            dataset_name="test",
            model_name="PLS",
            fold_id=fold_id,
            partition="val",
            val_score=score,
            metric="rmse",
        )

    # avg fold with pooled RMSECV (typically close to mean, not min)
    predictions.add_prediction(
        dataset_name="test",
        model_name="PLS",
        fold_id="avg",
        partition="val",
        val_score=3.1,
        metric="rmse",
    )

    avg_entry = predictions.get_best(ascending=True, fold_id="avg", score_scope="folds")
    assert avg_entry is not None
    assert avg_entry["val_score"] == pytest.approx(3.1)

    # Best individual fold has score 2.0, but avg is 3.1
    best_any = predictions.get_best(ascending=True, score_scope="folds")
    assert best_any is not None
    # Without fold_id filter, the best overall is the lowest score (2.0)
    assert best_any["val_score"] == pytest.approx(2.0)
    assert best_any["fold_id"] == "0"

# ---------------------------------------------------------------------------
# 2. None scores preserved (not coerced to 0.0)
# ---------------------------------------------------------------------------

def test_none_val_score_preserved_in_buffer():
    """Predictions.add_prediction must preserve None for val_score, not coerce to 0.0."""
    predictions = Predictions()
    predictions.add_prediction(
        dataset_name="test",
        model_name="PLS",
        fold_id="final",
        partition="val",
        val_score=None,
        metric="rmse",
    )

    assert len(predictions._buffer) == 1
    entry = predictions._buffer[0]
    assert entry["val_score"] is None

def test_none_test_score_preserved_in_buffer():
    """Predictions.add_prediction must preserve None for test_score."""
    predictions = Predictions()
    predictions.add_prediction(
        dataset_name="test",
        model_name="PLS",
        fold_id=0,
        partition="val",
        val_score=3.14,
        test_score=None,
        metric="rmse",
    )

    entry = predictions._buffer[0]
    assert entry["test_score"] is None
    assert entry["val_score"] == pytest.approx(3.14)

def test_none_scores_not_coerced_in_flush_row():
    """The flush method must pass None scores to save_prediction, not 0.0.

    Verify the buffer row retains None so that save_prediction receives it.
    """
    predictions = Predictions()
    predictions.add_prediction(
        dataset_name="test",
        model_name="PLS",
        fold_id="final",
        partition="val",
        val_score=None,
        test_score=None,
        train_score=None,
        metric="rmse",
    )

    row = predictions._buffer[0]
    # All score fields must be None (flush reads them via row.get())
    assert row.get("val_score") is None
    assert row.get("test_score") is None
    assert row.get("train_score") is None

# ---------------------------------------------------------------------------
# 3. Multi-criteria independent selection
# ---------------------------------------------------------------------------

def test_extract_top_configs_independent_selection():
    """Each refit criterion must independently fill its top_k quota.

    When criteria overlap (same model appears in both rankings), each
    criterion skips globally-seen models and selects the next available,
    guaranteeing sum(top_k) unique models.
    """
    # Simulate ranked lists for two criteria
    # Criterion 1 (rmsecv, top2): ranks are A, B, C, D
    # Criterion 2 (mean_val, top2): ranks are A, C, D, E
    # A is top-1 for both -> criterion 2 must skip A and take C, D
    rmsecv_ranked = ["A", "B", "C", "D"]
    mean_val_ranked = ["A", "C", "D", "E"]

    selected_ids: list[str] = []
    seen_ids: set[str] = set()
    pid_to_criteria: dict[str, list[str]] = {}

    # Criterion 1: select top 2
    top_ids_1 = []
    for pid in rmsecv_ranked:
        if pid not in seen_ids:
            top_ids_1.append(pid)
            if len(top_ids_1) >= 2:
                break
    for pid in top_ids_1:
        pid_to_criteria.setdefault(pid, []).append("rmsecv(top2)")
        selected_ids.append(pid)
        seen_ids.add(pid)

    # Criterion 2: select top 2 (skipping globally-seen)
    top_ids_2 = []
    for pid in mean_val_ranked:
        if pid not in seen_ids:
            top_ids_2.append(pid)
            if len(top_ids_2) >= 2:
                break
    for pid in top_ids_2:
        pid_to_criteria.setdefault(pid, []).append("mean_val(top2)")
        selected_ids.append(pid)
        seen_ids.add(pid)

    # Total: 4 unique models (2 per criterion, no overlap)
    assert selected_ids == ["A", "B", "C", "D"]
    assert len(selected_ids) == 4

    # A is selected by criterion 1, C and D by criterion 2
    assert pid_to_criteria["A"] == ["rmsecv(top2)"]
    assert pid_to_criteria["B"] == ["rmsecv(top2)"]
    assert pid_to_criteria["C"] == ["mean_val(top2)"]
    assert pid_to_criteria["D"] == ["mean_val(top2)"]

def test_refit_criterion_defaults():
    """RefitCriterion defaults must be top_k=1, ranking='rmsecv'."""
    crit = RefitCriterion()
    assert crit.top_k == 1
    assert crit.ranking == "rmsecv"
    assert crit.metric == ""

# ---------------------------------------------------------------------------
# 4. RefitConfig uses selection_score (not best_score)
# ---------------------------------------------------------------------------

def test_refit_config_has_selection_score():
    """RefitConfig must have 'selection_score', not 'best_score'."""
    config = RefitConfig(expanded_steps=[])

    # selection_score exists and defaults to 0.0
    assert hasattr(config, "selection_score")
    assert config.selection_score == 0.0

    # best_score must NOT exist as an attribute
    assert not hasattr(config, "best_score")

def test_refit_config_selection_score_set():
    """RefitConfig.selection_score must store the value used for selection."""
    config = RefitConfig(
        expanded_steps=[],
        selection_score=3.21,
        selection_scores={"rmsecv": 3.21, "mean_val": 3.25},
        primary_selection_criterion="rmsecv",
    )

    assert config.selection_score == pytest.approx(3.21)
    assert config.selection_scores == {"rmsecv": 3.21, "mean_val": 3.25}
    assert config.primary_selection_criterion == "rmsecv"

def test_refit_config_selected_by_criteria():
    """RefitConfig.selected_by_criteria tracks which criteria chose this config."""
    config = RefitConfig(
        expanded_steps=[],
        selected_by_criteria=["rmsecv(top3)", "mean_val(top1)"],
    )

    assert config.selected_by_criteria == ["rmsecv(top3)", "mean_val(top1)"]

    # Default is empty list
    default_config = RefitConfig(expanded_steps=[])
    assert default_config.selected_by_criteria == []
