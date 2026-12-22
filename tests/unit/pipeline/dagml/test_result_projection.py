"""Tests for DAG-ML ScoreSet to RunResult projection metadata."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import nirs4all.api  # noqa: F401 - initialize API exports before importing the result module
from nirs4all.pipeline.dagml.identity import IdentityMap
from nirs4all.pipeline.dagml.result import _project_operator_sweep, _scores_to_run_result, _select_operator_candidate


def _operator_sweep_score(metric: str, value: float) -> dict:
    return {
        "reports": [
            {
                "partition": partition,
                "fold_id": fold_id,
                "variant_id": "variant:base",
                "producer_node": "model:compat.0",
                "metrics": {metric: value},
            }
            for partition, fold_id in (
                ("validation", "fold0"),
                ("validation", "avg"),
                ("final", None),
                ("test", None),
            )
        ]
    }


def test_native_selection_uses_sample_oof_only_and_breaks_ties_in_expansion_order() -> None:
    scores = [_operator_sweep_score("rmse", 1 if i in (2, 10) else 5) for i in range(12)]
    for i, score in enumerate(scores):
        for report in score["reports"]:
            if report["partition"] != "validation":
                report["metrics"]["rmse"] = float(i)
        score["reports"].insert(0, {**score["reports"][1], "level": "group", "metrics": {"rmse": float(i)}})
    assert int(_select_operator_candidate(scores, "rmse")["selected_candidate_id"]) == 2


@pytest.mark.parametrize("error", ["no_validation", "multiple_folds", "duplicate_avg", "nonfinite", "mixed_producers"])
def test_operator_selection_refuses_ambiguous_evidence(error: str) -> None:
    score = _operator_sweep_score("rmse", 1)
    reports = score["reports"]
    if error == "no_validation":
        del reports[:2]
    elif error == "multiple_folds":
        reports[1]["fold_id"] = "fold1"
    elif error == "duplicate_avg":
        reports.append(dict(reports[1]))
    elif error == "nonfinite":
        reports[1]["metrics"]["rmse"] = np.nan
    else:
        reports[1]["producer_node"] = "different"
    with pytest.raises(ValueError, match="validation"):
        _select_operator_candidate([score], "rmse")


def test_operator_sweep_maximizes_regression_r2() -> None:
    result = _project_operator_sweep(
        [
            (_operator_sweep_score("r2", 0.1), "low-r2"),
            (_operator_sweep_score("r2", 0.9), "high-r2"),
        ],
        "dataset",
        "r2",
        "regression",
        False,
        ["low-r2", "high-r2"],
    )

    assert result.best["model_name"] == "high-r2"


def test_operator_sweep_minimizes_classification_log_loss() -> None:
    result = _project_operator_sweep(
        [
            (_operator_sweep_score("log_loss", 0.9), "high-loss"),
            (_operator_sweep_score("log_loss", 0.1), "low-loss"),
        ],
        "dataset",
        "log_loss",
        "classification",
        True,
        ["high-loss", "low-loss"],
    )

    assert result.best["model_name"] == "low-loss"


def test_projection_keeps_task_metrics_and_native_variant_identity_without_rewriting_raw_scores() -> None:
    from copy import deepcopy

    scores = {"reports": [
        {"partition": partition, "fold_id": fold, "variant_id": "variant:base", "producer_node": "model",
         "metrics": {"rmse": value, "rmse:y": value, "accuracy": 1.0, "accuracy:y": 1.0, "custom_metric": 3.0}}
        for partition, fold, value in [("validation", "fold0", 0.4), ("final", None, 0.1), ("test", None, 0.2)]
    ]}
    scores["reports"].append({
        **scores["reports"][0], "variant_id": "variant:other",
        "metrics": {**scores["reports"][0]["metrics"], "rmse": 0.7, "rmse:y": 0.7},
    })
    original = deepcopy(scores)
    with _scores_to_run_result(
        scores, "dataset", "Ridge", config_name="user_refit", producer="model",
        variant_config_names={"variant:base": "user_refit", "variant:other": "user_refit_refit"},
    ) as result:
        rows = result.predictions.filter_predictions(load_arrays=True)
        assert {row["config_name"] for row in rows} == {"user_refit", "user_refit_refit"}
        origins = [(row, row["result_metadata"]["dagml_projection"]) for row in rows]
        primary = [(row, origin) for row, origin in origins if origin["variant_id"] == "variant:base"]
        assert {row["partition"] for row, _ in primary} == {"train", "val", "test"}
        assert {(row["dataset_name"], origin["config_name"], origin["variant_id"], origin["producer_node"]) for row, origin in primary} == {
            ("dataset", "user_refit", "variant:base", "model"),
        }
        collision = [(row, origin) for row, origin in origins if row["config_name"] == "user_refit_refit"]
        assert {origin["variant_id"] for _, origin in collision} == {"variant:base", "variant:other"}
        assert len({row["id"] for row in rows}) == len(rows)
        reports = {(item["variant_id"], item["partition"], item["fold_id"]): item for item in original["reports"]}
        for row, origin in origins:
            for partition, block in row["scores"].items():
                link = origin["score_provenance"][partition]
                assert link["variant_id"] == origin["variant_id"]
                assert link["producer_node"] == "model"
                report = reports[link["variant_id"], link["partition"], link.get("fold_id")]
                assert "accuracy" not in block and "accuracy:y" not in block
                assert block["custom_metric"] == 3.0
                assert block["rmse"] == block["rmse:y"] == report["metrics"]["rmse"]
        assert scores == original
        assert result._dagml_score_set is scores


def test_classification_projection_does_not_publish_regression_metrics() -> None:
    scores: dict[str, Any] = {"reports": [{"partition": "validation", "fold_id": "fold0", "variant_id": "variant:base",
                            "metrics": {"accuracy": 0.8, "balanced_accuracy": 0.7, "rmse": 0.3, "rmse:y": 0.3}}]}
    result = _scores_to_run_result(scores, "dataset", "Classifier", metric="accuracy", task_type="multiclass_classification")
    for row in result.predictions.filter_predictions(load_arrays=True):
        assert row["scores"]["val"] == {"accuracy": 0.8, "balanced_accuracy": 0.7}
    assert scores["reports"][0]["metrics"]["rmse"] == 0.3
    result.close()


def test_cv_only_projection_keeps_fold_test_and_native_test_ensembles() -> None:
    """A test cohort measured by CV estimators remains visible without a refit."""
    reports = [
        {"producer_node": "model", "partition": partition, "fold_id": fold,
         "variant_id": None if fold in {"avg", "w_avg"} else "variant:base",
         "metrics": {"rmse": value}}
        for partition, fold, value in [
            ("validation", "fold0", 1.0), ("validation", "fold1", 3.0),
            ("validation", "avg", 2.0),
            ("test", "fold0", 1.5), ("test", "fold1", 2.5),
            ("test", "avg", 1.8), ("test", "w_avg", 1.6),
        ]
    ]
    result = _scores_to_run_result({"reports": reports}, "dataset", "Ridge", producer="model")
    rows = result.predictions.filter_predictions()
    by_key = {(row["fold_id"], row["partition"]): row for row in rows}
    assert {("0", "test"), ("1", "test"), ("avg", "test"), ("w_avg", "test")} <= by_key.keys()
    assert by_key[("0", "test")]["test_score"] == 1.5
    assert by_key[("avg", "test")]["test_score"] == 1.8
    assert by_key[("w_avg", "test")]["test_score"] == 1.6
    assert by_key[("avg", "val")]["val_score"] == 2.0
    result.close()


def test_producer_projection_never_pairs_another_models_prediction_arrays() -> None:
    """Two equally sized producer outputs must retain their own arrays and scores."""
    reports = []
    frames = []
    for producer, values, rmse in [("branch:0", [[1.0], [2.0]], 0.0), ("branch:1", [[11.0], [12.0]], 10.0)]:
        reports.append({"producer_node": producer, "partition": "validation", "fold_id": "fold0", "variant_id": "variant:base", "metrics": {"rmse": rmse}})
        frames.append({
            "node_id": producer,
            "predictions": [{"producer_node": producer, "partition": "validation", "fold_id": "fold0", "sample_ids": ["s0", "s1"], "values": values, "target_names": ["y"]}],
            "regression_targets": [{"level": "sample", "unit_ids": [{"level": "sample", "id": "s0"}, {"level": "sample", "id": "s1"}], "values": [[1.0], [2.0]], "target_names": ["y"]}],
        })
    scores = {"reports": reports}
    identity = IdentityMap("test", (), {"s0": 0, "s1": 1}, {0: "s0", 1: "s1"})
    for producer in ("branch:0", "branch:1"):
        result = _scores_to_run_result(scores, "dataset", producer, producer=producer, results=frames, identity=identity)
        row = result.predictions.filter_predictions(fold_id="0", partition="val", load_arrays=True)[0]
        observed_rmse = np.sqrt(np.mean((row["y_true"] - row["y_pred"]) ** 2))
        assert observed_rmse == row["val_score"]
        assert result._dagml_score_set is scores
        result.close()


def test_outer_view_keeps_inner_reports_in_canonical_scores_without_public_fold_rows() -> None:
    scores = {"reports": [
        {"producer_node": "base", "partition": "validation", "fold_id": fold, "variant_id": "variant:base", "metrics": {"rmse": 1.0}}
        for fold in ("fold0", "fold0.inner.fold0", "fold0.inner.fold1")
    ]}
    result = _scores_to_run_result(scores, "dataset", "base", producer="base", report_fold_ids={"fold0"})
    assert {row["fold_id"] for row in result.predictions.filter_predictions()} == {"0"}
    assert result._dagml_score_set is scores
    assert len(result._dagml_score_set["reports"]) == 3
    result.close()


def test_scores_to_run_result_carries_native_node_results_for_attestation_audit() -> None:
    scores = {
        "reports": [
            {
                "partition": "validation",
                "fold_id": "fold0",
                "variant_id": "variant:base",
                "producer_node": "model:compat.0",
                "metrics": {"rmse": 1.0},
            }
        ]
    }
    node_results = [
        {
            "lineage": {
                "node_id": "model:compat.0",
                "phase": "FIT_CV",
                "loss_attestations": [{"loss_id": "example.loss@1"}],
            }
        }
    ]

    result = _scores_to_run_result(
        scores,
        "dataset:test",
        "TinyModel",
        results=node_results,
    )

    assert result._dagml_node_results == node_results  # noqa: SLF001


def test_scores_to_run_result_carries_variant_node_results_for_attestation_audit() -> None:
    scores = {
        "reports": [
            {
                "partition": "validation",
                "fold_id": "fold0",
                "variant_id": "variant:base",
                "producer_node": "model:compat.0",
                "metrics": {"rmse": 1.0},
            }
        ]
    }
    variant_frames: dict[str, list[dict[str, Any]]] = {
        "variant:base": [
            {
                "lineage": {
                    "node_id": "model:compat.0",
                    "phase": "FIT_CV",
                    "loss_attestations": [{"loss_id": "example.loss@1"}],
                }
            }
        ],
        "variant:loser": [
            {
                "lineage": {
                    "node_id": "model:compat.0",
                    "phase": "FIT_CV",
                    "loss_attestations": [],
                }
            }
        ],
    }

    result = _scores_to_run_result(
        scores,
        "dataset:test",
        "TinyModel",
        results_by_variant=variant_frames,
    )

    assert result._dagml_node_results == [  # noqa: SLF001
        *variant_frames["variant:base"],
        *variant_frames["variant:loser"],
    ]


def test_scores_to_run_result_preserves_portable_methods_single_variant_oof_average() -> None:
    """Methods keeps its sole concrete variant id on the terminal avg report."""

    scores = {
        "reports": [
            {
                "partition": "validation",
                "fold_id": "fold0",
                "variant_id": "variant:base",
                "producer_node": "model:compat.0",
                "metrics": {"rmse": 1.0},
            },
            {
                "partition": "validation",
                "fold_id": "fold1",
                "variant_id": "variant:base",
                "producer_node": "model:compat.0",
                "metrics": {"rmse": 3.0},
            },
            {
                "partition": "validation",
                "fold_id": "avg",
                "variant_id": "variant:base",
                "producer_node": "model:compat.0",
                "metrics": {"rmse": 2.0},
            },
        ]
    }

    result = _scores_to_run_result(scores, "dataset:test", "MethodsPLS")

    avg_rows = [
        row
        for row in result.filter(load_arrays=False)
        if row.get("fold_id") in {"avg", "w_avg"} and row.get("partition") == "val"
    ]
    assert len(avg_rows) == 1
    assert {row["val_score"] for row in avg_rows} == {2.0}
    assert result.cv_best_score == 2.0


def test_terminal_group_score_wins_without_replacing_sample_oof_score() -> None:
    """Repetition vote projects group-grain terminal evidence, not row-grain fallback."""

    scores = {
        "reports": [
            {
                "partition": "validation",
                "fold_id": "fold0",
                "variant_id": "variant:base",
                "producer_node": "model:compat.0",
                "level": "sample",
                "metrics": {"accuracy": 0.75},
            },
            {
                "partition": "validation",
                "fold_id": "avg",
                "variant_id": "variant:base",
                "producer_node": "model:compat.0",
                "level": "sample",
                "metrics": {"accuracy": 0.75},
            },
            {
                "partition": "test",
                "fold_id": None,
                "variant_id": "variant:base",
                "producer_node": "model:compat.0",
                "level": "sample",
                "metrics": {"accuracy": 0.50},
            },
            {
                "partition": "test",
                "fold_id": None,
                "variant_id": "variant:base",
                "producer_node": "model:compat.0",
                "level": "group",
                "metrics": {"accuracy": 1.0},
            },
            {
                "partition": "final",
                "fold_id": None,
                "variant_id": "variant:base",
                "producer_node": "model:compat.0",
                "level": "group",
                "metrics": {"accuracy": 1.0},
            },
        ]
    }

    result = _scores_to_run_result(
        scores,
        "dataset:test",
        "VoteClassifier",
        metric="accuracy",
        task_type="classification",
    )

    assert result.cv_best_score == 0.75
    assert result.best_accuracy == 1.0


def test_partial_truth_keeps_ordered_masks_in_direct_and_aggregate_rows() -> None:
    """One observed zero and one missing value must remain distinguishable."""
    import pytest

    identity = IdentityMap("test", (), {"a": 0, "b": 1}, {0: "a", 1: "b"})
    report = {"producer_node": "model", "partition": "validation", "fold_id": "fold0", "variant_id": "variant:base", "metrics": {"rmse": 1.0}}
    block = {"producer_node": "model", "partition": "validation", "fold_id": "fold0", "values": [[1.0], [5.0]], "target_names": ["water"]}
    units = [{"level": "sample", "id": name} for name in ("b", "a")]
    target = {"level": "sample", "unit_ids": units, "values": [[777.0], [0.0]], "target_names": ["water"], "validity_masks": [[False], [True]]}
    formats: list[tuple[str, dict[str, Any]]] = [
        ("predictions", {"sample_ids": ["a", "b"]}),
        ("aggregated_predictions", {"level": "sample", "unit_ids": units[::-1]}),
    ]
    for key, fields in formats:
        direct = {**target, "unit_ids": units[::-1], "values": [[0.0], [777.0]], "validity_masks": [[True], [False]]}
        frame = {key: [{**block, **fields}], "regression_targets": [direct if key == "predictions" else target]}
        with _scores_to_run_result({"reports": [report]}, "dataset", "model", producer="model", results=[frame], identity=identity) as result:
            row, = result.predictions.filter_predictions(fold_id="0", partition="val", load_arrays=True)
            np.testing.assert_array_equal(row["y_true"], [0.0, np.nan])
            np.testing.assert_array_equal(row["y_pred"], [1.0, 5.0])
            assert row["val_score"] == 1.0
            projected = row["result_metadata"]["dagml_projection"]
            assert projected["target_names"] == ["water"]
            assert projected["validity_masks"] == [True, False]
            assert target["values"] == [[777.0], [0.0]]
            assert target["validity_masks"] == [[False], [True]]
            with pytest.raises(ValueError, match="partial targets"):
                result.predictions._get_rank_score(row, "rmse", "val", "val_score", by_repetition="y")


def test_stacking_probability_port_neither_overwrites_labels_nor_consumes_truth() -> None:
    """The native classifier emits a label and a feature vector for each partition."""
    from nirs4all.pipeline.dagml.result import _index_sample_blocks

    predictions, targets = [], []
    for part, sample, label in [("validation", "a", 0), ("train", "b", 1)]:
        common = {"producer_node": "model", "partition": part, "fold_id": "fold0", "sample_ids": [sample]}
        predictions.append({**common, "producer_port": "oof", "values": [[label]], "target_names": ["class"]})
        predictions.append({**common, "producer_port": "proba", "values": [[0.4, 0.6]], "target_names": ["0", "1"]})
        targets.append({"level": "sample", "unit_ids": [{"level": "sample", "id": sample}], "values": [[label]], "target_names": ["class"]})
    index = _index_sample_blocks([{"predictions": predictions, "regression_targets": targets}])
    for i, part in enumerate(("validation", "train")):
        block, target = index[("model", part, "fold0")]
        assert block["producer_port"] == "oof"
        assert target == targets[i]
