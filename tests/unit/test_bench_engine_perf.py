"""Unit coverage for the legacy-vs-dag-ml performance gate helpers."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
from types import ModuleType

import pytest


def _load_bench_module() -> ModuleType:
    script = Path(__file__).resolve().parents[2] / "scripts" / "bench_engine_perf.py"
    spec = importlib.util.spec_from_file_location("bench_engine_perf", script)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_ratio_summary_and_gates_detect_perf_regression() -> None:
    module = _load_bench_module()
    results = {
        "pls_small": {
            "legacy": {
                "wall_s_median": 2.0,
                "peak_rss_mb_median": 100.0,
                "best_score": 0.12,
                "num_predictions": 9,
            },
            "dag-ml": {
                "wall_s_median": 3.0,
                "peak_rss_mb_median": 130.0,
                "best_score": 0.20,
                "num_predictions": 9,
            },
        }
    }

    ratios = module._ratio_summary(results)

    assert ratios == {
        "pls_small": {
            "wall": 1.5,
            "rss": 1.3,
            "score_delta_abs": 0.08000000000000002,
            "predictions_delta_abs": 0,
        }
    }
    assert module._check_ratio_gates(
        ratios,
        max_wall_ratio=1.25,
        max_rss_ratio=1.5,
        max_score_delta=0.1,
    ) == ["pls_small: dag-ml/legacy wall ratio 1.5 > 1.25"]


def test_ratio_summary_marks_unavailable_comparisons() -> None:
    module = _load_bench_module()
    results = {
        "pls_small": {
            "legacy": {"error": "failed", "runs": []},
            "dag-ml": {"wall_s_median": 1.0, "peak_rss_mb_median": 1.0, "best_score": None},
        }
    }

    ratios = module._ratio_summary(results)

    assert ratios["pls_small"] == {
        "wall": None,
        "rss": None,
        "score_delta_abs": None,
        "predictions_delta_abs": None,
    }
    assert module._check_ratio_gates(
        ratios,
        max_wall_ratio=1.0,
        max_rss_ratio=None,
        max_score_delta=None,
    ) == ["pls_small: dag-ml/legacy wall ratio unavailable"]


def test_json_payload_is_strict_json_serializable() -> None:
    module = _load_bench_module()
    args = argparse.Namespace(
        cases=["pls_small"],
        engines=["legacy", "dag-ml"],
        repeats=1,
        python="/usr/bin/python3",
        max_wall_ratio=1.25,
        max_rss_ratio=1.5,
        max_score_delta=None,
    )
    payload = module._json_payload(
        cases={"pls_small": {"legacy": {"best_score": None}, "dag-ml": {"best_score": None}}},
        ratios={"pls_small": {"wall": 0.75, "rss": 1.0, "score_delta_abs": None, "predictions_delta_abs": 0}},
        args=args,
    )

    rendered = json.dumps(payload, allow_nan=False)

    assert '"ratios"' in rendered
    assert payload["metadata"]["max_wall_ratio"] == 1.25


def test_dagml_engine_verification_accepts_native_result() -> None:
    module = _load_bench_module()
    results = {
        "pls_small": {
            "dag-ml": {
                "runs": [
                    {
                        "engine_requested": "dag-ml",
                        "engine_verified": True,
                        "engine_evidence": {
                            "is_dagml_result": True,
                            "per_dataset_engine_tags": ["dag-ml"],
                            "fallback_diagnostics": [],
                        },
                    }
                ]
            }
        }
    }

    assert module._check_engine_verification(results) == []


def test_dagml_engine_verification_rejects_fallback_diagnostic() -> None:
    module = _load_bench_module()
    results = {
        "pls_small": {
            "dag-ml": {
                "runs": [
                    {
                        "engine_requested": "dag-ml",
                        "engine_verified": True,
                        "engine_evidence": {
                            "is_dagml_result": False,
                            "per_dataset_engine_tags": [],
                            "fallback_diagnostics": ["unsupported shape"],
                        },
                    }
                ]
            }
        }
    }

    assert module._check_engine_verification(results) == ["pls_small: dag-ml engine verification failed for repeats [1]"]


def test_dagml_engine_verification_rejects_missing_child_signal() -> None:
    module = _load_bench_module()
    results = {"pls_small": {"dag-ml": {"runs": [{"engine_requested": "dag-ml"}]}}}

    assert module._check_engine_verification(results) == ["pls_small: dag-ml engine verification failed for repeats [1]"]


def test_canonical_oof_scores_samples_once_and_accepts_column_targets() -> None:
    module = _load_bench_module()
    rows = [
        {"partition": "val", "fold_id": "0", "sample_indices": [0, 1], "y_true": [[0.0], [1.0]], "y_pred": [1.0, 1.0]},
        {"partition": "val", "fold_id": "1", "sample_indices": [0], "y_true": [[0.0]], "y_pred": [-1.0]},
    ]
    assert module._canonical_oof_rmse(rows) == 0.0
    rows[1]["y_true"] = [2.0]
    with pytest.raises(ValueError, match="inconsistent targets"):
        module._canonical_oof_rmse(rows)
    with pytest.raises(ValueError, match="OOF sample evidence"):
        module._canonical_oof_rmse([])


def test_benchmark_child_timeout_is_a_failed_result(monkeypatch) -> None:
    import subprocess

    module = _load_bench_module()

    def timeout(*args, **kwargs):
        assert kwargs["timeout"] == 0.25
        raise subprocess.TimeoutExpired(args[0], 0.25)

    monkeypatch.setattr(module.subprocess, "run", timeout)
    assert module._run_child("pls_small", "dag-ml", "python", timeout=0.25)["error"] == "child exceeded 0.25 seconds"


def test_heldout_gate_rejects_missing_or_changed_predictions() -> None:
    module = _load_bench_module()
    results = {"pls_small": {
        "legacy": {"runs": [{"test_predictions": [1.0, 2.0]}]},
        "dag-ml": {"runs": [{"test_predictions": []}, {"test_predictions": [1.0, 2.1]}]},
    }}
    failures = module._check_heldout_predictions(results, 1e-5)
    assert len(failures) == 2
    assert "evidence missing" in failures[0]
    assert "difference exceeds" in failures[1]


def test_prediction_row_counts_do_not_replace_scientific_evidence() -> None:
    module = _load_bench_module()
    assert module._check_ratio_gates(
        {"pls_small": {"wall": 0.5, "rss": 1.0, "score_delta_abs": 0.0, "predictions_delta_abs": 100}},
        max_wall_ratio=1.5, max_rss_ratio=1.5, max_score_delta=1e-5,
    ) == []


@pytest.fixture(scope="module")
def native_pls_child() -> dict[str, object]:
    import sys

    module = _load_bench_module()
    with pytest.MonkeyPatch.context() as environment:
        environment.setenv("N4A_ENGINE", "legacy")
        child = module._run_child("pls_small", "dag-ml", sys.executable)
    assert "error" not in child, child
    return child


def test_unavailable_historical_child_cannot_pass_active_performance_gates(native_pls_child):
    import sys

    module = _load_bench_module()
    reference = module._run_child("pls_small", "legacy", sys.executable)
    assert "requires both --reference-checkout and --reference-python" in reference["error"]
    assert "engine_observed" not in reference and "test_predictions" not in reference
    candidate = {
        "wall_s_median": native_pls_child["wall_s"], "peak_rss_mb_median": native_pls_child["peak_rss_mb"],
        "best_score": native_pls_child["best_score"], "num_predictions": native_pls_child["num_predictions"],
    }
    ratios = module._ratio_summary({"pls_small": {"legacy": reference, "dag-ml": candidate}})
    assert module._check_ratio_gates(ratios, max_wall_ratio=1.25, max_rss_ratio=1.5, max_score_delta=1e-5) == [
        "pls_small: dag-ml/legacy wall ratio unavailable",
        "pls_small: dag-ml/legacy RSS ratio unavailable",
        "pls_small: absolute canonical OOF RMSE delta unavailable",
    ]


def test_reference_requires_separate_checkout_and_interpreter(tmp_path):
    import sys

    module = _load_bench_module()
    checkout = Path(module.__file__).resolve().parents[1]
    result = module._run_child("pls_small", "legacy", sys.executable, reference_checkout=checkout, reference_python=sys.executable)
    assert "requires a separate checkout" in result["error"]
    for inputs in ({"reference_checkout": tmp_path}, {"reference_python": sys.executable}):
        result = module._run_child("pls_small", "legacy", sys.executable, **inputs)
        assert "requires both" in result["error"]


@pytest.mark.bench
def test_reference_child_runs_the_private_oracle_without_public_engine_selection(monkeypatch):
    """Run this node only with the dedicated 1.10.0 checkout and interpreter."""
    import sys

    checkout = os.environ.get("N4A_BENCH_REFERENCE_CHECKOUT")
    interpreter = os.environ.get("N4A_BENCH_REFERENCE_PYTHON")
    if not checkout and not interpreter:
        pytest.skip("Dedicated benchmark lane requires the SDK 1.10.0 checkout and interpreter")
    assert checkout and interpreter, "Both historical benchmark inputs are required"

    module = _load_bench_module()
    monkeypatch.setenv("N4A_ENGINE", "dag-ml")
    reference = module._run_child("pls_small", "legacy", sys.executable, reference_checkout=checkout, reference_python=interpreter)
    assert "error" not in reference, reference
    assert reference["engine_observed"] == "legacy"
    assert reference["engine_evidence"]["is_dagml_result"] is False
    assert reference["engine_evidence"]["entry_point"] == "tests._legacy_oracle"
    assert len(reference["test_predictions"]) == 16
    assert reference["runtime"]["sdk_version"] == "1.10.0"
    assert Path(reference["runtime"]["checkout"]) == Path(checkout).resolve()
    assert Path(reference["runtime"]["python"]) == Path(interpreter).absolute()


def test_small_public_native_child_checks_execution_and_scoped_predictions(native_pls_child):
    import numpy as np
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import MinMaxScaler

    child = native_pls_child
    assert child["engine_requested"] == child["engine_observed"] == "dag-ml"
    assert child["engine_verified"] is True
    assert child["engine_evidence"] == {
        "per_dataset_engine_tags": ["dag-ml"],
        "entry_point": "nirs4all.api.run",
        "is_dagml_result": True,
        "fallback_diagnostics": [],
    }
    assert len(child["test_predictions"]) == 16
    assert child["cv_score_semantics"] == "rmse_after_mean_prediction_per_unique_sample"
    assert abs(child["best_score"] - child["reported_cv_score"]) <= 1e-5

    rng = np.random.default_rng(2026)
    x = rng.normal(0.5, 0.1, size=(80, 50))
    y = x[:, :5].sum(axis=1) + rng.normal(0, 0.05, size=len(x))
    x, y = x.astype(np.float32), y.astype(np.float32)
    expected = make_pipeline(MinMaxScaler(), PLSRegression(n_components=3)).fit(x[:64], y[:64]).predict(x[64:])
    np.testing.assert_allclose(child["test_predictions"], np.ravel(expected), atol=1e-5, rtol=0)
