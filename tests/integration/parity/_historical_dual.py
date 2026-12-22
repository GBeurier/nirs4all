"""Read detached historical observations without a historical runtime in the test."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from nirs4all.pipeline.config.component_serialization import serialize_component
from nirs4all.pipeline.config.pipeline_config import PipelineConfigs

from . import _conformance_helpers as H
from ._oracle import compare, observe


@lru_cache
def _observations() -> dict[str, Any]:
    source = Path(__file__).with_name("fixtures") / "historical_dual_observations.json"
    data = json.loads(source.read_text(encoding="utf-8"))
    assert data["schema"] == 1 and data["sdk"] == "1.10.0"
    return data["cases"]


def archived_case(case: Any, *, repetition: bool = False) -> dict[str, Any]:
    key = f"historical-repetition:{case.name}" if repetition else case.name
    historical = _observations()[key]
    assert historical["identity"]["dataset_key"] == case.dataset_key
    assert historical["identity"]["metric_tolerances"] == case.metric_tolerances
    steps = PipelineConfigs._load_steps(case.pipeline)  # noqa: SLF001 - same authoring recipe as the archived run.
    recipe = serialize_component(PipelineConfigs._preprocess_steps(steps))  # noqa: SLF001
    canonical = json.dumps(recipe, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    assert hashlib.sha256(canonical).hexdigest() == historical["identity"]["recipe_sha256"]
    return historical


def final_test_row(historical: dict[str, Any]) -> dict[str, Any] | None:
    """Resolve the measured row using its discrete identity, never its score."""
    test = [row for row in historical["final_rows"] if row["partition"] == "test"]
    if not test:
        return None
    if winner := historical.get("direct_live_winner"):
        test = [row for row in test if (row["config_name"], row["model_name"]) == (winner["config_name"], winner["model_name"])]
    row, = test
    return row


def measured_test_points(historical: dict[str, Any]) -> dict[int, np.ndarray]:
    row = final_test_row(historical)
    if row is None or "sample_indices" not in row:
        return {}
    ids = row["sample_indices"]
    values = np.asarray(row["y_pred"], dtype=float).reshape(len(ids), -1)
    assert len(set(ids)) == len(ids)
    return dict(zip(ids, values, strict=True))


def assert_test_points(historical: dict[str, Any], dagml: Any, tol: float, *, winner_only: bool = False) -> None:
    measured = measured_test_points(historical)
    native = H._final_test_pred_by_sample(  # noqa: SLF001 - use the shared identity projection.
        dagml, config_name=dagml.best["config_name"] if winner_only else None,
    )
    assert set(measured) == set(native), (
        f"Final test identity differs: archive-only={sorted(measured.keys() - native.keys())[:10]}, "
        f"native-only={sorted(native.keys() - measured.keys())[:10]}"
    )
    if winner_only:
        assert measured
    if measured:
        samples = sorted(measured)
        np.testing.assert_allclose([native[s] for s in samples], [measured[s] for s in samples], atol=tol, rtol=0, equal_nan=False)


def assert_winner(historical: dict[str, Any], result: Any) -> None:
    row = final_test_row(historical)
    assert row is not None
    assert row["config_name"] and result.best["config_name"] == row["config_name"], (
        f"Selected variant differs: historical={row['config_name']!r}, current={result.best.get('config_name')!r}"
    )


def historical_metrics(historical: dict[str, Any]) -> tuple[dict[str, float], str]:
    row = final_test_row(historical)
    cv = historical["cv_best_score"]
    metrics = {"cv_best_score": cv} if cv is not None else {}
    if row is not None:
        measured = row.get("final_test_metrics") or {}
        metrics.update({key: measured[key] for key in ("accuracy", "rmse", "r2") if measured.get(key) is not None})
        if row.get("test_score") is not None:
            metrics["best_score"] = row["test_score"]
        metric = row["metric"]
    else:
        metric = historical["cv_winner_from_persisted_projection"]["metric"]
    if direct := historical.get("direct_live_observation"):
        metrics = direct["metrics"]
    return metrics, metric


def assert_result(historical: dict[str, Any], result: Any, case: Any, *, compare_primary: bool = True) -> None:
    """Retain the original model, metric and scalar tolerances on matching scopes."""
    metrics, metric_name = historical_metrics(historical)
    observed = observe(result, case.task)
    expected = {"models": historical["models"], "datasets": historical["datasets"], "metrics": metrics}
    tolerances = H._enforced_score_tolerances(case, expected, observed) if compare_primary else {}  # noqa: SLF001
    violations = compare(expected, {k: v for k, v in observed.items() if k != "num_predictions"}, tolerances)
    assert not violations, f"{case.name}: detached score/structure parity violated: {violations}"
    tolerance = max(case.metric_tolerances.values(), default=H._DEFAULT_SCORE_TOL)  # noqa: SLF001
    scalar_keys = ("best_score",) if case.task == "classification" else ("best_score", "rmse", "r2")
    for key in scalar_keys:
        assert H._close_or_both_nan(metrics.get(key, np.nan), observed["metrics"].get(key, np.nan), tolerance), (  # noqa: SLF001
            case.name, key, metrics.get(key), observed["metrics"].get(key), tolerance,
        )
    assert result.best["metric"] == metric_name
    assert set(historical["top_distinct_models_from_persisted_projection"]) == H._top_distinct_model_names(result, 5)  # noqa: SLF001
