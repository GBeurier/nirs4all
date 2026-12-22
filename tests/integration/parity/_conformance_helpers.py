"""Shared dataset, execution and numerical contracts for SDK conformance.

The live SDK runs the declared DAG-ML pipeline. The comparison suite reads
frozen reference observations through ``_historical_dual``. An independent
boundary test also checks which recipes the public execution API refuses.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np

import nirs4all
from nirs4all.data import DatasetConfigs
from nirs4all.pipeline.dagml.rt import RtError

from ._datasets import dataset_path
from ._registry import PipelineCase

# Engine-parity standard used across the parity registry (e.g.
# baseline_vertical_slice records rmse/r2 tol 1e-3): absorbs sklearn-vs-Rust PLS
# float noise (~7e-6 on rmse/r2) while still catching real divergence. Applied
# to a case's enforced metrics when it declares no explicit metric_tolerances.
_DEFAULT_SCORE_TOL = 1e-3

# Per-sample y_pred tolerance. Measured cross-engine PLS noise is ~1.1e-4, and a
# y_processing-inverse pipeline reaches ~6e-4; 1e-3 sits safely above both while
# still catching the ~1e-1..1e0 divergences the stochastic/augmentation cases show.
_DEFAULT_YPRED_TOL = 1e-3

def make_dataset(case: PipelineCase) -> DatasetConfigs:
    """Resolve a case's ``dataset_key`` + ``dataset_kwargs`` into a ``DatasetConfigs``.

    Match the dataset configuration used to capture reference observations.
    """
    return DatasetConfigs(dataset_path(case.dataset_key), **case.dataset_kwargs)


def _run_dagml_leg(case: PipelineCase, dataset: DatasetConfigs) -> tuple[Any, bool]:
    """Return the public result and engine identity, or a structured runtime refusal."""
    try:
        dagml = nirs4all.run(
            pipeline=case.pipeline,
            dataset=dataset,
            verbose=0,
            engine="dag-ml",
        )
    except RtError as exc:
        return exc, False
    return dagml, bool(cast(Any, dagml)._is_dagml_engine())  # noqa: SLF001


def dagml_native_status(case: PipelineCase, dataset: DatasetConfigs) -> bool:
    """Check the live engine independently of the frozen parity comparison."""
    _result, native = _run_dagml_leg(case, dataset)
    return native


def _enforced_score_tolerances(case: PipelineCase, gold: dict[str, Any], obs: dict[str, Any]) -> dict[str, float]:
    """The metric→tolerance map ACTUALLY enforced for ``case`` against this pair of observations.

    Layers:

    * A case's own :attr:`PipelineCase.metric_tolerances` wins verbatim — it
      encodes case-author intent (e.g. enforce r2 AND rmse at 1e-3). Those cases
      always have a test set, so the metrics exist.
    * Otherwise the DEFAULT primary metric (``rmse`` / ``accuracy``) is enforced
      at :data:`_DEFAULT_SCORE_TOL` when present in BOTH observations.
    * A no-test-set shape (``rep_to_sources`` / ``rep_to_pp``) produces no final
      ``rmse`` (``best_score`` is NaN) on EITHER engine, so the primary drops out.
      Rather than fall to a STRUCTURE-ONLY pass (which masks a real score
      divergence), enforce ``cv_best_score`` — the only score these shapes produce
      — when it is present in both. This SURFACES the rep OOF-aggregation
      divergence (legacy concatenates overlapping rep folds; dag-ml aggregates the
      OOF differently) instead of hiding it. Cases where dag-ml is authoritative
      can then be moved to an explicit passing non-equivalence assertion instead
      of silently passing structure-only.
    """
    if case.metric_tolerances:
        return dict(case.metric_tolerances)
    primary = "accuracy" if case.task == "classification" else "rmse"
    gold_metrics = gold.get("metrics", {})
    obs_metrics = obs.get("metrics", {})
    if primary in gold_metrics and primary in obs_metrics:
        return {primary: _DEFAULT_SCORE_TOL}
    if "cv_best_score" in gold_metrics and "cv_best_score" in obs_metrics:
        return {"cv_best_score": _DEFAULT_SCORE_TOL}
    return {}


def assert_native_score_evidence(dagml: Any) -> None:
    """Require measured partition evidence, including explicit host projections."""
    rows = dagml.predictions.filter_predictions(load_arrays=True)
    assert rows, "native run must expose scored predictions"
    for row in rows:
        partition = row["partition"]
        metadata = row["result_metadata"]
        host_projection = metadata.get("dagml_host_projection")
        if host_projection is not None:
            assert host_projection["executor"] == "python"
            source = host_projection["score_provenance"][partition]
            assert source["purpose"] == "measurement"
            assert partition in row["scores"]
            assert row[f"{partition}_score"] is not None
            if row.get("metric") == "rmse" and len(row.get("y_pred", [])):
                targets = np.asarray(row["y_true"], dtype=float).ravel()
                predictions = np.asarray(row["y_pred"], dtype=float).ravel()
                assert targets.shape == predictions.shape
                observed = float(np.sqrt(np.mean((targets - predictions) ** 2)))
                assert abs(observed - row[f"{partition}_score"]) <= 1e-4
            continue

        provenance = metadata["dagml_projection"]
        source = provenance["score_provenance"][partition]
        aggregate_evidence = row["result_metadata"].get("aggregate_evidence")
        if aggregate_evidence is not None:
            assert aggregate_evidence["selection_score"] is False
            assert aggregate_evidence["source_prediction_id"] is not None
            assert source["derived_by"] == "nirs4all.data.Predictions.aggregate"
        assert source["purpose"] == "measurement"
        assert partition in row["scores"]
        assert row[f"{partition}_score"] is not None
        base_fold_id = str(row["fold_id"]).removesuffix("_agg")
        if base_fold_id != "final":
            # CV now exposes each fold's train/validation/test measurements and
            # the corresponding average and weighted-average presentations.
            assert partition in {"train", "val", "test"}
            assert source["partition"] == {"train": "train", "val": "validation", "test": "test"}[partition]
        else:
            assert partition in {"train", "test"}
            assert source["partition"] == ("final" if partition == "train" else "test")
            if row["val_score"] is not None:
                assert provenance["score_provenance"]["val"]["purpose"] == "model_selection"
        # Where direct regression arrays exist, the displayed measurement must
        # be their actual error. Group-grain classification requires its vote
        # protocol and is checked by its dedicated owner-level oracle tests.
        if row.get("metric") == "rmse" and len(row.get("y_pred", [])):
            targets = np.asarray(row["y_true"], dtype=float).ravel()
            predictions = np.asarray(row["y_pred"], dtype=float).ravel()
            assert targets.shape == predictions.shape
            observed = float(np.sqrt(np.mean((targets - predictions) ** 2)))
            assert abs(observed - row[f"{partition}_score"]) <= 1e-4


def _close_or_both_nan(a: float, b: float, tol: float) -> bool:
    """Floats are equal for parity if both NaN (a no-score metric) or within ``tol``."""
    if np.isnan(a) and np.isnan(b):
        return True
    return bool(abs(a - b) <= tol)


def _top_distinct_model_names(result: Any, n: int) -> set[Any]:
    """Return the model classes of the top ``n`` distinct models.

    ``RunResult.top(n)`` ranks prediction rows, not model classes. A CV-only
    result can therefore spend all ``n`` slots on different folds and aggregate
    rows from the same few models. Grouping first keeps each model's best-ranked
    row, so the structural comparison is independent of fold multiplicity.
    """
    return {row.get("model_name") for row in result.top(1, group_by="model_name")[:n]}


def _final_test_pred_by_sample(result: Any, config_name: str | None = None) -> dict[int, np.ndarray]:
    """Map sample-id → final-(test) y_pred for a result, keyed by sample (not row).

    Matching by ``sample_indices`` (not row position) is the dag-ml invariant:
    joins are keyed by identity. Rows with no ``y_pred`` array or no
    ``sample_indices`` (score-only refit rows for shapes that collapse samples,
    e.g. aggregation) contribute nothing — the caller then sees no common
    samples and skips, which is correct.

    ``config_name`` scopes the map to ONE variant's final/test row: a multi-model
    ``{"model": {"_or_": [...]}}`` run that refits the winner ONLY on dag-ml but
    refits EVERY model on legacy has TWO final/test rows on legacy (winner +
    loser), and the loser's row would overwrite the winner's per sample (the map
    is keyed by sample-id, last-row-wins). Filtering to the winner's
    ``config_name`` compares the WINNER on both engines instead of legacy's loser
    vs dag-ml's winner. ``None`` (the default) keeps the all-rows behavior the
    standard parity path uses.
    """
    by_sample: dict[int, np.ndarray] = {}
    for row in result.predictions.filter_predictions(partition="test", fold_id="final"):
        if config_name is not None and row.get("config_name") != config_name:
            continue
        y_pred = row.get("y_pred")
        sample_indices = row.get("sample_indices")
        if y_pred is None or sample_indices is None:
            continue
        arr = np.asarray(y_pred, dtype=float)
        if arr.size == 0 or len(sample_indices) == 0:
            continue
        # Per-sample rows: y_pred is (n_samples,) or (n_samples, n_targets); index by row.
        flat = arr.reshape(len(sample_indices), -1) if arr.ndim > 1 else arr.reshape(-1, 1)
        if flat.shape[0] != len(sample_indices):
            continue
        for sid, vec in zip(sample_indices, flat, strict=True):
            by_sample[int(sid)] = vec
    return by_sample


def assert_same_winner(legacy: Any, dagml: Any, case: PipelineCase) -> None:
    """Assert both engines selected the SAME winning variant (by ``config_name``).

    Load-bearing guard for a relaxed-tolerance case: a relaxed per-sample y_pred
    tolerance is only justified when the engines agree on WHICH variant won (same
    config → same model shape, the delta is pure cross-engine float noise). If the
    winners differ, the relaxed tolerance would mask a real SELECTION divergence,
    so this must fail first. ``config_name`` is the stable cross-engine winner id
    (workspace-only fields like ``config_path`` / ``pipeline_uid`` are empty on a
    dag-ml run and must not be used).
    """
    legacy_cfg = legacy.best.get("config_name")
    dagml_cfg = dagml.best.get("config_name")
    assert legacy_cfg and legacy_cfg == dagml_cfg, (
        f"{case.name}: engines selected DIFFERENT winners — legacy config_name={legacy_cfg!r} "
        f"dag-ml config_name={dagml_cfg!r}; a relaxed y_pred tolerance is not justified across a selection split"
    )


def native_winner_split_is_a_tie(legacy: Any, dagml: Any, case: PipelineCase, *, rel: float = 1e-6) -> bool:
    """Whether the engines picked different winners that are tied in the native ranking.

    Returns ``False`` when the winners are identical (the normal path) or when they
    differ and the native selection scores separate them (a real selection split, which
    :func:`assert_same_winner` then reports). Returns ``True`` only when the legacy
    winner's native selection score equals the native winner's within ``rel``: the two
    variants are co-best for the native engine and floating-point kernels decide between
    them, so which one wins depends on the CPU. The native selection score of a variant
    is the ``val_score`` of its fold-average validation row.
    """
    legacy_cfg = legacy.best.get("config_name")
    dagml_cfg = dagml.best.get("config_name")
    if not legacy_cfg or not dagml_cfg or legacy_cfg == dagml_cfg:
        return False
    scores = {
        row["config_name"]: float(row["val_score"])
        for row in dagml.predictions.filter_predictions(partition="val", fold_id="avg", load_arrays=False)
        if row.get("config_name") and row.get("val_score") is not None
    }
    legacy_score = scores.get(legacy_cfg.removesuffix("_refit"))
    dagml_score = scores.get(dagml_cfg.removesuffix("_refit"))
    if legacy_score is None or dagml_score is None:
        return False
    assert dagml_score == min(scores.values()), f"{case.name}: the native winner {dagml_cfg!r} is not the best native selection score"
    return abs(legacy_score - dagml_score) <= rel * abs(dagml_score)


def round_trip_export_reload_predict(result: Any, x_predict: np.ndarray, output_path: Any) -> np.ndarray:
    """Export the run's model, reload it, and predict on ``x_predict``.

    Uses ``RunResult.export_model`` (the lightweight single-artifact export) →
    ``joblib.load`` → ``predict``. For a native single-model dag-ml run this
    exports the captured REFIT artifact directly (P3); for a multi-model dag-ml
    run or a legacy run it round-trips via the legacy export path. Returns the
    reloaded model's predictions, ravelled.
    """
    import joblib

    path = result.export_model(output_path)
    loaded = joblib.load(path)
    return np.asarray(loaded.predict(x_predict), dtype=float).ravel()
