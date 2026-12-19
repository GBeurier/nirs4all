"""Private historical controller oracle. Never installed or selected by the SDK."""

from __future__ import annotations

import copy
import importlib.resources
import json
import math
import tempfile
import threading
import time
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np

from nirs4all.api.predict import (
    DataSpec,
    ModelSpec,
    _extract_prediction_sample_ids,
    _extract_X,
    _is_conformal_attached_bundle_request,
    _maybe_publish_predict_result,
    _normalize_requested_coverages,
    _record_selected_conformal_coverages,
    _select_materialized_intervals,
)
from nirs4all.api.result import ModelRefitResult, PredictResult, RunResult
from nirs4all.api.run import _is_single_dataset, _is_single_pipeline, _normalize_to_list
from nirs4all.config.cache_config import CacheConfig
from nirs4all.core.logging import get_logger
from nirs4all.data.predictions import Predictions
from nirs4all.pipeline.dagml.host_container import N4aSource, open_n4a_source
from nirs4all.pipeline.execution.refit.config_extractor import RefitConfig
from nirs4all.pipeline.execution.refit.model_selector import PerModelSelection
from tests._legacy_runner import PipelineRunner

logger = get_logger(__name__)


class _HistoricalSession(Protocol):
    """Only historical fixtures supply a runner-backed session."""

    runner: PipelineRunner


class LazyModelRefitResult:
    """Lazy per-model refit result that triggers refit on first access.

    Wraps a :class:`PerModelSelection` and defers the actual refit
    execution until a property requiring the result (e.g. ``.score``,
    ``.final_entry``, ``.export()``) is accessed.

    After the first access, the result is cached so subsequent accesses
    return instantly.

    If the underlying resources (artifact registry, step cache) have
    been destroyed by the time of access, the lazy refit re-executes
    from scratch.

    Attributes:
        model_name: Name of the model.
        selection: The PerModelSelection metadata from the CV phase.
    """

    def __init__(
        self,
        model_name: str,
        selection: PerModelSelection,
        refit_config: RefitConfig,
        dataset: Any,
        context: Any,
        runtime_context: Any,
        artifact_registry: Any,
        executor: Any,
        prediction_store: Any,
    ) -> None:
        self.model_name = model_name
        self.selection = selection
        self._refit_config = refit_config
        self._dataset = dataset
        self._context = context
        self._runtime_context = runtime_context
        self._artifact_registry = artifact_registry
        self._executor = executor
        self._prediction_store = prediction_store
        self._result: ModelRefitResult | None = None
        self._lock = threading.Lock()

    def _execute_refit(self) -> ModelRefitResult:
        """Execute the refit and return a ModelRefitResult.

        Thread-safe: uses a lock to prevent concurrent refits.
        """
        with self._lock:
            if self._result is not None:
                return self._result

            # Build a RefitConfig from the selection metadata
            from nirs4all.pipeline.execution.refit.config_extractor import RefitConfig
            from nirs4all.pipeline.execution.refit.executor import execute_simple_refit

            refit_config = RefitConfig(
                expanded_steps=self.selection.expanded_steps,
                best_params=self.selection.best_params,
                variant_index=self.selection.variant_index,
                metric=self._refit_config.metric,
                selection_score=self.selection.best_score,
            )

            # Create a fresh prediction store for capturing refit predictions
            from nirs4all.data.predictions import Predictions

            refit_predictions = Predictions()

            try:
                refit_result = execute_simple_refit(
                    refit_config=refit_config,
                    dataset=self._dataset,
                    context=self._context,
                    runtime_context=self._runtime_context,
                    artifact_registry=self._artifact_registry,
                    executor=self._executor,
                    prediction_store=refit_predictions,
                )
            except Exception:
                logger.warning(f"Lazy refit for model '{self.model_name}' failed. Resources may have been destroyed.")
                # Return a minimal result with just the CV info
                self._result = ModelRefitResult(
                    model_name=self.model_name,
                    cv_score=self.selection.best_score,
                    metric=self._refit_config.metric,
                )
                return self._result

            # Build ModelRefitResult from the refit output
            final_entries = refit_predictions.iter_entries(fold_id="final")
            final_entry = final_entries[0] if final_entries else {}

            self._result = ModelRefitResult(
                model_name=self.model_name,
                final_entry=final_entry,
                cv_entry={},
                final_score=refit_result.test_score,
                cv_score=self.selection.best_score,
                metric=refit_result.metric,
            )
            return self._result

    def _ensure_result(self) -> ModelRefitResult:
        """Ensure the refit has been executed and return the result."""
        if self._result is None:
            return self._execute_refit()
        return self._result

    @property
    def score(self) -> float | None:
        """Get the refit model's test score (triggers refit on first access)."""
        return self._ensure_result().final_score

    @property
    def final_score(self) -> float | None:
        """Get the refit model's test score (triggers refit on first access)."""
        return self._ensure_result().final_score

    @property
    def final_entry(self) -> dict[str, Any]:
        """Get the refit prediction entry (triggers refit on first access)."""
        return self._ensure_result().final_entry

    @property
    def cv_entry(self) -> dict[str, Any]:
        """Get the best CV prediction entry."""
        return self._ensure_result().cv_entry

    @property
    def cv_score(self) -> float | None:
        """Get the best CV validation score (does not trigger refit)."""
        return self.selection.best_score

    @property
    def metric(self) -> str:
        """Get the metric name (does not trigger refit)."""
        return self._refit_config.metric

    @property
    def is_resolved(self) -> bool:
        """Check if the refit has already been executed."""
        return self._result is not None

    def __repr__(self) -> str:
        status = "resolved" if self.is_resolved else "pending"
        return f"LazyModelRefitResult(model='{self.model_name}', status={status})"


@dataclass
class HistoricalRunResult(RunResult):
    """Test witness for the removed lazy refit API."""

    # Lazy refit dependencies (set by the orchestrator when per-model
    # selections are available so that ``models`` returns lazy results)
    _per_model_selections: dict[str, PerModelSelection] | None = field(default=None, repr=False)
    _refit_config: RefitConfig | None = field(default=None, repr=False)
    _refit_dataset: Any = field(default=None, repr=False)
    _refit_context: Any = field(default=None, repr=False)
    _refit_runtime_context: Any = field(default=None, repr=False)
    _refit_artifact_registry: Any = field(default=None, repr=False)
    _refit_executor: Any = field(default=None, repr=False)

    @property
    def models(self) -> dict[str, Any]:
        if self._per_model_selections is not None and self._refit_config is not None:
            result: dict[str, ModelRefitResult | LazyModelRefitResult] = {}
            for model_name, selection in self._per_model_selections.items():
                result[model_name] = LazyModelRefitResult(
                    model_name=model_name,
                    selection=selection,
                    refit_config=self._refit_config,
                    dataset=self._refit_dataset,
                    context=self._refit_context,
                    runtime_context=self._refit_runtime_context,
                    artifact_registry=self._refit_artifact_registry,
                    executor=self._refit_executor,
                    prediction_store=self.predictions,
                )
            return result

        return super().models


_DUAL_COMPATIBILITY_LEDGER_RESOURCE = "compatibility_ledger.json"
_DUAL_MAX_LEDGER_BYTES = 256 * 1024
_DUAL_MAX_TOLERANCE_BANDS = 128
_DUAL_MAX_SAMPLES = 4_096
_DUAL_MAX_FEATURES = 2_048
_DUAL_MAX_FOLDS = 20
_DUAL_MAX_COMPONENTS = 64
_DUAL_MAX_ITERATIONS = 1_000
_DUAL_MAX_MISMATCHES = 256


class DualRunUnsupported(NotImplementedError):
    """The strict side-by-side oracle cannot prove support for a requested run.

    Only the private regression oracle performs dual runs.
    """


class DualRunMismatchError(RuntimeError):
    """The native and explicit legacy oracle legs disagreed."""

    def __init__(self, report: Mapping[str, Any]) -> None:
        self.report = dict(report)
        mismatches = self.report.get("mismatches", [])
        super().__init__(f"engine='dual' detected {len(mismatches)} native/legacy mismatch(es): {mismatches}")


def _resolve_dual_tolerances() -> dict[str, dict[str, Any]]:
    """Load the default cross-implementation tolerances from the compatibility ledger.

    The public dual subset has no per-case override vocabulary.  It therefore
    uses only the ledger rows enforced by the parity harness' ``_DEFAULT_*``
    constants, never a case-specific or guarded relaxation.  Missing or
    ambiguous ledger evidence is a capability failure, rather than an excuse
    to select a tolerance locally.
    """

    try:
        ledger_bytes = importlib.resources.files("nirs4all").joinpath(_DUAL_COMPATIBILITY_LEDGER_RESOURCE).read_bytes()
        if len(ledger_bytes) > _DUAL_MAX_LEDGER_BYTES:
            raise DualRunUnsupported(f"engine='dual' refuses a compatibility ledger larger than {_DUAL_MAX_LEDGER_BYTES} bytes")
        ledger = json.loads(ledger_bytes.decode("utf-8"))
    except (FileNotFoundError, ModuleNotFoundError, OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise DualRunUnsupported("engine='dual' requires the packaged compatibility ledger") from error
    if not isinstance(ledger, dict) or not isinstance(ledger.get("tolerance_bands"), list):
        raise DualRunUnsupported("engine='dual' requires a valid compatibility-ledger tolerance_bands list")
    if len(ledger["tolerance_bands"]) > _DUAL_MAX_TOLERANCE_BANDS:
        raise DualRunUnsupported(f"engine='dual' refuses more than {_DUAL_MAX_TOLERANCE_BANDS} compatibility-ledger tolerance bands")

    resolved: dict[str, dict[str, Any]] = {}
    for metric_class, enforcement_suffix in (("score", "_DEFAULT_SCORE_TOL"), ("prediction", "_DEFAULT_YPRED_TOL")):
        matches = [
            band
            for band in ledger["tolerance_bands"]
            if isinstance(band, dict)
            and band.get("numeric_path") == "cross_impl_pipeline"
            and band.get("metric_class") == metric_class
            and isinstance(band.get("enforced_at"), str)
            and band["enforced_at"].endswith(enforcement_suffix)
        ]
        if len(matches) != 1:
            raise DualRunUnsupported(f"engine='dual' could not resolve one default cross_impl_pipeline/{metric_class} tolerance from the compatibility ledger")
        band = matches[0]
        abs_tol = band.get("abs_tol")
        rel_tol = band.get("rel_tol")
        if not isinstance(band.get("band_id"), str) or type(abs_tol) not in (int, float) or type(rel_tol) not in (int, float):
            raise DualRunUnsupported(f"engine='dual' found an invalid cross_impl_pipeline/{metric_class} tolerance in the compatibility ledger")
        absolute = cast(int | float, abs_tol)
        relative = cast(int | float, rel_tol)
        try:
            absolute_float = float(absolute)
            relative_float = float(relative)
        except (OverflowError, ValueError) as error:
            raise DualRunUnsupported(f"engine='dual' found an invalid cross_impl_pipeline/{metric_class} tolerance in the compatibility ledger") from error
        if not math.isfinite(absolute_float) or not math.isfinite(relative_float) or absolute_float < 0 or relative_float < 0:
            raise DualRunUnsupported(f"engine='dual' found an invalid cross_impl_pipeline/{metric_class} tolerance in the compatibility ledger")
        resolved[metric_class] = {
            "band_id": band["band_id"],
            "numeric_path": band["numeric_path"],
            "metric_class": band["metric_class"],
            "absolute": absolute_float,
            "relative": relative_float,
        }
    return resolved


def _dual_semantic_observation(
    result: RunResult,
    *,
    leg: str,
    expected_folds: int | None,
    expected_sample_count: int | None,
) -> dict[str, Any]:
    """Extract concrete winner, OOF predictions, and validation splits for one leg.

    The dual oracle intentionally does not compare inferred or synthesized
    values. Each validation row must carry stable sample positions, a
    row-aligned prediction, and two concrete finite validation scores; the
    winning configuration and cross-fold score must also be explicit.
    """

    best = result.best
    if not isinstance(best, Mapping) or not isinstance(best.get("config_name"), str) or not best["config_name"]:
        raise DualRunUnsupported(f"engine='dual' {leg} leg did not expose a concrete winning configuration")

    try:
        validation_rows = result.predictions.filter_predictions(partition="val")
    except (AttributeError, TypeError) as error:
        raise DualRunUnsupported(f"engine='dual' {leg} leg did not expose validation prediction evidence") from error

    splits: dict[str, tuple[int, ...]] = {}
    y_pred_by_sample: dict[int, float] = {}
    fold_metrics: dict[str, dict[str, float]] = {}
    for row in validation_rows:
        fold_id = row.get("fold_id")
        if fold_id in (None, "", "avg", "w_avg", "final"):
            continue
        fold_key = str(fold_id)
        sample_indices = row.get("sample_indices")
        if not isinstance(sample_indices, (list, tuple, np.ndarray)) or len(sample_indices) == 0:
            raise DualRunUnsupported(f"engine='dual' {leg} leg has no concrete sample IDs for validation fold {fold_key!r}")
        if any(not isinstance(sample_id, (int, np.integer)) or isinstance(sample_id, bool) for sample_id in sample_indices):
            raise DualRunUnsupported(f"engine='dual' {leg} leg has non-integer sample IDs for validation fold {fold_key!r}")
        sample_ids = tuple(int(sample_id) for sample_id in sample_indices)
        if len(set(sample_ids)) != len(sample_ids) or fold_key in splits:
            raise DualRunUnsupported(f"engine='dual' {leg} leg has ambiguous validation split evidence for fold {fold_key!r}")
        try:
            y_pred = np.asarray(row.get("y_pred"), dtype=float).reshape(-1)
        except (TypeError, ValueError) as error:
            raise DualRunUnsupported(f"engine='dual' {leg} leg has non-numeric y_pred for validation fold {fold_key!r}") from error
        if y_pred.size != len(sample_ids) or not np.all(np.isfinite(y_pred)):
            raise DualRunUnsupported(f"engine='dual' {leg} leg has incomplete or non-finite y_pred for validation fold {fold_key!r}")
        if any(sample_id in y_pred_by_sample for sample_id in sample_ids):
            raise DualRunUnsupported(f"engine='dual' {leg} leg does not expose exactly-once OOF sample predictions")
        scores = row.get("scores")
        if not isinstance(scores, Mapping):
            raise DualRunUnsupported(f"engine='dual' {leg} leg has no scores mapping for validation fold {fold_key!r}")
        validation_scores = scores.get("val")
        if isinstance(validation_scores, Mapping):
            # The current legacy/native projections expose the selected RMSE as
            # a partition metric block. This is a declared row field, not an
            # inferred score; the narrow PLS regression subset has RMSE as its
            # fixed validation objective.
            validation_scores = validation_scores.get("rmse")
        splits[fold_key] = sample_ids
        fold_metrics[fold_key] = {
            "val_score": _require_finite_dual_metric(row.get("val_score"), leg=leg, field=f"validation fold {fold_key!r} val_score"),
            "scores.val": _require_finite_dual_metric(validation_scores, leg=leg, field=f"validation fold {fold_key!r} scores['val']"),
        }
        y_pred_by_sample.update(zip(sample_ids, (float(value) for value in y_pred), strict=True))

    if not splits or not y_pred_by_sample:
        raise DualRunUnsupported(f"engine='dual' {leg} leg did not expose concrete OOF predictions and validation splits")
    if expected_folds is not None and len(splits) != expected_folds:
        raise DualRunUnsupported(f"engine='dual' {leg} leg exposed {len(splits)} validation splits, expected {expected_folds} from the declared KFold")
    if expected_sample_count is not None and set(y_pred_by_sample) != set(range(expected_sample_count)):
        raise DualRunUnsupported(f"engine='dual' {leg} leg OOF sample IDs do not exactly cover 0..{expected_sample_count - 1}")
    return {
        "winner": best["config_name"],
        "splits": splits,
        "y_pred_by_sample": y_pred_by_sample,
        "fold_metrics": fold_metrics,
        "cv_best_score": _require_finite_dual_metric(getattr(result, "cv_best_score", None), leg=leg, field="cv_best_score"),
    }


def _require_finite_dual_metric(value: Any, *, leg: str, field: str) -> float:
    """Return one declared R1 metric or refuse missing/non-finite evidence."""

    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise DualRunUnsupported(f"engine='dual' {leg} leg has missing or non-numeric required metric {field}")
    metric = float(value)
    if not math.isfinite(metric):
        raise DualRunUnsupported(f"engine='dual' {leg} leg has non-finite required metric {field}")
    return metric


def _require_dual_supported_request(
    pipeline: Any,
    dataset: Any,
    *,
    random_state: int | None,
    refit: bool | dict[str, Any] | list[dict[str, Any]] | None,
    save_artifacts: bool,
    save_charts: bool,
    plots_visible: bool,
    project: str | None,
    session: _HistoricalSession | None,
    cache: Any | None,
    results_path: str | Path | None,
    allow_fallback: bool,
    runner_kwargs: Mapping[str, Any],
) -> None:
    """Fail closed unless this is the deliberately small R1 dual-oracle subset."""

    from sklearn.cross_decomposition import PLSRegression
    from sklearn.model_selection import KFold
    from sklearn.utils.multiclass import type_of_target

    if type(dataset) is not tuple or len(dataset) != 2 or any(type(value) is not np.ndarray for value in dataset):
        raise DualRunUnsupported("engine='dual' supports only an explicit (np.ndarray X, np.ndarray y) dataset")
    X, y = dataset
    if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0] or X.shape[0] == 0 or X.shape[1] == 0:
        raise DualRunUnsupported("engine='dual' requires a non-empty X.shape == (n_samples, n_features) and y.shape == (n_samples,)")
    if X.shape[0] > _DUAL_MAX_SAMPLES or X.shape[1] > _DUAL_MAX_FEATURES:
        raise DualRunUnsupported(f"engine='dual' bounds its oracle to at most {_DUAL_MAX_SAMPLES} samples and {_DUAL_MAX_FEATURES} features")
    if not np.issubdtype(X.dtype, np.floating) or not np.issubdtype(y.dtype, np.floating) or not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        raise DualRunUnsupported("engine='dual' requires finite floating-point X and y for its regression-only oracle")
    if type_of_target(y) != "continuous":
        raise DualRunUnsupported("engine='dual' requires a continuous regression target, not classification labels")
    if type(pipeline) is not list or len(pipeline) != 2:
        raise DualRunUnsupported("engine='dual' supports exactly [KFold(shuffle=False), {'model': PLSRegression(...)}]")
    splitter, model_step = pipeline
    if type(splitter) is not KFold or splitter.shuffle:
        raise DualRunUnsupported("engine='dual' supports only KFold(shuffle=False) as its splitter")
    if type(model_step) is not dict or set(model_step) != {"model"} or type(model_step["model"]) is not PLSRegression:
        raise DualRunUnsupported("engine='dual' supports only a single {'model': PLSRegression(...)} step")
    n_splits = splitter.get_n_splits()
    if type(n_splits) is not int or not 2 <= n_splits <= min(_DUAL_MAX_FOLDS, X.shape[0]):
        raise DualRunUnsupported(f"engine='dual' requires 2..{min(_DUAL_MAX_FOLDS, X.shape[0])} concrete KFold splits")
    model = model_step["model"]
    if type(model.n_components) is not int or not 1 <= model.n_components <= min(_DUAL_MAX_COMPONENTS, X.shape[1]):
        raise DualRunUnsupported(f"engine='dual' requires 1..{min(_DUAL_MAX_COMPONENTS, X.shape[1])} PLS components")
    if type(model.max_iter) is not int or not 1 <= model.max_iter <= _DUAL_MAX_ITERATIONS:
        raise DualRunUnsupported(f"engine='dual' bounds PLS max_iter to 1..{_DUAL_MAX_ITERATIONS}")
    if type(random_state) is not int:
        raise DualRunUnsupported("engine='dual' requires an explicit integer random_state for reproducible comparison")
    if refit is not True or save_artifacts or save_charts or plots_visible:
        raise DualRunUnsupported("engine='dual' requires refit=True and save_artifacts=False, save_charts=False, plots_visible=False")
    if project is not None or session is not None or cache is not None or results_path is not None or allow_fallback or runner_kwargs:
        raise DualRunUnsupported("engine='dual' does not support project, session, cache, results_path, allow_fallback, or runner kwargs")
    from nirs4all.pipeline.dagml.native_results import native_results_enabled

    if native_results_enabled(None):
        raise DualRunUnsupported("engine='dual' refuses N4A_NATIVE_RESULTS because the oracle must not write native result artifacts")


def _dual_comparison_report(
    legacy_result: RunResult,
    native_result: RunResult,
    *,
    legacy_seconds: float,
    native_seconds: float,
    expected_folds: int | None = None,
    expected_sample_count: int | None = None,
    tolerances: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compare the R1 dual semantic projection and retain non-blocking timings."""

    resolved_tolerances = _resolve_dual_tolerances() if tolerances is None else tolerances
    score_tolerance = resolved_tolerances.get("score")
    prediction_tolerance = resolved_tolerances.get("prediction")
    if not isinstance(score_tolerance, Mapping) or not isinstance(prediction_tolerance, Mapping):
        raise DualRunUnsupported("engine='dual' has no resolved score and prediction tolerances")
    tolerance_values = [tolerance.get(key) for tolerance in (score_tolerance, prediction_tolerance) for key in ("absolute", "relative")]
    for value in tolerance_values:
        if type(value) not in (int, float):
            raise DualRunUnsupported("engine='dual' has invalid resolved numeric tolerances")
        numeric_value = float(cast(int | float, value))
        if not math.isfinite(numeric_value) or numeric_value < 0:
            raise DualRunUnsupported("engine='dual' has invalid resolved numeric tolerances")

    legacy_observation = _dual_semantic_observation(
        legacy_result,
        leg="legacy",
        expected_folds=expected_folds,
        expected_sample_count=expected_sample_count,
    )
    native_observation = _dual_semantic_observation(
        native_result,
        leg="native",
        expected_folds=expected_folds,
        expected_sample_count=expected_sample_count,
    )
    mismatches: list[dict[str, Any]] = []
    semantics: dict[str, Any] = {
        "num_predictions": {
            "legacy": legacy_result.num_predictions,
            "native": native_result.num_predictions,
        },
        "metrics": {
            "cv_best_score": {
                "legacy": legacy_observation["cv_best_score"],
                "native": native_observation["cv_best_score"],
            }
        },
        "winner": {"legacy": legacy_observation["winner"], "native": native_observation["winner"]},
        "validation_splits": {
            "legacy": {fold: list(sample_ids) for fold, sample_ids in legacy_observation["splits"].items()},
            "native": {fold: list(sample_ids) for fold, sample_ids in native_observation["splits"].items()},
        },
        "y_pred": {
            "legacy_sample_ids": sorted(legacy_observation["y_pred_by_sample"]),
            "native_sample_ids": sorted(native_observation["y_pred_by_sample"]),
        },
        "validation_metrics": {
            "legacy": legacy_observation["fold_metrics"],
            "native": native_observation["fold_metrics"],
        },
    }
    # Stored row counts include engine-specific train/refit summaries. Keep
    # them observable, but compare the concrete validation partitions below:
    # identical folds, sample IDs, prediction values and scores are required.
    # Equal storage layout is not evidence of equal scientific results.

    _append_dual_score_mismatch(
        mismatches,
        field="cv_best_score",
        legacy_value=legacy_observation["cv_best_score"],
        native_value=native_observation["cv_best_score"],
        score_tolerance=score_tolerance,
    )

    if legacy_observation["winner"] != native_observation["winner"]:
        _append_dual_mismatch(
            mismatches,
            {
                "field": "winner",
                "legacy": legacy_observation["winner"],
                "native": native_observation["winner"],
                "reason": "exact_value_mismatch",
            },
        )
    if legacy_observation["splits"] != native_observation["splits"]:
        _append_dual_mismatch(
            mismatches,
            {
                "field": "validation_splits",
                "legacy": semantics["validation_splits"]["legacy"],
                "native": semantics["validation_splits"]["native"],
                "reason": "exact_value_mismatch",
            },
        )

    legacy_fold_metrics = legacy_observation["fold_metrics"]
    native_fold_metrics = native_observation["fold_metrics"]
    if legacy_fold_metrics.keys() != native_fold_metrics.keys():
        _append_dual_mismatch(
            mismatches,
            {
                "field": "validation_metrics.folds",
                "legacy": sorted(legacy_fold_metrics),
                "native": sorted(native_fold_metrics),
                "reason": "exact_value_mismatch",
            },
        )
    for fold_key in sorted(legacy_fold_metrics.keys() & native_fold_metrics.keys()):
        for metric_name in ("val_score", "scores.val"):
            _append_dual_score_mismatch(
                mismatches,
                field=f"validation_metrics.{fold_key}.{metric_name}",
                legacy_value=legacy_fold_metrics[fold_key][metric_name],
                native_value=native_fold_metrics[fold_key][metric_name],
                score_tolerance=score_tolerance,
            )

    legacy_predictions = legacy_observation["y_pred_by_sample"]
    native_predictions = native_observation["y_pred_by_sample"]
    if legacy_predictions.keys() != native_predictions.keys():
        _append_dual_mismatch(
            mismatches,
            {
                "field": "y_pred.sample_ids",
                "legacy": sorted(legacy_predictions),
                "native": sorted(native_predictions),
                "reason": "exact_value_mismatch",
            },
        )
    else:
        for sample_id in sorted(legacy_predictions):
            legacy_value = legacy_predictions[sample_id]
            native_value = native_predictions[sample_id]
            if not math.isclose(
                legacy_value,
                native_value,
                rel_tol=float(prediction_tolerance["relative"]),
                abs_tol=float(prediction_tolerance["absolute"]),
            ):
                _append_dual_mismatch(
                    mismatches,
                    {
                        "field": "y_pred",
                        "sample_id": sample_id,
                        "legacy": legacy_value,
                        "native": native_value,
                        "absolute_error": abs(legacy_value - native_value),
                        "reason": "outside_tolerance",
                    },
                )

    return {
        "schema_version": 3,
        "engine": "dual",
        "capability": {
            "native_leg": "orchestration_parity_only",
            "model_runtime": "python_sklearn_pls",
            "methods_native_execution": False,
        },
        "semantics": semantics,
        "tolerances": {"score": dict(score_tolerance), "prediction": dict(prediction_tolerance)},
        "non_finite_policy": {
            "required_metrics": "cv_best_score and every validation-fold val_score/scores['val'] must be numeric and finite",
            "global_summary_metrics": "best_score and best_rmse are omitted because this no-test-set subset may legitimately report NaN",
        },
        "performance": {
            "legacy_wall_seconds": legacy_seconds,
            "native_wall_seconds": native_seconds,
            "legacy_to_native_speedup": legacy_seconds / native_seconds if native_seconds else None,
            "enforced": False,
        },
        "mismatches": mismatches,
    }


def _append_dual_mismatch(mismatches: list[dict[str, Any]], mismatch: dict[str, Any]) -> None:
    """Retain a bounded mismatch ledger while preserving truncation evidence."""

    if len(mismatches) < _DUAL_MAX_MISMATCHES:
        mismatches.append(mismatch)
    elif len(mismatches) == _DUAL_MAX_MISMATCHES:
        mismatches.append(
            {
                "field": "mismatches",
                "reason": "truncated",
                "retained": _DUAL_MAX_MISMATCHES,
            }
        )


def _append_dual_score_mismatch(
    mismatches: list[dict[str, Any]],
    *,
    field: str,
    legacy_value: float,
    native_value: float,
    score_tolerance: Mapping[str, Any],
) -> None:
    """Append one finite, ledger-governed score mismatch when necessary."""

    if not math.isclose(
        legacy_value,
        native_value,
        rel_tol=float(score_tolerance["relative"]),
        abs_tol=float(score_tolerance["absolute"]),
    ):
        _append_dual_mismatch(
            mismatches,
            {
                "field": field,
                "legacy": legacy_value,
                "native": native_value,
                "absolute_error": abs(legacy_value - native_value),
                "reason": "outside_tolerance",
            },
        )


def run(
    pipeline: Any,
    dataset: Any,
    *,
    engine: str = "legacy",
    name: str = "",
    session: Any = None,
    verbose: int = 1,
    save_artifacts: bool = True,
    save_charts: bool = True,
    plots_visible: bool = False,
    random_state: int | None = None,
    refit: Any = True,
    cache: Any = None,
    project: str | None = None,
    report_naming: str = "nirs",
    results_path: Any = None,
    allow_fallback: bool = False,
    tuning: Any = None,
    calibration: Any = None,
    **runner_kwargs: Any,
) -> RunResult:
    """Exercise the historical implementation for differential tests only."""
    selected_engine = engine
    if selected_engine not in ("legacy", "dual"):
        raise ValueError("The controller oracle accepts only historical engines")
    if selected_engine == "dual" and (tuning is not None or calibration is not None):
        raise DualRunUnsupported("engine='dual' does not support tuning or calibration")

    def _run_legacy(
        *,
        pipeline_input: Any = pipeline,
        dataset_input: Any = dataset,
        local_runner_kwargs: Mapping[str, Any] | None = None,
    ) -> RunResult:
        """Run the in-process legacy orchestrator path (the engine='legacy' behaviour).

        This closure is reached only by explicit legacy selection or the explicit
        bounded dual oracle, never by automatic selection or backend failure.
        """
        # Normalize pipelines and datasets to lists
        pipelines = _normalize_to_list(pipeline_input, _is_single_pipeline)
        datasets = _normalize_to_list(dataset_input, _is_single_dataset)

        # Extract store_run_id before passing runner_kwargs to PipelineRunner
        effective_runner_kwargs = dict(runner_kwargs if local_runner_kwargs is None else local_runner_kwargs)
        caller_store_run_id: str | None = effective_runner_kwargs.pop("store_run_id", None)

        # If session provided, use its runner
        if session is not None:
            runner = session.runner
            # Update runner settings if explicitly provided
            if verbose != 1:  # Not the default
                runner.verbose = verbose
        else:
            # Build runner kwargs from explicit params + extras
            all_kwargs = {"verbose": verbose, "save_artifacts": save_artifacts, "save_charts": save_charts, "plots_visible": plots_visible, "report_naming": report_naming, **effective_runner_kwargs}
            if random_state is not None:
                all_kwargs["random_state"] = random_state

            runner = PipelineRunner(**all_kwargs)

        # Set cache config on runner (flows to orchestrator -> runtime_context).
        # Default path keeps step cache disabled while enabling CoW snapshots.
        runner.cache_config = cache if cache is not None else CacheConfig()

        # Execute the cartesian product: each pipeline × each dataset
        all_predictions = Predictions()
        all_per_dataset: dict[str, Any] = {}
        total_combos = len(pipelines) * len(datasets)

        # When multiple combos or caller provided a store_run_id, group all
        # pipeline×dataset executions under a single store run.
        shared_run_id: str | None = caller_store_run_id
        caller_owns_run = caller_store_run_id is not None  # Caller manages lifecycle
        multi_run = total_combos > 1 or shared_run_id is not None

        if multi_run and shared_run_id is None:
            # Pre-create a single store run for the whole batch
            store = getattr(runner, "orchestrator", runner).store if hasattr(runner, "orchestrator") else None
            if store is None:
                store = getattr(getattr(runner, "orchestrator", None), "store", None)
            if store is not None and hasattr(store, "begin_run"):
                dataset_meta = []
                for ds in datasets:
                    if isinstance(ds, str):
                        dataset_meta.append({"name": Path(ds).stem})
                    elif hasattr(ds, "name"):
                        dataset_meta.append({"name": ds.name})
                    else:
                        dataset_meta.append({"name": "dataset"})
                shared_run_id = store.begin_run(
                    name=name or "run",
                    config={"n_pipelines": len(pipelines), "n_datasets": len(datasets)},
                    datasets=dataset_meta,
                )

        try:
            for pipeline_idx, single_pipeline in enumerate(pipelines):
                for _dataset_idx, single_dataset in enumerate(datasets):
                    # Generate name with index if multiple pipelines
                    pipeline_name = f"{name}_p{pipeline_idx}" if name else f"pipeline_{pipeline_idx}" if len(pipelines) > 1 else name

                    # Convert Path to str for compatibility with type hints
                    pipeline_arg = str(single_pipeline) if isinstance(single_pipeline, Path) else single_pipeline
                    dataset_arg = str(single_dataset) if isinstance(single_dataset, Path) else single_dataset

                    predictions, per_dataset = runner.run(
                        pipeline=pipeline_arg,
                        dataset=dataset_arg,
                        pipeline_name=pipeline_name,
                        refit=refit,
                        store_run_id=shared_run_id,
                        manage_store_run=not multi_run,
                    )

                    # Merge predictions from this run
                    all_predictions.merge_predictions(predictions)

                    # Merge per_dataset info (datasets with same name will be combined)
                    for ds_name, ds_info in per_dataset.items():
                        if ds_name not in all_per_dataset:
                            all_per_dataset[ds_name] = ds_info
                        else:
                            # Merge run_predictions from multiple runs on same dataset
                            existing_run_preds = all_per_dataset[ds_name].get("run_predictions")
                            new_run_preds = ds_info.get("run_predictions")
                            if existing_run_preds is not None and new_run_preds is not None:
                                existing_run_preds.merge_predictions(new_run_preds)

            # Complete the shared store run (only if we created it, not if caller owns it)
            if multi_run and shared_run_id is not None and not caller_owns_run:
                store = getattr(getattr(runner, "orchestrator", None), "store", None)
                if store is not None and hasattr(store, "complete_run"):
                    summary: dict[str, Any] = {"total_pipelines": total_combos}
                    if all_predictions.num_predictions > 0:
                        best = all_predictions.get_best(ascending=None, score_scope="all")
                        if best:
                            summary["best_score"] = best.get("test_score")
                            summary["best_metric"] = best.get("metric")
                    store.complete_run(shared_run_id, summary)

        except Exception as e:
            # Fail the shared store run (only if we created it)
            if multi_run and shared_run_id is not None and not caller_owns_run:
                store = getattr(getattr(runner, "orchestrator", None), "store", None)
                if store is not None and hasattr(store, "fail_run"):
                    store.fail_run(shared_run_id, str(e))
            raise

        # Extract per-model selections from the orchestrator (if available)
        orchestrator = getattr(runner, "orchestrator", None)
        per_model_selections = getattr(orchestrator, "_per_model_selections", None) if orchestrator else None

        # Tag the run with a project if requested
        if project is not None and orchestrator is not None:
            run_id = shared_run_id or getattr(orchestrator, "last_run_id", None)
            store = getattr(orchestrator, "store", None)
            if run_id and store and hasattr(store, "get_or_create_project"):
                project_id = store.get_or_create_project(project)
                store.set_run_project(run_id, project_id)

        result = HistoricalRunResult(
            predictions=all_predictions,
            per_dataset=all_per_dataset,
            _workspace_path=runner.workspace_path,
            _per_model_selections=per_model_selections,
        )

        if session is None:
            runner.close()

        return result

    if selected_engine == "dual":
        _require_dual_supported_request(
            pipeline,
            dataset,
            random_state=random_state,
            refit=refit,
            save_artifacts=save_artifacts,
            save_charts=save_charts,
            plots_visible=plots_visible,
            project=project,
            session=session,
            cache=cache,
            results_path=results_path,
            allow_fallback=allow_fallback,
            runner_kwargs=runner_kwargs,
        )
        tolerances = _resolve_dual_tolerances()
        expected_folds = pipeline[0].get_n_splits()
        expected_sample_count = cast(tuple[np.ndarray, np.ndarray], dataset)[0].shape[0]
        try:
            native_pipeline = copy.deepcopy(pipeline)
            native_dataset = copy.deepcopy(dataset)
            legacy_pipeline = copy.deepcopy(pipeline)
            legacy_dataset = copy.deepcopy(dataset)
        except Exception as error:
            raise DualRunUnsupported("engine='dual' could not isolate inputs for independent native/legacy execution") from error

        from nirs4all.pipeline.dagml.errors import DagMlUnavailable, DagMlUnsupported
        from nirs4all.pipeline.dagml.run_backend import run_via_dagml

        native_started = time.perf_counter()
        try:
            native_result = run_via_dagml(
                native_pipeline,
                native_dataset,
                name=name,
                random_state=random_state,
                refit=True,
                project=None,
                session=None,
                cache=None,
                runner_kwargs={},
                save_charts=False,
                plots_visible=False,
                results_path=None,
            )
        except (DagMlUnavailable, DagMlUnsupported, NotImplementedError) as error:
            raise DualRunUnsupported("engine='dual' requires a supported native DAG-ML counterpart; no legacy fallback was run and no legacy oracle was invoked") from error
        native_seconds = time.perf_counter() - native_started

        # Refuse incomplete native evidence before allocating the temporary
        # legacy workspace or invoking the rollback implementation.
        _dual_semantic_observation(
            native_result,
            leg="native",
            expected_folds=expected_folds,
            expected_sample_count=expected_sample_count,
        )

        with tempfile.TemporaryDirectory(prefix="nirs4all-dual-legacy-") as legacy_workspace:
            legacy_started = time.perf_counter()
            legacy_result = _run_legacy(
                pipeline_input=legacy_pipeline,
                dataset_input=legacy_dataset,
                local_runner_kwargs={"workspace_path": legacy_workspace},
            )
            legacy_seconds = time.perf_counter() - legacy_started
            report = _dual_comparison_report(
                legacy_result,
                native_result,
                legacy_seconds=legacy_seconds,
                native_seconds=native_seconds,
                expected_folds=expected_folds,
                expected_sample_count=expected_sample_count,
                tolerances=tolerances,
            )
            if report["mismatches"]:
                raise DualRunMismatchError(report)

        # The native result remains the product output. The explicit legacy
        # leg is comparison-only and its workspace has already been removed.
        setattr(native_result, "_dual_run_report", report)  # noqa: B010 - private diagnostic seam
        return native_result

    return _run_legacy()


def predict(
    model: ModelSpec | None = None,
    data: DataSpec | None = None,
    *,
    chain_id: str | None = None,
    workspace_path: str | Path | None = None,
    name: str = "prediction_dataset",
    output: str | None = None,
    all_predictions: bool = False,
    session: _HistoricalSession | None = None,
    verbose: int = 0,
    coverage: float | list[float] | tuple[float, ...] | None = None,
    save_to_workspace: bool = False,
    workspace_metadata: Mapping[str, Any] | None = None,
    workspace_result_metadata: Mapping[str, Any] | None = None,
    **runner_kwargs: Any,
) -> PredictResult:
    """Run a historical bundle or chain for parity only."""
    if data is None:
        raise ValueError("Prediction requires data")
    runner_kwargs.pop("engine", None)
    with ExitStack() as stack:
        source = stack.enter_context(open_n4a_source(Path(model))) if isinstance(model, (str, Path)) else None
        if coverage is not None and _is_conformal_attached_bundle_request(model, source=source):
            result = _predict_from_conformal_attached_model_bundle(
                model=model,
                data=data,
                name=name,
                all_predictions=all_predictions,
                session=session,
                verbose=verbose,
                workspace_path=workspace_path,
                coverage=coverage,
                source=source,
                **runner_kwargs,
            )
            return _maybe_publish_predict_result(
                result,
                data=data,
                name=name,
                save_to_workspace=save_to_workspace,
                workspace_path=session.runner.workspace_path if session else workspace_path,
                session=None,
                workspace_metadata=workspace_metadata,
                workspace_result_metadata=workspace_result_metadata,
            )

        if coverage is not None:
            raise NotImplementedError("coverage requires an attached conformal sidecar")
        import nirs4all_io

        if isinstance(data, getattr(nirs4all_io, "MultimodalDataset", ())):
            raise TypeError("raw multimodal prediction requires a captured DAG-ML artifact")

        # ---- Store-based path (chain_id) ----
        if chain_id is not None:
            result = _predict_from_chain(
                chain_id=chain_id,
                data=data,
                workspace_path=workspace_path,
                session=session,
                verbose=verbose,
                **runner_kwargs,
            )
            return _maybe_publish_predict_result(
                result,
                data=data,
                name=name,
                save_to_workspace=save_to_workspace,
                workspace_path=session.runner.workspace_path if session else workspace_path,
                session=None,
                workspace_metadata=workspace_metadata,
                workspace_result_metadata=workspace_result_metadata,
                chain_id=chain_id,
            )

        # ---- Model-based path ----
        assert model is not None
        result = _predict_from_model(
            model=model,
            data=data,
            name=name,
            all_predictions=all_predictions,
            session=session,
            verbose=verbose,
            workspace_path=workspace_path,
            source=source,
            **runner_kwargs,
        )
        return _maybe_publish_predict_result(
            result,
            data=data,
            name=name,
            save_to_workspace=save_to_workspace,
            workspace_path=session.runner.workspace_path if session else workspace_path,
            session=None,
            workspace_metadata=workspace_metadata,
            workspace_result_metadata=workspace_result_metadata,
        )


def _predict_from_conformal_attached_model_bundle(
    *,
    model: ModelSpec | None,
    data: DataSpec,
    name: str,
    all_predictions: bool,
    session: _HistoricalSession | None,
    verbose: int,
    workspace_path: str | Path | None,
    coverage: float | list[float] | tuple[float, ...],
    source: N4aSource | None = None,
    **runner_kwargs: Any,
) -> PredictResult:
    """Run a model bundle prediction and apply its attached conformal sidecar."""

    if not isinstance(model, (str, Path)):
        raise TypeError("conformal attached bundle prediction requires a model .n4a path")
    if all_predictions:
        raise NotImplementedError("conformal interval application currently requires all_predictions=False")

    from nirs4all.api.calibrate import predict_calibrated
    from nirs4all.pipeline.dagml.conformal_store import load_conformal_result_archive

    calibrated = load_conformal_result_archive(model, source=source)
    raw_result = _predict_from_model(
        model=model,
        data=data,
        name=name,
        all_predictions=all_predictions,
        session=session,
        verbose=verbose,
        workspace_path=workspace_path,
        source=source,
        **runner_kwargs,
    )
    result = predict_calibrated(
        calibrated,
        y_pred=np.asarray(raw_result.y_pred).reshape(-1),
        prediction_sample_ids=_extract_prediction_sample_ids(data),
        result_metadata={
            **dict(raw_result.metadata),
            "conformal_source_bundle": str(model),
            "point_prediction_model_name": raw_result.model_name,
        },
        as_predict_result=True,
    )
    assert isinstance(result, PredictResult)
    result.preprocessing_steps = list(raw_result.preprocessing_steps)

    selected_coverages = _normalize_requested_coverages(coverage)
    assert selected_coverages is not None
    result.intervals = _select_materialized_intervals(result, selected_coverages)
    result.metadata["selected_interval_coverages"] = list(selected_coverages)
    _record_selected_conformal_coverages(result.metadata, selected_coverages)
    return result


def _predict_from_chain(
    chain_id: str,
    data: DataSpec,
    workspace_path: str | Path | None,
    session: _HistoricalSession | None,
    verbose: int,
    **runner_kwargs: Any,
) -> PredictResult:
    """Replay a stored chain on new data via WorkspaceStore."""
    from nirs4all.pipeline.storage.chain_replay import replay_chain
    from nirs4all.pipeline.storage.workspace_store import WorkspaceStore

    # Resolve workspace path
    if session is not None:
        ws_path: Path = session.runner.workspace_path
    elif workspace_path is not None:
        ws_path = Path(workspace_path)
    else:
        ws_path = Path("workspace")

    # Get X from data
    X = _extract_X(data)

    # Open store, replay, and fetch chain metadata in one session
    store = WorkspaceStore(ws_path)
    try:
        y_pred = replay_chain(store, chain_id=chain_id, X=X)
        chain_info = store.get_chain(chain_id)
        model_name = chain_info.get("model_class", "") if chain_info else ""
        relation_replay_manifest = chain_info.get("relation_replay_manifest") if isinstance(chain_info, Mapping) else None
    finally:
        store.close()

    metadata: dict[str, Any] = {"chain_id": chain_id}
    if isinstance(relation_replay_manifest, Mapping):
        metadata["relation_replay_manifest"] = dict(relation_replay_manifest)

    return PredictResult(
        y_pred=y_pred,
        metadata=metadata,
        model_name=model_name,
        preprocessing_steps=[],
    )


def _predict_from_model(
    model: ModelSpec,
    data: DataSpec,
    name: str,
    all_predictions: bool,
    session: _HistoricalSession | None,
    verbose: int,
    workspace_path: str | Path | None = None,
    source: N4aSource | None = None,
    **runner_kwargs: Any,
) -> PredictResult:
    """Predict via the model/resolver path."""
    with ExitStack() as stack:
        if source is None and isinstance(model, (str, Path)):
            source = stack.enter_context(open_n4a_source(Path(model)))
        if source is not None and source.kind in ("canonical", "native"):
            raise ValueError("Core archives require their public native replay route")
        if source is not None and source.kind == "none" and isinstance(model, (str, Path)) and Path(model).suffix.lower() == ".n4a":
            raise ValueError("unsupported .n4a source; re-export old SDK ZIP bundles with current nirs4all")
        # Use session runner if provided, otherwise create new
        owns_runner = session is None
        runner: PipelineRunner
        if session is not None:
            runner = session.runner
        else:
            all_kwargs: dict[str, Any] = {
                "mode": "predict",
                "verbose": verbose,
                **runner_kwargs,
            }
            if workspace_path is not None:
                all_kwargs["workspace_path"] = workspace_path
            runner = PipelineRunner(**all_kwargs)

        try:
            # Convert Path to str for compatibility with type hints
            model_arg: dict[str, Any] | str | BundleLoader = str(model) if isinstance(model, Path) else model
            if source is not None and source.kind == "host":
                from nirs4all.pipeline.bundle import BundleLoader

                assert isinstance(model, (str, Path))
                model_arg = stack.enter_context(BundleLoader(model, source=source))
            from nirs4all_io import MultimodalDataset

            if isinstance(data, MultimodalDataset):
                raise TypeError("raw multimodal prediction requires a captured DAG-ML artifact")
            data_arg = str(data) if isinstance(data, Path) else data

            # Call the runner's predict method
            y_pred, predictions = runner.predict(
                prediction_obj=model_arg,
                dataset=data_arg,
                dataset_name=name,
                all_predictions=all_predictions,
                verbose=verbose,
            )

            # Extract model info for the result
            model_name = ""
            preprocessing_steps: list[str] = []

            if isinstance(model, dict):
                model_name = model.get("model_name", "")
                raw_pp = model.get("preprocessings", [])
                preprocessing_steps = [raw_pp] if isinstance(raw_pp, str) else list(raw_pp)

            # Handle array output
            if isinstance(y_pred, dict):
                first_key = next(iter(y_pred.keys()), None)
                y_array = y_pred[first_key] if first_key and isinstance(y_pred[first_key], np.ndarray) else np.array([])
                metadata: dict[str, Any] = {"all_folds": y_pred}
            else:
                y_array = y_pred if isinstance(y_pred, np.ndarray) else np.asarray(y_pred)
                metadata = {}

            metadata.update(_relation_metadata_from_predictions(predictions))
            metadata.update(_relation_metadata_from_runner(runner))

            return PredictResult(
                y_pred=y_array,
                metadata=metadata,
                model_name=model_name,
                preprocessing_steps=preprocessing_steps,
            )
        finally:
            if owns_runner:
                runner.close()


def _relation_metadata_from_predictions(predictions: Any) -> dict[str, Any]:
    """Extract relation provenance attached to prediction-row metadata."""
    metadata: dict[str, Any] = {}
    if not hasattr(predictions, "filter_predictions"):
        return metadata
    try:
        rows = predictions.filter_predictions(load_arrays=False)
    except Exception:
        return metadata
    for row in rows:
        row_meta = row.get("metadata") if isinstance(row, Mapping) else None
        if not isinstance(row_meta, Mapping):
            continue
        for key in ("relation_replay_manifest", "relation_materialization_manifest", "feature_lineage", "lineage_warning", "explanation_level"):
            value = row_meta.get(key)
            if isinstance(value, Mapping):
                metadata.setdefault(key, dict(value))
            elif value is not None:
                metadata.setdefault(key, value)
    return metadata


def _relation_metadata_from_runner(runner: PipelineRunner) -> dict[str, Any]:
    """Extract relation replay metadata from the predictor's resolved source."""
    predictor = getattr(runner, "predictor", None)
    resolved = getattr(predictor, "_resolved", None)
    manifest = getattr(resolved, "manifest", None)
    if not isinstance(manifest, Mapping):
        return {}

    relation = manifest.get("relation_replay_manifest")
    if isinstance(relation, Mapping):
        return {"relation_replay_manifest": dict(relation)}
    return {}


def explain(
    model: Any,
    data: Any,
    *,
    name: str = "explanation_dataset",
    session: Any = None,
    verbose: int = 0,
    plots_visible: bool = False,
    n_samples: int | None = None,
    explainer_type: str = "auto",
    engine: str = "legacy",
    **full_shap_params: Any,
) -> Any:
    from nirs4all.api.result import ExplainResult

    if n_samples is not None:
        full_shap_params["n_samples"] = n_samples
    if explainer_type != "auto":
        full_shap_params["explainer_type"] = explainer_type

    # Use session runner if provided, otherwise create new
    runner = session.runner if session is not None else PipelineRunner(mode="explain", verbose=verbose, plots_visible=plots_visible)

    # Convert Path to str for compatibility with type hints
    if isinstance(model, RunResult):
        model = model.best
    model_arg = str(model) if isinstance(model, Path) else model
    data_arg = str(data) if isinstance(data, Path) else data

    # Call the runner's explain method
    shap_results, output_dir = runner.explain(prediction_obj=model_arg, dataset=data_arg, dataset_name=name, shap_params=full_shap_params if full_shap_params else None, verbose=verbose, plots_visible=plots_visible)

    # Extract SHAP values from results
    shap_values = shap_results.get("shap_values")
    feature_names = shap_results.get("feature_names")
    base_value = shap_results.get("expected_value")
    if base_value is None:
        base_value = shap_results.get("base_value")

    # Build visualizations dict from output directory
    visualizations = {}
    if output_dir:
        output_path = Path(output_dir)
        if output_path.exists():
            for f in output_path.glob("*.png"):
                visualizations[f.stem] = f
            for f in output_path.glob("*.html"):
                visualizations[f.stem] = f

    # Determine explainer type from results
    actual_explainer = shap_results.get("explainer_type", explainer_type)

    # Get model name
    model_name = ""
    if isinstance(model, dict):
        model_name = model.get("model_name", "")

    # Count samples
    n_explained = 0
    if shap_values is not None:
        if hasattr(shap_values, "values"):
            n_explained = len(shap_values.values)
        elif isinstance(shap_values, np.ndarray):
            n_explained = len(shap_values)

    return ExplainResult(
        shap_values=shap_values,
        feature_names=feature_names,
        base_value=base_value,
        visualizations=visualizations,
        explainer_type=actual_explainer,
        model_name=model_name,
        n_samples=n_explained,
        explanation_level=shap_results.get("explanation_level"),
        feature_lineage=shap_results.get("feature_lineage") or {},
        lineage_warning=shap_results.get("lineage_warning"),
    )


@contextmanager
def session(**options: Any):
    from types import SimpleNamespace

    runner = PipelineRunner(**options)
    try:
        yield SimpleNamespace(runner=runner)
    finally:
        runner.close()


def retrain(path: str, data: Any) -> RunResult:
    from nirs4all.pipeline.bundle import BundleLoader

    with session(verbose=0, save_artifacts=True) as owned, BundleLoader(path) as source:
        predictions, per_dataset = owned.runner.retrain(source=source, dataset=data, mode="full", dataset_name="retrain", verbose=0)
        return RunResult(predictions=predictions, per_dataset=per_dataset, _workspace_path=owned.runner.workspace_path)
