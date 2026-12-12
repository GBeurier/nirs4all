"""
Module-level run() function for nirs4all.

This module provides the primary entry point for training ML pipelines on NIRS data.
It wraps PipelineRunner.run() with a simpler, more ergonomic interface.

Example:
    >>> import nirs4all
    >>> result = nirs4all.run(
    ...     pipeline=[MinMaxScaler(), PLSRegression(10)],
    ...     dataset="sample_data/regression",
    ...     verbose=1
    ... )
    >>> print(f"Best RMSE: {result.best_rmse:.4f}")
"""

import copy
import importlib.resources
import inspect
import json
import math
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeAlias, Union, cast

import numpy as np

from nirs4all.config.cache_config import CacheConfig
from nirs4all.data import DatasetConfigs
from nirs4all.data.dataset import SpectroDataset
from nirs4all.data.predictions import Predictions
from nirs4all.pipeline import PipelineConfigs, PipelineRunner
from nirs4all.pipeline.engine import (
    DualRunMismatchError,
    DualRunUnsupported,
    report_explicit_legacy_engine,
    resolve_engine,
)

from .result import RunResult
from .session import Session

if TYPE_CHECKING:
    from nirs4all_io import DataProvider, MultimodalDataset

    from .tuning import TunedSingleEstimatorConformalResult


class _RunOptionDefault:
    """Distinguish omitted options from explicit False/None in shared Sessions."""

    def __init__(self, displayed_default: Any) -> None:
        self.displayed_default = displayed_default

    def __repr__(self) -> str:
        return repr(self.displayed_default)


_RUN_DEFAULT_VERBOSE: Any = _RunOptionDefault(1)
_RUN_DEFAULT_TRUE: Any = _RunOptionDefault(True)
_RUN_DEFAULT_FALSE: Any = _RunOptionDefault(False)
_RUN_DEFAULT_NONE: Any = _RunOptionDefault(None)
_RUN_DEFAULT_NAMING: Any = _RunOptionDefault("nirs")
_RUN_DEFAULT_SAVE_CHARTS: Any = _RunOptionDefault(True)


def _session_run_option(session: Session | None, key: str, value: Any, default: Any) -> Any:
    if not isinstance(value, _RunOptionDefault):
        return value
    return session._runner_kwargs.get(key, default) if isinstance(session, Session) else default

# Type aliases for a single pipeline or dataset (not lists)
SinglePipelineSpec: TypeAlias = (
    list[Any]  # List of steps (most common)
    | dict[str, Any]  # Dict configuration
    | str  # Path to YAML/JSON config
    | Path  # Path to config file
    | PipelineConfigs  # Backward compat: existing PipelineConfigs
)

SingleDatasetSpec: TypeAlias = Union[
    str  # Path to data folder
    | Path  # Path to data folder
    | np.ndarray  # X array (y inferred or None)
    | tuple[np.ndarray, ...]  # (X,) or (X, y) or (X, y, metadata)
    | dict[str, Any]  # Dict with X, y, metadata keys
    | SpectroDataset  # Direct SpectroDataset instance
    | DatasetConfigs,  # Backward compat: existing DatasetConfigs
    "MultimodalDataset",  # Named raw modalities owned by IO
    "DataProvider",  # Finite run-scoped data generation
]

# Type aliases that also support lists for batch execution
PipelineSpec: TypeAlias = (
    SinglePipelineSpec | list[SinglePipelineSpec]  # List of pipelines for batch execution
)

DatasetSpec: TypeAlias = (
    SingleDatasetSpec | list[SingleDatasetSpec]  # List of datasets for batch execution
)

_DUAL_COMPATIBILITY_LEDGER_RESOURCE = "compatibility_ledger.json"
_DUAL_MAX_LEDGER_BYTES = 256 * 1024
_DUAL_MAX_TOLERANCE_BANDS = 128
_DUAL_MAX_SAMPLES = 4_096
_DUAL_MAX_FEATURES = 2_048
_DUAL_MAX_FOLDS = 20
_DUAL_MAX_COMPONENTS = 64
_DUAL_MAX_ITERATIONS = 1_000
_DUAL_MAX_MISMATCHES = 256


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
            raise DualRunUnsupported(
                f"engine='dual' refuses a compatibility ledger larger than {_DUAL_MAX_LEDGER_BYTES} bytes"
            )
        ledger = json.loads(ledger_bytes.decode("utf-8"))
    except (FileNotFoundError, ModuleNotFoundError, OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise DualRunUnsupported("engine='dual' requires the packaged compatibility ledger") from error
    if not isinstance(ledger, dict) or not isinstance(ledger.get("tolerance_bands"), list):
        raise DualRunUnsupported("engine='dual' requires a valid compatibility-ledger tolerance_bands list")
    if len(ledger["tolerance_bands"]) > _DUAL_MAX_TOLERANCE_BANDS:
        raise DualRunUnsupported(
            f"engine='dual' refuses more than {_DUAL_MAX_TOLERANCE_BANDS} compatibility-ledger tolerance bands"
        )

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
            raise DualRunUnsupported(
                f"engine='dual' could not resolve one default cross_impl_pipeline/{metric_class} tolerance from the compatibility ledger"
            )
        band = matches[0]
        abs_tol = band.get("abs_tol")
        rel_tol = band.get("rel_tol")
        if (
            not isinstance(band.get("band_id"), str)
            or type(abs_tol) not in (int, float)
            or type(rel_tol) not in (int, float)
        ):
            raise DualRunUnsupported(
                f"engine='dual' found an invalid cross_impl_pipeline/{metric_class} tolerance in the compatibility ledger"
            )
        absolute = cast(int | float, abs_tol)
        relative = cast(int | float, rel_tol)
        try:
            absolute_float = float(absolute)
            relative_float = float(relative)
        except (OverflowError, ValueError) as error:
            raise DualRunUnsupported(
                f"engine='dual' found an invalid cross_impl_pipeline/{metric_class} tolerance in the compatibility ledger"
            ) from error
        if not math.isfinite(absolute_float) or not math.isfinite(relative_float) or absolute_float < 0 or relative_float < 0:
            raise DualRunUnsupported(
                f"engine='dual' found an invalid cross_impl_pipeline/{metric_class} tolerance in the compatibility ledger"
            )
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
        raise DualRunUnsupported(
            f"engine='dual' {leg} leg exposed {len(splits)} validation splits, expected {expected_folds} from the declared KFold"
        )
    if expected_sample_count is not None and set(y_pred_by_sample) != set(range(expected_sample_count)):
        raise DualRunUnsupported(
            f"engine='dual' {leg} leg OOF sample IDs do not exactly cover 0..{expected_sample_count - 1}"
        )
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
    session: Session | None,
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
        raise DualRunUnsupported(
            f"engine='dual' bounds its oracle to at most {_DUAL_MAX_SAMPLES} samples and {_DUAL_MAX_FEATURES} features"
        )
    if (
        not np.issubdtype(X.dtype, np.floating)
        or not np.issubdtype(y.dtype, np.floating)
        or not np.all(np.isfinite(X))
        or not np.all(np.isfinite(y))
    ):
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
        raise DualRunUnsupported(
            f"engine='dual' requires 2..{min(_DUAL_MAX_FOLDS, X.shape[0])} concrete KFold splits"
        )
    model = model_step["model"]
    if type(model.n_components) is not int or not 1 <= model.n_components <= min(_DUAL_MAX_COMPONENTS, X.shape[1]):
        raise DualRunUnsupported(
            f"engine='dual' requires 1..{min(_DUAL_MAX_COMPONENTS, X.shape[1])} PLS components"
        )
    if type(model.max_iter) is not int or not 1 <= model.max_iter <= _DUAL_MAX_ITERATIONS:
        raise DualRunUnsupported(
            f"engine='dual' bounds PLS max_iter to 1..{_DUAL_MAX_ITERATIONS}"
        )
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
    tolerance_values = [
        tolerance.get(key)
        for tolerance in (score_tolerance, prediction_tolerance)
        for key in ("absolute", "relative")
    ]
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
            }
        )
    if legacy_observation["splits"] != native_observation["splits"]:
        _append_dual_mismatch(
            mismatches,
            {
                "field": "validation_splits",
                "legacy": semantics["validation_splits"]["legacy"],
                "native": semantics["validation_splits"]["native"],
                "reason": "exact_value_mismatch",
            }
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
            }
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
            }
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
                    }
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
            }
        )


def _is_pipeline_wrapper_dict(obj: Any) -> bool:
    """Return True for dicts that wrap a full pipeline definition."""
    return isinstance(obj, dict) and any(key in obj for key in ("pipeline", "steps"))


def _is_batch_pipeline_list(pipeline: list[Any]) -> bool:
    """Return True only when every outer item is clearly a full pipeline spec.

    This prevents nested canonical steps such as ``[[...], {...}]`` from being
    misread as a batch of pipelines when they are actually one pipeline with a
    nested list step followed by ordinary steps.
    """
    if not pipeline:
        return False

    saw_pipeline_spec = False
    for item in pipeline:
        if isinstance(item, (PipelineConfigs, str, Path)):
            saw_pipeline_spec = True
            continue
        if isinstance(item, list):
            saw_pipeline_spec = True
            continue
        if _is_pipeline_wrapper_dict(item):
            saw_pipeline_spec = True
            continue
        if isinstance(item, dict) or _looks_like_step(item):
            return False
        return False

    return saw_pipeline_spec


def _is_single_pipeline(pipeline: Any) -> bool:
    """Check if pipeline is a single pipeline definition (not a list of pipelines).

    A single pipeline can be:
    - A PipelineConfigs object
    - A dict (configuration)
    - A str/Path (config file path)
    - A list of steps where steps are NOT themselves lists of steps

    A list of pipelines would be:
    - A list where elements are themselves lists of steps (each inner list is a pipeline)
    """
    if isinstance(pipeline, (PipelineConfigs, dict, str, Path)):
        return True

    if isinstance(pipeline, list):
        if len(pipeline) == 0:
            return True  # Empty list treated as single empty pipeline
        return not _is_batch_pipeline_list(pipeline)

    return True


def _looks_like_step(obj: Any) -> bool:
    """Check if an object looks like a pipeline step.

    Steps can be:
    - sklearn-like objects (have fit/transform/predict methods)
    - Class objects (types)
    - Dicts with step configuration keys
    - None (no-op step)
    """
    if obj is None:
        return True
    if isinstance(obj, type):
        return True  # It's a class
    if isinstance(obj, dict):
        return True
    # Check if it's an instance with sklearn-like interface
    if hasattr(obj, "fit") or hasattr(obj, "transform") or hasattr(obj, "predict"):
        return True
    # Check for nirs4all transforms
    return bool(hasattr(obj, "__class__") and obj.__class__.__module__.startswith("nirs4all"))


def _is_single_dataset(dataset: Any) -> bool:
    """Check if dataset is a single dataset definition (not a list of datasets).

    A single dataset can be:
    - A DatasetConfigs object
    - A SpectroDataset instance
    - A str/Path (data folder path)
    - A numpy array
    - A tuple of arrays (X, y, ...)
    - A dict with X, y keys

    A list of datasets would be:
    - A list where each element is a dataset spec (str, SpectroDataset, dict, array, tuple)
    """
    if isinstance(dataset, (DatasetConfigs, SpectroDataset, str, Path, np.ndarray, tuple)):
        return True

    if isinstance(dataset, dict):
        # A dict could be a dataset config or data dict
        # If it has 'X' or 'features' key, it's a data dict (single dataset)
        # Otherwise it could be a DatasetConfigs-like dict
        return True

    if isinstance(dataset, list):
        if len(dataset) == 0:
            return True  # Empty list treated as single empty dataset

        first = dataset[0]

        # List of SpectroDataset is treated as multi-dataset (handled specially by orchestrator)
        if isinstance(first, SpectroDataset):
            return False

        # List of paths/strings -> multi-dataset
        if isinstance(first, (str, Path)):
            return False

        # List of dicts where each dict is a dataset config -> multi-dataset
        if isinstance(first, dict):
            return False

        # List of arrays or tuples -> multi-dataset
        return not isinstance(first, (np.ndarray, tuple))

    return True


def _normalize_to_list(spec: Any, is_single_fn) -> list[Any]:
    """Normalize a spec (pipeline or dataset) to a list of specs.

    If it's a single spec, wrap it in a list.
    If it's already a list of specs, return as-is.
    """
    if is_single_fn(spec):
        return [spec]
    else:
        return list(spec)


def _run_strict_product(
    pipeline: PipelineSpec,
    dataset: DatasetSpec,
    *,
    engine: str | None,
    allow_fallback: bool,
    **run_kwargs: Any,
) -> "RunResult | TunedSingleEstimatorConformalResult":
    """Run a product-owned request after a fail-closed engine preflight.

    This private boundary deliberately does not extend the frozen public
    :func:`run` signature.  Studio passes its closed request here so direct,
    ambient, dual-oracle, and fallback legacy paths are rejected before
    :func:`run` can prepare a session, inspect inputs, write results, or build
    a :class:`~nirs4all.pipeline.PipelineRunner`.

    Raises:
        ExecutionProfileError: If the request could execute legacy code.
    """
    selected_engine = resolve_engine(engine, execution_profile="strict", allow_fallback=allow_fallback)
    return run(
        pipeline,
        dataset,
        engine=selected_engine,
        allow_fallback=allow_fallback,
        **run_kwargs,
    )


def run(
    pipeline: PipelineSpec,
    dataset: DatasetSpec,
    *,
    name: str = "",
    session: Session | None = None,
    # Common runner options (shortcuts for most-used parameters)
    verbose: int = _RUN_DEFAULT_VERBOSE,
    save_artifacts: bool = _RUN_DEFAULT_TRUE,
    save_charts: bool | None = _RUN_DEFAULT_SAVE_CHARTS,
    plots_visible: bool = _RUN_DEFAULT_FALSE,
    random_state: int | None = _RUN_DEFAULT_NONE,
    refit: bool | dict[str, Any] | list[dict[str, Any]] | None = _RUN_DEFAULT_TRUE,
    cache: Any | None = _RUN_DEFAULT_NONE,
    project: str | None = _RUN_DEFAULT_NONE,
    report_naming: str = _RUN_DEFAULT_NAMING,
    engine: str | None = None,
    native_profile: str | None = None,
    tuning: Any | None = None,
    calibration: Any | None = None,
    terminal_predict: Mapping[str, Any] | None = None,
    results_path: str | Path | None = None,
    allow_fallback: bool = False,
    # All other PipelineRunner options
    **runner_kwargs: Any,
) -> "RunResult | TunedSingleEstimatorConformalResult":
    """Execute a training pipeline on a dataset.

    This is the primary entry point for training ML pipelines on NIRS data.
    It provides a simpler interface than creating PipelineRunner and config
    objects directly.

    Args:
        pipeline: Pipeline definition. Can be:
            - List of steps (most common): ``[MinMaxScaler(), PLSRegression(10)]``
            - Dict with steps: ``{"steps": [...], "name": "my_pipeline"}``
              or the public wrapper alias ``{"pipeline": [...], "name": "my_pipeline"}``
            - Path to YAML/JSON config file: ``"configs/my_pipeline.yaml"``
            - PipelineConfigs object (backward compatibility)
            - **List of pipelines**: ``[pipeline1, pipeline2, ...]`` - each
              pipeline is executed independently (cartesian product with datasets)

        dataset: Dataset definition. Can be:
            - Path to data folder: ``"sample_data/regression"``
            - Numpy arrays: ``(X, y)`` or ``X`` alone
            - Dict with arrays: ``{"X": X, "y": y, "metadata": meta}``
            - SpectroDataset instance
            - IO DataProvider: PLAN executes once before cross-validation.
              A ``generate_view`` callback can then provide attested raw
              train/validation/refit views for supported splitters and concrete
              model or per-source branch shapes. This bounded DAG-ML profile
              requires ``refit=True`` and ``save_artifacts=False``; it also
              supports N4M random-search tuning and an isolated Python worker.
              See the multimodal data guide for the exact supported shapes.
            - List of SpectroDataset instances (multi-dataset)
            - DatasetConfigs object (backward compatibility)
            - **List of datasets**: ``[dataset1, dataset2, ...]`` - each
              dataset is used with each pipeline (cartesian product)

        name: Optional pipeline name for identification and logging.
            If not provided, a name will be generated.

        session: Optional Session object for resource reuse across multiple
            runs. When provided, shares workspace and configuration.
            Omitted runner shortcuts inherit the Session's configuration;
            explicit values (including False or None) override it.

        verbose: Verbosity level (0=quiet, 1=info, 2=debug, 3=trace).
            Default: 1

        save_artifacts: Whether to save binary artifacts (models, transformers).
            Default: True

        save_charts: Whether to save charts and visual outputs. When omitted,
            defaults to False for portable native execution and True for the
            general DAG-ML and explicit legacy execution paths.

        plots_visible: Whether to display plots interactively.
            Default: False

        random_state: Random seed for reproducibility.
            Default: None (no seeding)

        refit: Refit configuration. After cross-validation selects the
            winning pipeline variant(s), retrain on the full training set.
            - ``True``: Refit top 1 by RMSECV (default).
            - ``False`` or ``None``: Disable refit.
            - ``dict``: Single criterion, e.g. ``{"top_k": 3, "ranking": "mean_val"}``.
            - ``list[dict]``: Multiple criteria for union selection, e.g.
              ``[{"top_k": 3, "ranking": "rmsecv"}, {"top_k": 1, "ranking": "mean_val"}]``.
            Ranking methods: ``"rmsecv"`` (OOF concatenated val score),
            ``"mean_val"`` (mean of individual fold val scores).

        cache: Optional CacheConfig for step-level caching.
            - ``None``: Use default CacheConfig (step cache OFF, CoW snapshots ON).
            - ``CacheConfig(step_cache_enabled=True)``: Enable step caching.

        project: Optional project name to tag the run with.  If the project
            does not exist yet it will be created automatically.

        report_naming: Naming convention for metrics in reports and summaries.
            - ``"nirs"`` (default): Chemometrics terminology (RMSECV, RMSEP, etc.)
            - ``"ml"``: Machine learning terminology (CV_Score, Test_Score, etc.)
            - ``"auto"``: Auto-detect based on context (defaults to "nirs")
            Affects column headers in final summary tables. Internal variable names
            use ML conventions regardless of this setting.

        engine: Execution backend selector. Without an explicit argument or ``N4A_ENGINE``,
            capabilities are checked before execution: portable Methods Archive V2 requests use
            ``"native"``; general Python requests use ``"dag-ml"``. An explicit ``"native"`` is
            strict and never retries through another engine. ``result.execution_engine`` reports
            the actual backend. Explicit ``"legacy"`` runs the pure-Python orchestrator as a
            compatibility path. Explicit ``"dual"`` runs a bounded, native-first parity oracle for
            exact NumPy ``(X, y)`` regression, ``KFold(shuffle=False)``, and one
            ``PLSRegression`` model. It validates native OOF evidence before invoking the temporary
            legacy oracle, compares ledger-governed scores/predictions, removes the legacy workspace,
            and returns the native result. Every other dual shape fails closed before execution.
            Native engine overrides remain available through ``$N4A_ENGINE``; legacy rollback always
            requires the explicit public ``engine="legacy"`` selector.

        native_profile: Explicit closed native profile. ``"n4m.pls_role_pipeline.v1"``
            supports PLS ``scale`` and ``n_components`` controls for train/REFIT,
            and the model step's native ``finetune_params``. Requires an explicit
            standalone ``engine="native"`` run. Omitting it preserves the
            historical portable PLS and general DAG profiles.
            ``"nirs4all.n4a.container.v1"`` produces a canonical Core ``.n4a``
            container through Core's single fit (native recipe plus ``dataset=<IO record
            path or bytes>`` and ``source_id=<id>``); ``random_state``,
            tuning, calibration, sessions and ``workspace_path`` are refused, and
            ``result.export`` only writes the already sealed bytes.

        tuning: Typed native tuning specification for the currently supported
            DAG-ML subset. With ``engine="dag-ml"``, this supports explicit
            array datasets, a single estimator or linear sklearn-like
            transformer→estimator chain, Optuna/n4m-compatible ``space``,
            required ``score_data`` for objective scoring, optional
            ``winner`` projection, workspace persistence/resume, and optional
            conformal ``calibration``. Broader DAG branch/merge graphs,
            dataset loaders, arbitrary structural model selection and legacy
            execution remain fail-closed. Deterministic model-local
            ``finetune_params`` grids are still the native path for the older
            graph-generation subset.

        calibration: Optional top-level conformal calibration payload for the
            currently supported native tuning subset. This is equivalent to
            ``tuning["calibration"]`` and requires ``run(tuning=..., engine="dag-ml")``.
            Calibration evidence is derived from ``tuning["winner"]``; arbitrary
            legacy runs and payloads that supply their own ``calibration_data`` remain
            fail-closed.

        results_path: Native results output root (dag-ml engine only, P3 Slice 2b-i; OFF by default).
            When given, the dag-ml run ADDITIONALLY writes a native results directory
            ``<results_path>/<run_id>/`` (``manifest.json`` + the verbatim ``score_set.json`` +
            ``predictions.parquet``); ``$N4A_NATIVE_RESULTS`` enables it env-only, defaulting to
            ``./nirs4all_results/<run_id>/``. ``None`` + unset env → nothing is written and the run is
            behaviorally identical to today. The legacy SQLite+Parquet+joblib workspace is untouched;
            an explicit ``results_path`` is threaded as a named ``run()`` parameter (not a runner_kwarg),
            so it bypasses the dag-ml runner_kwarg allowlist. It has no effect on ``engine="legacy"``.

        allow_fallback: Frozen compatibility parameter. ``False`` is required for native engines;
            ``True`` is rejected before input inspection. Select ``engine="legacy"`` explicitly to use
            the rollback lane (where this parameter has no effect).

        **runner_kwargs: Additional PipelineRunner parameters. See
            PipelineRunner.__init__ for full list. Common options:
            - workspace_path: Workspace root directory
            - continue_on_error: Whether to continue on step failures
            - show_spinner: Whether to show progress spinners
            - log_file: Whether to write logs to disk
            - log_format: Output format ("pretty", "minimal", "json")
            - show_progress_bar: Whether to show progress bars
            - max_generation_count: Max pipeline combinations (for generators)

    Returns:
        RunResult containing:
            - predictions: Predictions object with all pipeline results
            - per_dataset: Dictionary with per-dataset execution details
            - best: Best prediction entry (convenience accessor)
            - best_score: Best model's primary test score
            - best_rmse, best_r2, best_accuracy: Score shortcuts

        Use ``result.top(n=5)`` to get top N predictions, or
        ``result.export("path.n4a")`` to export the best model. Results
        trained from generated views cannot yet export a replayable model.
        When ``run(tuning=..., calibration=...)`` or nested
        ``tuning["calibration"]`` is supplied, returns a
        ``TunedSingleEstimatorConformalResult`` containing both the tuned
        ``run`` result and the calibrated conformal ``calibrated`` result.

    Raises:
        ValueError: If pipeline or dataset format is invalid.
        FileNotFoundError: If pipeline config or dataset path doesn't exist.
        DualRunUnsupported: If the explicit dual request, native capability, packaged ledger, or
            concrete OOF evidence is outside the bounded oracle contract.
        DualRunMismatchError: If the native and explicit temporary legacy legs differ outside the
            ledger tolerances.

    Examples:
        Simple usage with list of steps:

        >>> import nirs4all
        >>> from sklearn.preprocessing import MinMaxScaler
        >>> from sklearn.cross_decomposition import PLSRegression
        >>>
        >>> result = nirs4all.run(
        ...     pipeline=[MinMaxScaler(), PLSRegression(10)],
        ...     dataset="sample_data/regression",
        ...     verbose=1
        ... )
        >>> print(f"Best RMSE: {result.best_rmse:.4f}")

        With cross-validation and multiple models:

        >>> from sklearn.model_selection import ShuffleSplit
        >>>
        >>> result = nirs4all.run(
        ...     pipeline=[
        ...         MinMaxScaler(),
        ...         ShuffleSplit(n_splits=3),
        ...         {"model": PLSRegression(10)}
        ...     ],
        ...     dataset="sample_data/regression",
        ...     name="PLS_experiment",
        ...     verbose=2,
        ...     save_artifacts=True
        ... )

        Multiple pipelines executed independently:

        >>> pipeline_pls = [MinMaxScaler(), PLSRegression(10)]
        >>> pipeline_rf = [StandardScaler(), RandomForestRegressor()]
        >>>
        >>> result = nirs4all.run(
        ...     pipeline=[pipeline_pls, pipeline_rf],  # Two independent pipelines
        ...     dataset="sample_data/regression",
        ...     verbose=1
        ... )
        >>> print(f"Total configs: {result.num_predictions}")

        Cartesian product of pipelines × datasets:

        >>> pipelines = [pipeline1, pipeline2, pipeline3]
        >>> datasets = [dataset_a, dataset_b]
        >>>
        >>> # Runs 6 combinations: p1×da, p1×db, p2×da, p2×db, p3×da, p3×db
        >>> result = nirs4all.run(
        ...     pipeline=pipelines,
        ...     dataset=datasets,
        ...     verbose=1
        ... )

        Using a session for multiple runs:

        >>> with nirs4all.session(verbose=1) as s:
        ...     r1 = nirs4all.run(pipeline1, data, session=s)
        ...     r2 = nirs4all.run(pipeline2, data, session=s)
        ...     print(f"Pipeline 1: {r1.best_score:.4f}")
        ...     print(f"Pipeline 2: {r2.best_score:.4f}")

        Export the best model:

        >>> result = nirs4all.run(pipeline, dataset)
        >>> result.export("exports/best_model.n4a")

    See Also:
        - :func:`nirs4all.predict`: Make predictions with a trained model
        - :func:`nirs4all.explain`: Generate SHAP explanations
        - :func:`nirs4all.session`: Create execution session for resource reuse
        - :class:`nirs4all.PipelineRunner`: Direct runner access for advanced use
    """

    from .run_selection import select_run_engine

    # A serialized native recipe is loaded strictly: root parameters and generators are refused, never dropped.
    # The canonical .n4a profile hands its recipe to Core unchanged, and a native session owns its exact pipeline.
    if engine == "native" and native_profile != "nirs4all.n4a.container.v1" and (
        isinstance(pipeline, (str, Path))
        or (isinstance(pipeline, Mapping) and not {"pipeline", "steps"}.isdisjoint(pipeline))
        or PipelineConfigs.is_serialized_steps(pipeline)
    ):
        from .native_session import NativeMethodsSession

        if not isinstance(session, NativeMethodsSession):
            pipeline = PipelineConfigs.load_native_steps(pipeline)

    # Resolve the shared Session defaults before capability selection. Explicit
    # False and None retain their public meaning and override configuration.
    verbose = _session_run_option(session, "verbose", verbose, 1)
    save_artifacts = _session_run_option(session, "save_artifacts", save_artifacts, True)
    save_charts = _session_run_option(session, "save_charts", save_charts, None)
    plots_visible = _session_run_option(session, "plots_visible", plots_visible, False)
    random_state = _session_run_option(session, "random_state", random_state, None)
    refit = _session_run_option(session, "refit", refit, True)
    cache = _session_run_option(session, "cache", cache, None)
    project = _session_run_option(session, "project", project, None)
    report_naming = _session_run_option(session, "report_naming", report_naming, "nirs")
    if isinstance(session, Session):
        public_keys = {"verbose", "save_artifacts", "save_charts", "plots_visible", "random_state", "refit", "cache", "project", "report_naming", "engine", "tuning", "calibration", "results_path"}
        runner_kwargs = {**{key: value for key, value in session._runner_kwargs.items() if key not in public_keys}, **runner_kwargs}

    if native_profile is not None:
        from .native_n4a import CANONICAL_N4A_NATIVE_PROFILE

        if native_profile == CANONICAL_N4A_NATIVE_PROFILE:
            if engine != "native":
                raise ValueError("native_profile requires explicit engine='native'")
            if allow_fallback:
                raise ValueError("native_profile requires a standalone native run without fallback")
            if save_charts is not None and type(save_charts) is not bool:
                raise TypeError("save_charts must be a bool or None")
            from .native_n4a import run_native_n4a

            return run_native_n4a(
                pipeline, dataset, name=name, verbose=verbose, save_artifacts=save_artifacts,
                save_charts=bool(save_charts), plots_visible=plots_visible, random_state=random_state,
                refit=refit, cache=cache, project=project, report_naming=report_naming,
                results_path=results_path, session=session, tuning=tuning, calibration=calibration,
                terminal_predict=terminal_predict, runner_kwargs=runner_kwargs,
            )

        from nirs4all.pipeline.dagml.native_pls_phase_controls import NATIVE_PLS_PHASE_PROFILE

        if native_profile != NATIVE_PLS_PHASE_PROFILE:
            raise ValueError(f"unsupported native_profile: {native_profile!r}")
        if engine != "native":
            raise ValueError("native_profile requires explicit engine='native'")
        if allow_fallback or session is not None:
            raise ValueError("native_profile requires a standalone native run without fallback")
        if save_charts is not None and type(save_charts) is not bool:
            raise TypeError("save_charts must be a bool or None")
        if tuning is not None or calibration is not None or terminal_predict is not None:
            raise NotImplementedError("native PLS phase controls use the model's finetune_params; run-level tuning/calibration/terminal_predict are unsupported")
        from .native_archive_training import run_native_methods_archive

        return run_native_methods_archive(
            pipeline, dataset, name=name, verbose=verbose,
            save_artifacts=save_artifacts, save_charts=False if save_charts is None else save_charts,
            plots_visible=plots_visible, random_state=random_state, refit=refit,
            cache=cache, project=project, report_naming=report_naming,
            results_path=results_path, runner_kwargs=runner_kwargs, native_profile=native_profile,
        )

    selected_engine = select_run_engine(
        engine, pipeline, dataset, allow_fallback=allow_fallback, session=session,
        save_artifacts=save_artifacts, save_charts=save_charts, plots_visible=plots_visible,
        random_state=random_state, refit=refit, cache=cache, project=project,
        report_naming=report_naming, tuning=tuning, calibration=calibration,
        results_path=results_path, runner_kwargs=runner_kwargs,
    )
    if save_charts is None:
        save_charts = selected_engine != "native"
    elif not isinstance(save_charts, bool):
        raise TypeError("save_charts must be a bool or None")
    report_explicit_legacy_engine(engine, selected_engine, operation="run")
    if selected_engine == "legacy" and isinstance(session, Session):
        session._prepare_legacy_access("run")
    if selected_engine == "native" and isinstance(session, Session):
        session._prepare_native_run()
    if terminal_predict is not None and selected_engine != "native":
        raise ValueError("terminal_predict is available only with engine='native'")

    from nirs4all.pipeline.dagml.data_provider import prepare_data_provider

    dataset = prepare_data_provider(
        dataset, engine=selected_engine, should_stop=runner_kwargs.get("should_stop"),
        pipeline=pipeline, refit=refit, tuning=tuning, calibration=calibration,
        terminal_predict=terminal_predict, save_artifacts=save_artifacts,
        project=project, runner_kwargs=runner_kwargs, session=session,
        random_state=random_state,
    )

    # Keep main's published extended Methods lane alongside the V1 Core-archive minimum. The latter
    # remains the default for plain portable PLS requests; only capabilities it does not represent
    # (nested PLS→Ridge, controller-owned tuning/calibration, terminal predict, native sessions) enter
    # the richer lane. Both paths are strict and callback-free, and neither can reach PipelineRunner.
    from .native_session import NativeMethodsSession

    native_methods_session = isinstance(session, NativeMethodsSession)
    native_stacking = False
    if selected_engine == "native" and isinstance(pipeline, list):
        from nirs4all.pipeline.dagml.detect import _detect_stacking_branch

        native_stacking = _detect_stacking_branch(pipeline) is not None
    if selected_engine == "native" and (
        native_methods_session
        or native_stacking
        or terminal_predict is not None
        or tuning is not None
        or calibration is not None
    ):
        if not isinstance(pipeline, list):
            raise TypeError("engine='native' requires a list pipeline")
        if not isinstance(dataset, Mapping):
            raise TypeError("engine='native' requires an explicit mapping dataset")
        if native_methods_session:
            assert isinstance(session, NativeMethodsSession)
            if terminal_predict is not None or tuning is not None or calibration is not None:
                raise NotImplementedError(
                    "native sessions cannot combine run-local terminal prediction, tuning, or calibration"
                )
            if pipeline is not session.pipeline:
                raise ValueError("engine='native' run() requires the session's exact pipeline object")
            if random_state is not None and random_state != session.random_state:
                raise ValueError("engine='native' run() random_state must match the NativeMethodsSession")
            return session.run(dataset)

        from .native_training import run_native_methods

        return run_native_methods(
            pipeline,
            dataset,
            name=name,
            save_artifacts=save_artifacts,
            save_charts=save_charts,
            plots_visible=plots_visible,
            random_state=random_state,
            refit=refit if isinstance(refit, bool) or refit is None else None,
            cache=cache,
            project=project,
            report_naming=report_naming,
            results_path=results_path,
            runner_kwargs=runner_kwargs,
            tuning=tuning,
            calibration=calibration,
            terminal_predict=terminal_predict,
        )
    if native_methods_session:
        raise ValueError("NativeMethodsSession requires engine='native'; it never falls back to another engine")
    if selected_engine == "dual" and (tuning is not None or calibration is not None):
        raise DualRunUnsupported("engine='dual' does not support tuning or calibration; use the strict run() oracle subset")
    if selected_engine == "native" and (tuning is not None or calibration is not None):
        raise NotImplementedError(
            "engine='native' currently supports the strict Archive V2 Methods training subset only"
        )

    if calibration is not None:
        if tuning is None:
            raise NotImplementedError("run(calibration=...) currently requires run(tuning=..., engine='dag-ml') with an explicit tuning.winner")
        tuning = _coerce_public_tuning_payload(tuning)
        if not isinstance(tuning, Mapping):
            raise TypeError("run(tuning=...) must be a mapping when run(calibration=...) is supplied")
        if tuning.get("calibration") is not None:
            raise ValueError("provide conformal calibration either as run(calibration=...) or tuning.calibration, not both")
        tuning = dict(tuning)
        tuning["calibration"] = _coerce_public_runtime_payload(calibration)

    if tuning is not None:
        tuning = _coerce_public_tuning_payload(tuning)
        if selected_engine == "dag-ml":
            from nirs4all.pipeline.dagml.structural_tuning import is_structural_tuning_pipeline, run_structural_tuning

            if is_structural_tuning_pipeline(pipeline):
                if calibration is not None:
                    raise ValueError("structural tuning does not support calibration")
                return cast(RunResult, run_structural_tuning(pipeline, dataset, tuning, run_options={
                    **runner_kwargs, "name": name, "verbose": verbose, "save_artifacts": save_artifacts,
                    "save_charts": save_charts, "plots_visible": plots_visible, "random_state": random_state,
                    "refit": refit, "cache": cache, "project": project, "report_naming": report_naming,
                    "results_path": results_path, "session": session,
                }))
            import nirs4all_io

            if isinstance(dataset, getattr(nirs4all_io, "MultimodalDataset", ())):
                from nirs4all.pipeline.dagml.multimodal_tuning import run_multimodal_tuning

                if session is not None or calibration is not None:
                    raise ValueError("multimodal tuning currently requires a standalone run without calibration")
                tuning_run_options = {
                    **runner_kwargs, "name": name, "verbose": verbose, "save_artifacts": save_artifacts,
                    "save_charts": save_charts, "plots_visible": plots_visible, "random_state": random_state,
                    "refit": refit, "cache": cache, "project": project, "report_naming": report_naming,
                    "results_path": results_path,
                }
                if getattr(dataset, "_generated_view_store", None) is not None:
                    from nirs4all.pipeline.dagml.in_process_runner import in_process_enabled

                    if not in_process_enabled():
                        from nirs4all.pipeline.dagml.generated_hpo_subprocess import run_generated_hpo_subprocess

                        return cast(RunResult, run_generated_hpo_subprocess(
                            pipeline, dataset, tuning, run_options=tuning_run_options,
                        ))
                return cast(RunResult, run_multimodal_tuning(
                    pipeline, dataset, tuning, run_options=tuning_run_options,
                ))
            return _run_single_estimator_tuning_subset(
                pipeline,
                dataset,
                tuning,
                name=name,
                runner_kwargs=runner_kwargs,
            )
        from nirs4all.pipeline.dagml.tuning_contracts import DagMLTuningNotImplementedError, parse_tuning_spec

        tuning_spec = parse_tuning_spec(_tuning_spec_payload(tuning))
        raise DagMLTuningNotImplementedError(tuning_spec)

    if selected_engine == "native":
        from .native_archive_training import run_native_methods_archive

        return cast(
            RunResult,
            run_native_methods_archive(
                pipeline,
                dataset,
                name=name,
                verbose=verbose,
                save_artifacts=save_artifacts,
                save_charts=save_charts,
                plots_visible=plots_visible,
                random_state=random_state,
                refit=refit,
                cache=cache,
                project=project,
                report_naming=report_naming,
                results_path=results_path,
                session=session,
                runner_kwargs=runner_kwargs,
            ),
        )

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

        result = RunResult(
            predictions=all_predictions,
            per_dataset=all_per_dataset,
            _runner=runner,
            _owns_runner=session is None,
            _workspace_path=runner.workspace_path,
            _per_model_selections=per_model_selections,
        )

        # For non-session runs, detach from the runner immediately to release
        # the DB connection.  Export operations will re-open the store on demand.
        if session is None:
            result.detach()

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
        expected_folds = pipeline[0].get_n_splits()  # type: ignore[index,union-attr]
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
            raise DualRunUnsupported(
                "engine='dual' requires a supported native DAG-ML counterpart; no legacy fallback was run and no legacy oracle was invoked"
            ) from error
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

    # The general DAG profile was selected before execution. Capability and
    # availability errors become typed errors; ordinary operator failures
    # propagate untouched. Neither case reruns work on the legacy engine.
    if selected_engine == "dag-ml":
        from nirs4all.pipeline.dagml.errors import DagMlUnavailable, DagMlUnsupported
        from nirs4all.pipeline.dagml.public_batch import run_dagml_public
        from nirs4all.pipeline.dagml.rt import RtError

        def _native_error(exc: Exception) -> RunResult:
            """Map a native capability/backend refusal to the public typed error envelope."""
            rt_error = RtError.from_dagml_error(exc, verb="run")
            raise rt_error from exc

        try:
            # Forward public options explicitly. The DAG boundary validates
            # unsupported capabilities before execution; failures never retry
            # on legacy. Persistence projects the scored result and captured
            # fitted artifacts, not a second training run during export.
            return run_dagml_public(
                pipeline,
                dataset,
                name=name,
                random_state=random_state,
                refit=refit,
                project=project,
                session=session,
                cache=cache,
                runner_kwargs=runner_kwargs,
                save_charts=save_charts,
                plots_visible=plots_visible,
                results_path=results_path,
                verbose=verbose,
                save_artifacts=save_artifacts,
                report_naming=report_naming,
            )
        except DagMlUnavailable as e:
            return _native_error(e)
        except (DagMlUnsupported, NotImplementedError) as e:
            return _native_error(e)

    assert selected_engine == "legacy"
    return _run_legacy()


# Keep the frozen introspection contract while using omission sentinels inside
# the call implementation. Outside a configured Session these are exactly the
# effective defaults; explicit arguments always override Session configuration.
run.__signature__ = inspect.signature(run).replace(parameters=[  # type: ignore[attr-defined]
    parameter.replace(
        default=parameter.default.displayed_default,
        annotation=bool if parameter.name == "save_charts" else parameter.annotation,
    )
    if isinstance(parameter.default, _RunOptionDefault) else parameter
    for parameter in inspect.signature(run).parameters.values()
])


def _run_single_estimator_tuning_subset(
    pipeline: Any,
    dataset: Any,
    tuning: Any,
    *,
    name: str,
    runner_kwargs: dict[str, Any],
) -> RunResult:
    """Run the currently supported public ``run(tuning=...)`` subset.

    The supported subset is intentionally narrow: single-estimator pipeline,
    explicit array dataset, and explicit ``tuning.score_data``. Broader pipeline
    syntax remains fail-closed through ``DagMLTuningNotImplementedError``.
    """

    from nirs4all.api.tuning import tune_single_estimator
    from nirs4all.pipeline.dagml.tuning_contracts import DagMLTuningNotImplementedError, parse_tuning_spec

    tuning_spec_payload = _tuning_spec_payload(tuning)
    tuning_spec = parse_tuning_spec(tuning_spec_payload)
    execution_tuning_spec = tuning_spec
    (
        X_score,
        y_score,
        score_metric,
        score_sample_ids,
        score_groups,
        score_metadata,
        score_extractor,
    ) = _score_data_for_run(tuning)

    X, y, sample_ids, groups, metadata = _raw_array_tuning_dataset(dataset)
    from nirs4all.pipeline.dagml.target_missing import missing_target_rows

    if missing_target_rows(y).any():
        raise ValueError(
            "run(tuning=...) requires complete targets; run() without tuning= (including finetune_params) "
            "excludes samples with a missing target from training and scoring and predicts them"
        )
    winner_payload = _optional_mapping_value(tuning, "winner")
    (
        winner_x,
        winner_y_true,
        winner_score,
        winner_metric,
        winner_sample_ids,
        winner_dataset_name,
        winner_model_name,
        winner_task_type,
        winner_metadata,
    ) = _winner_payload_for_run(winner_payload)
    workspace_path = runner_kwargs.get("workspace_path")
    workspace_tuning_id = _optional_mapping_single_alias(
        tuning,
        "run(tuning=...).workspace_tuning_id",
        "workspace_tuning_id",
        "tuning_id",
    )
    resume_tuning_result = None
    if tuning_spec.resume:
        if workspace_path is None or not workspace_tuning_id:
            raise ValueError("run(tuning.resume=True) requires workspace_path and tuning.workspace_tuning_id")
        from nirs4all.api.tuning import load_workspace_tuning_result

        resume_tuning_result = load_workspace_tuning_result(workspace_path, workspace_tuning_id)
        execution_tuning_spec = parse_tuning_spec({**tuning_spec_payload, "resume": False})
        if resume_tuning_result.tuning.fingerprint != execution_tuning_spec.fingerprint:
            raise ValueError("workspace tuning result does not match the requested run(tuning=...) contract")
    try:
        result = tune_single_estimator(
            pipeline,
            X,
            y,
            execution_tuning_spec,
            X_score=None if score_extractor is not None else X_score,
            y_score=None if score_extractor is not None else y_score,
            score_extractor=score_extractor,
            score_metric=None if score_extractor is not None else score_metric,
            score_sample_ids=None if score_extractor is not None else score_sample_ids,
            score_groups=None if score_extractor is not None else score_groups,
            score_metadata=None if score_extractor is not None else score_metadata,
            sample_ids=sample_ids,
            groups=groups,
            metadata=metadata,
            workspace_path=workspace_path,
            workspace_name=name,
            workspace_tuning_id=workspace_tuning_id,
            workspace_metadata=_optional_mapping_value(tuning, "workspace_metadata"),
            resume_tuning_result=resume_tuning_result,
            resume_tuning_id=workspace_tuning_id,
            winner_x=winner_x,
            winner_y_true=winner_y_true,
            winner_score=winner_score,
            winner_metric=winner_metric,
            winner_sample_ids=winner_sample_ids,
            winner_dataset_name=winner_dataset_name,
            winner_model_name=winner_model_name,
            winner_task_type=winner_task_type,
            winner_metadata=winner_metadata,
            calibration=_calibration_payload_for_run(tuning, workspace_path=workspace_path, workspace_name=name),
        )
    except (NotImplementedError, TypeError) as exc:
        raise DagMLTuningNotImplementedError(tuning_spec) from exc
    return cast(RunResult, result)


def _tuning_spec_payload(tuning: Any) -> dict[str, Any]:
    from nirs4all.pipeline.dagml.tuning_contracts import SUPPORTED_TUNING_KEYS

    if not isinstance(tuning, dict):
        if not isinstance(tuning, Mapping):
            raise TypeError("run(tuning=...) must be a mapping")
        tuning = dict(tuning)
    allowed_runtime_keys = {
        "calibration",
        "score_data",
        "tuning_id",
        "winner",
        "workspace_metadata",
        "workspace_tuning_id",
    }
    unknown = sorted(set(tuning) - set(SUPPORTED_TUNING_KEYS) - allowed_runtime_keys)
    if unknown:
        raise ValueError(f"run(tuning=...) does not support keys {unknown}")
    return {key: value for key, value in tuning.items() if key in SUPPORTED_TUNING_KEYS}


def _coerce_public_tuning_payload(tuning: Any) -> Any:
    to_dict = getattr(tuning, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    return tuning


def _coerce_public_runtime_payload(payload: Any) -> Any:
    to_dict = getattr(payload, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    return payload


def _mapping_value(payload: Any, key: str, label: str) -> Mapping[str, Any]:
    if not isinstance(payload, Mapping):
        raise TypeError("run(tuning=...) must be a mapping")
    value = payload.get(key)
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    return value


def _score_data_for_run(tuning: Any) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
    if not isinstance(tuning, Mapping):
        raise TypeError("run(tuning=...) must be a mapping")
    if "score_data" not in tuning:
        raise ValueError("run(tuning=...).score_data must be supplied")
    value = tuning.get("score_data")
    if isinstance(value, tuple | list):
        if len(value) < 2:
            raise ValueError("run(tuning=...).score_data tuple/list must contain (X_score, y_score)")
        if len(value) > 5:
            raise ValueError("run(tuning=...).score_data tuple/list supports at most (X_score, y_score, sample_ids, groups, metadata)")
        return (
            value[0],
            value[1],
            None,
            value[2] if len(value) > 2 else None,
            value[3] if len(value) > 3 else None,
            value[4] if len(value) > 4 else None,
            None,
        )
    if not isinstance(value, Mapping):
        raise ValueError("run(tuning=...).score_data must be a mapping or tuple/list")
    _validate_score_data_aliases(value)
    if "dataset" in value or "spectro_dataset" in value:
        X_score, y_score, sample_ids, groups, metadata = _spectro_dataset_arrays(
            value,
            label="run(tuning=...).score_data",
            forbid_xy=True,
            identity_label="score",
        )
        score_metric = _optional_mapping_single_alias(value, "run(tuning=...).score_data metric", "metric", "score_metric")
        score_extractor = _score_extractor_for_run(
            value,
            X_score,
            y_score,
            score_metric,
            _optional_mapping_first(tuning, "metric"),
            sample_ids,
            groups,
            metadata,
        )
        return (
            X_score,
            y_score,
            score_metric,
            sample_ids,
            groups,
            metadata,
            score_extractor,
        )
    X_score = _optional_mapping_single_alias(value, "run(tuning=...).score_data features", "X", "X_score")
    y_score = _optional_mapping_single_alias(value, "run(tuning=...).score_data target", "y", "y_score")
    if X_score is None or y_score is None:
        raise ValueError("run(tuning=...).score_data requires X/y or X_score/y_score")
    score_metric = _optional_mapping_single_alias(value, "run(tuning=...).score_data metric", "metric", "score_metric")
    score_sample_ids = _optional_mapping_single_alias(
        value,
        "run(tuning=...).score_data sample_ids",
        "sample_ids",
        "score_sample_ids",
        "prediction_sample_ids",
        "physical_sample_ids",
    )
    score_groups = _optional_mapping_single_alias(value, "run(tuning=...).score_data groups", "groups", "score_groups")
    score_metadata = _optional_mapping_single_alias(value, "run(tuning=...).score_data metadata", "metadata", "score_metadata")
    score_extractor = _score_extractor_for_run(
        value,
        X_score,
        y_score,
        score_metric,
        _optional_mapping_first(tuning, "metric"),
        score_sample_ids,
        score_groups,
        score_metadata,
    )
    return (
        X_score,
        y_score,
        score_metric,
        score_sample_ids,
        score_groups,
        score_metadata,
        score_extractor,
    )


def _score_extractor_for_run(
    score_data: Mapping[str, Any],
    X_score: Any,
    y_score: Any,
    score_metric: Any,
    tuning_metric: Any,
    score_sample_ids: Any,
    score_groups: Any,
    score_metadata: Any,
) -> Any:
    conformal_calibration = _optional_mapping_single_alias(
        score_data,
        "run(tuning=...).score_data conformal_calibration",
        "conformal_calibration",
        "conformal_score_calibration",
    )
    if conformal_calibration is None:
        return None
    _validate_conformal_score_calibration_aliases(conformal_calibration)
    from nirs4all.pipeline.dagml.pipeline_objective import make_conformal_prediction_score_extractor

    coverage = _optional_mapping_single_alias(
        score_data,
        "run(tuning=...).score_data conformal_coverage",
        "conformal_coverage",
        "coverage",
    )
    return make_conformal_prediction_score_extractor(
        score_metric or tuning_metric or "rmse",
        X_score,
        y_score,
        conformal_calibration,
        coverage=0.9 if coverage is None else coverage,
        sample_ids=score_sample_ids,
        groups=score_groups,
        metadata=score_metadata,
    )


def _validate_score_data_aliases(score_data: Mapping[str, Any]) -> None:
    _optional_mapping_single_alias(score_data, "run(tuning=...).score_data dataset", "dataset", "spectro_dataset")
    _optional_mapping_single_alias(score_data, "run(tuning=...).score_data features", "X", "X_score")
    _optional_mapping_single_alias(score_data, "run(tuning=...).score_data target", "y", "y_score")
    _optional_mapping_single_alias(score_data, "run(tuning=...).score_data metric", "metric", "score_metric")
    _optional_mapping_single_alias(
        score_data,
        "run(tuning=...).score_data sample_ids",
        "sample_ids",
        "score_sample_ids",
        "prediction_sample_ids",
        "physical_sample_ids",
    )
    _optional_mapping_single_alias(score_data, "run(tuning=...).score_data groups", "groups", "score_groups")
    _optional_mapping_single_alias(score_data, "run(tuning=...).score_data metadata", "metadata", "score_metadata")
    _optional_mapping_single_alias(
        score_data,
        "run(tuning=...).score_data conformal_calibration",
        "conformal_calibration",
        "conformal_score_calibration",
    )
    _optional_mapping_single_alias(
        score_data,
        "run(tuning=...).score_data conformal_coverage",
        "conformal_coverage",
        "coverage",
    )
    if ("dataset" in score_data or "spectro_dataset" in score_data) and any(key in score_data for key in ("X", "X_score", "y", "y_score")):
        raise ValueError("run(tuning=...).score_data dataset-backed mappings must not also provide X/y arrays")


def _validate_conformal_score_calibration_aliases(calibration_data: Any) -> None:
    if not isinstance(calibration_data, Mapping):
        raise TypeError("run(tuning=...).score_data.conformal_calibration must be a mapping")
    _optional_mapping_single_alias(
        calibration_data,
        "run(tuning=...).score_data.conformal_calibration features",
        "X",
        "X_calibration",
        "features",
    )
    _optional_mapping_single_alias(
        calibration_data,
        "run(tuning=...).score_data.conformal_calibration target",
        "y",
        "y_true",
        "y_calibration",
        "target",
        "targets",
    )
    _optional_mapping_single_alias(
        calibration_data,
        "run(tuning=...).score_data.conformal_calibration sample_ids",
        "sample_ids",
        "calibration_sample_ids",
        "physical_sample_ids",
    )
    _optional_mapping_single_alias(
        calibration_data,
        "run(tuning=...).score_data.conformal_calibration groups",
        "groups",
        "calibration_groups",
    )
    _optional_mapping_single_alias(
        calibration_data,
        "run(tuning=...).score_data.conformal_calibration metadata",
        "metadata",
        "calibration_metadata",
    )


def _winner_payload_for_run(
    winner_payload: Mapping[str, Any] | None,
) -> tuple[Any, Any, Any, Any, Any, str, Any, str, Mapping[str, Any] | None]:
    if winner_payload is None:
        return None, None, None, None, None, "tuning_winner", None, "regression", None
    _validate_winner_payload_aliases(winner_payload)
    if "dataset" in winner_payload or "spectro_dataset" in winner_payload:
        winner_x, winner_y_true, winner_sample_ids, winner_groups, winner_metadata = _spectro_dataset_arrays(
            winner_payload,
            label="run(tuning=...).winner",
            forbid_xy=True,
            identity_label="winner",
        )
        return (
            winner_x,
            winner_y_true,
            _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner score", "score", "winner_score"),
            _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner metric", "metric", "winner_metric"),
            winner_sample_ids,
            _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner dataset_name", "dataset_name", "winner_dataset_name") or "tuning_winner",
            _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner model_name", "model_name", "winner_model_name"),
            _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner task_type", "task_type", "winner_task_type") or "regression",
            _winner_metadata_mapping(winner_metadata, winner_groups),
        )
    return (
        _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner features", "X", "x", "winner_x"),
        _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner target", "y_true", "winner_y_true"),
        _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner score", "score", "winner_score"),
        _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner metric", "metric", "winner_metric"),
        _optional_mapping_single_alias(
            winner_payload,
            "run(tuning=...).winner sample_ids",
            "sample_ids",
            "winner_sample_ids",
            "prediction_sample_ids",
            "physical_sample_ids",
        ),
        _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner dataset_name", "dataset_name", "winner_dataset_name") or "tuning_winner",
        _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner model_name", "model_name", "winner_model_name"),
        _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner task_type", "task_type", "winner_task_type") or "regression",
        _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner metadata", "metadata", "winner_metadata"),
    )


def _validate_winner_payload_aliases(winner_payload: Mapping[str, Any]) -> None:
    _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner dataset", "dataset", "spectro_dataset")
    _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner features", "X", "x", "winner_x")
    _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner target", "y_true", "winner_y_true")
    _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner score", "score", "winner_score")
    _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner metric", "metric", "winner_metric")
    _optional_mapping_single_alias(
        winner_payload,
        "run(tuning=...).winner sample_ids",
        "sample_ids",
        "winner_sample_ids",
        "prediction_sample_ids",
        "physical_sample_ids",
    )
    _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner dataset_name", "dataset_name", "winner_dataset_name")
    _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner model_name", "model_name", "winner_model_name")
    _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner task_type", "task_type", "winner_task_type")
    _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner metadata", "metadata", "winner_metadata")
    if ("dataset" in winner_payload or "spectro_dataset" in winner_payload) and any(key in winner_payload for key in ("X", "x", "winner_x", "y_true", "winner_y_true")):
        raise ValueError("run(tuning=...).winner dataset-backed mappings must not also provide X/y_true arrays")


def _winner_metadata_mapping(metadata: Any, groups: Any) -> Mapping[str, Any] | None:
    result: dict[str, Any] = {}
    if metadata is not None:
        if isinstance(metadata, Mapping):
            result.update(dict(metadata))
        else:
            rows = list(metadata)
            if rows and all(isinstance(row, Mapping) for row in rows):
                keys = sorted({str(key) for row in rows for key in row})
                for key in keys:
                    result[key] = [row.get(key) for row in rows]
            elif rows:
                raise ValueError("run(tuning=...).winner metadata must be a mapping or row mappings")
    if groups is not None and "group" not in result:
        result["group"] = list(groups)
    return result or None


def _optional_mapping_value(payload: Any, key: str) -> Mapping[str, Any] | None:
    if payload is None:
        return None
    if not isinstance(payload, Mapping):
        raise TypeError("expected a mapping")
    value = payload.get(key)
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError(f"{key} must be a mapping")
    return value


def _first_present(mapping: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in mapping:
            return mapping[key]
    return None


def _optional_mapping_first(mapping: Mapping[str, Any] | None, *keys: str) -> Any:
    if mapping is None:
        return None
    return _first_present(mapping, *keys)


def _optional_mapping_single_alias(mapping: Mapping[str, Any] | None, label: str, *keys: str) -> Any:
    if mapping is None:
        return None
    provided = [(key, mapping[key]) for key in keys if key in mapping and mapping[key] is not None]
    if not provided:
        return None
    if len(provided) > 1:
        names = ", ".join(key for key, _value in provided)
        raise ValueError(f"{label} received multiple aliases ({names}); provide exactly one")
    return provided[0][1]


def _calibration_payload_for_run(
    tuning: Any,
    *,
    workspace_path: Any,
    workspace_name: str,
) -> dict[str, Any] | None:
    payload = _optional_mapping_value(tuning, "calibration")
    if payload is None:
        return None
    if "calibration_data" in payload:
        raise ValueError("run(tuning=...).calibration must not include calibration_data; calibration evidence is derived from tuning.winner")
    result = dict(payload)
    if workspace_path is not None:
        result.setdefault("workspace_path", workspace_path)
        result.setdefault("workspace_name", workspace_name)
    return result


def _raw_array_tuning_dataset(dataset: Any) -> tuple[Any, Any, Any, Any, Any]:
    if isinstance(dataset, SpectroDataset):
        raise ValueError("run(tuning=...) SpectroDataset input must use an explicit mapping {'dataset': spectro_dataset, 'selector': {...}}")
    if isinstance(dataset, tuple | list):
        if len(dataset) < 2:
            raise ValueError("run(tuning=...) array dataset tuple/list must contain (X, y)")
        if len(dataset) > 5:
            raise ValueError("run(tuning=...) array dataset tuple/list supports at most (X, y, sample_ids, groups, metadata)")
        X, y = dataset[0], dataset[1]
        sample_ids = dataset[2] if len(dataset) > 2 else None
        groups = dataset[3] if len(dataset) > 3 else None
        metadata = dataset[4] if len(dataset) > 4 else None
        _validate_tuning_dataset_identity(sample_ids, y=y, name="dataset sample_ids")
        _validate_tuning_dataset_identity(groups, y=y, name="dataset groups")
        _validate_tuning_dataset_identity(metadata, y=y, name="dataset metadata")
        return X, y, sample_ids, groups, metadata
    if isinstance(dataset, Mapping):
        if "dataset" in dataset or "spectro_dataset" in dataset:
            return _spectro_dataset_tuning_dataset(dataset)
        X = _first_present(dataset, "X", "features")
        y = _first_present(dataset, "y", "target", "targets")
        if X is None or y is None:
            raise ValueError("run(tuning=...) dataset mapping requires X/y")
        sample_ids = _first_present(dataset, "sample_ids", "physical_sample_ids")
        groups = dataset.get("groups")
        metadata = dataset.get("metadata")
        _validate_tuning_dataset_identity(sample_ids, y=y, name="dataset sample_ids")
        _validate_tuning_dataset_identity(groups, y=y, name="dataset groups")
        _validate_tuning_dataset_identity(metadata, y=y, name="dataset metadata")
        return (
            X,
            y,
            sample_ids,
            groups,
            metadata,
        )
    raise ValueError("run(tuning=...) currently supports only explicit array datasets: (X, y), [X, y], or {'X': ..., 'y': ...}")


def _spectro_dataset_tuning_dataset(dataset: Mapping[str, Any]) -> tuple[Any, Any, Any, Any, Any]:
    return _spectro_dataset_arrays(
        dataset,
        label="run(tuning=...) SpectroDataset",
        forbid_xy=True,
        identity_label="dataset",
    )


def _spectro_dataset_arrays(
    dataset: Mapping[str, Any],
    *,
    label: str,
    forbid_xy: bool,
    identity_label: str,
) -> tuple[Any, Any, Any, Any, Any]:
    spectro = _coerce_tuning_dataset_source(
        _first_present(dataset, "dataset", "spectro_dataset"),
        label=label,
    )
    if forbid_xy and any(key in dataset for key in ("X", "features", "X_score", "y", "target", "targets", "y_score")):
        raise ValueError(f"{label} mappings must not also provide X/y arrays")

    selector = dataset.get("selector")
    if selector is None:
        raise ValueError(f"{label} mapping requires an explicit selector")
    if not isinstance(selector, Mapping):
        raise ValueError(f"{label} selector must be a mapping")
    selector_dict = dict(selector)
    include_augmented = bool(dataset.get("include_augmented", False))

    X = spectro.x(
        selector_dict,
        layout="2d",
        concat_source=True,
        include_augmented=include_augmented,
    )
    if isinstance(X, list):
        raise ValueError(f"{label} extraction requires a single 2D feature matrix")
    y = spectro.y(selector_dict, include_augmented=include_augmented)
    y_array = np.asarray(y)
    if y_array.ndim == 2 and y_array.shape[1] == 1:
        y = y_array[:, 0]

    sample_ids = _dataset_identity_alias(dataset, identity_label)
    if sample_ids is None:
        sample_id_column = _first_present(dataset, "sample_id_column", "physical_sample_id_column")
        if sample_id_column is not None:
            sample_ids = spectro.metadata_column(
                str(sample_id_column),
                selector_dict,
                include_augmented=include_augmented,
            )

    groups = dataset.get("groups")
    if groups is None:
        group_column = dataset.get("group_column")
        if group_column is not None:
            groups = spectro.metadata_column(
                str(group_column),
                selector_dict,
                include_augmented=include_augmented,
            )

    metadata = dataset.get("metadata")
    if metadata is None:
        metadata_columns = dataset.get("metadata_columns")
        if metadata_columns is not None:
            if isinstance(metadata_columns, str):
                metadata_columns = [metadata_columns]
            metadata_frame = spectro.metadata(
                selector_dict,
                columns=list(metadata_columns),
                include_augmented=include_augmented,
            )
            if hasattr(metadata_frame, "to_dicts"):
                metadata = metadata_frame.to_dicts()
            else:
                metadata = metadata_frame

    _validate_tuning_dataset_identity(sample_ids, y=y, name=f"{identity_label} sample_ids")
    _validate_tuning_dataset_identity(groups, y=y, name=f"{identity_label} groups")
    _validate_tuning_dataset_identity(metadata, y=y, name=f"{identity_label} metadata")
    return X, y, sample_ids, groups, metadata


def _dataset_identity_alias(dataset: Mapping[str, Any], identity_label: str) -> Any:
    if identity_label == "score":
        return _optional_mapping_single_alias(dataset, "run(tuning=...).score_data sample_ids", "sample_ids", "score_sample_ids", "prediction_sample_ids", "physical_sample_ids")
    if identity_label == "winner":
        return _optional_mapping_single_alias(dataset, "run(tuning=...).winner sample_ids", "sample_ids", "winner_sample_ids", "prediction_sample_ids", "physical_sample_ids")
    return _optional_mapping_single_alias(dataset, f"{identity_label} sample_ids", "sample_ids", "physical_sample_ids")


def _coerce_tuning_dataset_source(source: Any, *, label: str) -> SpectroDataset:
    """Resolve an explicit tuning dataset source through existing nirs4all loaders."""

    if isinstance(source, SpectroDataset):
        return source
    if isinstance(source, DatasetConfigs):
        configs = source
    elif isinstance(source, (str, Path, Mapping)):
        configs = DatasetConfigs(cast(dict[str, Any] | list[dict[str, Any]] | str | list[str], source))
    else:
        raise ValueError(f"{label} mapping key 'dataset' must contain a SpectroDataset, DatasetConfigs, dataset config mapping, or config/path string")
    if len(configs.configs) != 1:
        raise ValueError(f"{label} mapping key 'dataset' must resolve to exactly one dataset")
    return configs.get_dataset_at(0)


def _validate_tuning_dataset_identity(value: Any, *, y: Any, name: str) -> None:
    if value is None:
        return
    expected = _n_tuning_rows(y)
    actual = _n_tuning_rows(value)
    if actual and expected and actual != expected:
        raise ValueError(f"{name} contains {actual} rows but y contains {expected} values")


def _n_tuning_rows(value: Any) -> int:
    if isinstance(value, Mapping):
        lengths = [_n_tuning_rows(column) for column in value.values()]
        non_zero_lengths = [length for length in lengths if length]
        if not non_zero_lengths:
            return 0
        if len(set(non_zero_lengths)) != 1:
            raise ValueError("dataset metadata contains inconsistent row lengths")
        return non_zero_lengths[0]
    if isinstance(value, (str, bytes, bytearray)):
        return 0
    shape = getattr(value, "shape", None)
    if shape:
        try:
            return int(shape[0])
        except (TypeError, ValueError, IndexError):
            pass
    try:
        return len(value)
    except TypeError:
        return 0
