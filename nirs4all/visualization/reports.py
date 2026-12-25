"""
Tab Report Manager - Simplified tab report generation with formatting and saving

This module provides a clean interface for generating standardized tab-based CSV reports
using pre-calculated metrics and statistics from the evaluator module.
"""

import csv
import io
import json
import os
from typing import Any, Optional, Union

import numpy as np

# Import evaluator functions
import nirs4all.core.metrics as evaluator
from nirs4all.core.logging import get_logger
from nirs4all.core.task_detection import detect_task_type
from nirs4all.core.task_type import TaskType
from nirs4all.data._predictions.result import _has_hidden_truth, _linked_measurement_scores, _specimen_probabilities
from nirs4all.visualization.naming import get_metric_names

logger = get_logger(__name__)

class TabReportManager:
    """Generate standardized tab-based CSV reports with pre-calculated data."""

    @staticmethod
    def generate_best_score_tab_report(
        best_by_partition: dict[str, dict[str, Any] | None],
        aggregate: str | bool | None = None,
        aggregate_method: str | None = None,
        aggregate_exclude_outliers: bool = False
    ) -> tuple[str, str | None]:
        """
        Generate best score tab report from partition data.

        Args:
            best_by_partition: Dict mapping partition names ('train', 'val', 'test') to prediction entries
            aggregate: Sample aggregation setting for computing additional aggregated metrics.
                - None (default): No aggregation, only raw scores displayed
                - True: Aggregate by y_true values (group by target)
                - str: Aggregate by specified metadata column (e.g., 'sample_id', 'ID')
                When set, both raw and aggregated scores are included in the output.
                Aggregated rows are marked with an asterisk (*).
            aggregate_method: Aggregation method for combining predictions.
                - None (default): Use 'mean' for regression, 'vote' for classification
                - 'mean': Average predictions within each group
                - 'median': Median prediction within each group
                - 'vote': Majority voting (for classification)
            aggregate_exclude_outliers: If True, exclude outliers by the modified z-score (median and MAD, limit 3.5)
                before aggregation (default: False).

        Returns:
            Tuple of (formatted_string, csv_string_content)
            If aggregate is set, both raw and aggregated scores are included.
        """
        if not best_by_partition:
            return "No prediction data available", None

        # Get task type from first available non-None prediction's metadata
        first_entry = next((v for v in best_by_partition.values() if v is not None), None)
        if first_entry is None:
            return "No prediction data available", None

        task_type = TabReportManager._get_task_type_from_entry(first_entry)

        # Extract n_features from metadata if available
        n_features = first_entry.get('n_features', 0)

        # Normalize aggregate parameter: True -> 'y', str -> str, None/False -> None
        effective_aggregate: str | None = None
        if aggregate is True:
            effective_aggregate = 'y'
        elif isinstance(aggregate, str):
            effective_aggregate = aggregate

        # Calculate metrics and stats for each partition
        partitions_data = {}
        aggregated_partitions_data = {}

        for partition_name, entry in best_by_partition.items():
            if partition_name in ['train', 'val', 'test'] and entry is not None:
                y_true = np.array(entry['y_true'])
                y_pred = np.array(entry['y_pred'])

                labels = evaluator.prediction_classes(entry)
                scores = entry.get("scores") or {}
                if isinstance(scores, str):
                    scores = json.loads(scores)
                partial = _has_hidden_truth(entry)
                partitions_data[partition_name] = TabReportManager._calculate_partition_data(
                    y_true, y_pred, task_type, probabilities=entry.get("y_proba"), class_labels=labels,
                    stored_scores=scores.get(partition_name),
                    masked_measurement=_linked_measurement_scores(entry, partition_name) if partial else None,
                )
                if effective_aggregate and not partial:
                    from nirs4all.data.predictions import Predictions

                    truth, predicted, probabilities, aggregated = Predictions._apply_aggregation(
                        y_true, y_pred, _specimen_probabilities(entry), Predictions._grouping_metadata(entry, effective_aggregate), effective_aggregate,
                        partition_name, aggregate_method, aggregate_exclude_outliers, class_labels=labels, task_type=task_type,
                    )
                    if aggregated and truth is not None and predicted is not None:
                        aggregated_partitions_data[partition_name] = TabReportManager._calculate_partition_data(
                            truth, predicted, task_type, probabilities=probabilities, class_labels=labels,
                        )

        # Generate formatted string (matching PredictionHelpers format)
        formatted_string = TabReportManager._format_as_table_string(
            partitions_data, n_features, task_type,
            aggregated_partitions_data=aggregated_partitions_data,
            aggregate_column=effective_aggregate
        )

        # Generate CSV string content
        csv_string = TabReportManager._format_as_csv_string(
            partitions_data, n_features, task_type,
            aggregated_partitions_data=aggregated_partitions_data,
            aggregate_column=effective_aggregate
        )

        return formatted_string, csv_string

    @staticmethod
    def generate_per_model_summary(
        refit_entries: list,
        ascending: bool = True,
        metric: str = "rmse",
        aggregate: str | bool | None = None,
        aggregate_method: str | None = None,
        aggregate_exclude_outliers: bool = False,
        predictions: Any | None = None,
        pred_index: dict | None = None,
        report_naming: str = "nirs",
        verbose: int = 0,
    ) -> str:
        """Generate a per-model summary table for refit entries.

        Uses configurable naming convention (NIRS or ML):
        - NIRS mode (default): RMSEP, Ens_Test, W_Ens_Test, RMSECV, MF_Val
        - ML mode: Test_Score, Ens_Test_Score, W_Ens_Test_Score, CV_Score, MF_CV
        - Classification: Adapts to task type with proper metric names

        Args:
            refit_entries: Refit prediction entries (fold_id="final")
                with test_score already populated.
            ascending: Whether lower scores are better.
            metric: Metric name (e.g. ``"rmse"``, ``"mse"``, ``"balanced_accuracy"``).
            aggregate: Aggregation column (``str``), ``True`` for 'y', or
                ``None``/``False`` to disable.
            aggregate_method: Aggregation method (``"mean"``, ``"median"``,
                ``"vote"``).
            aggregate_exclude_outliers: Exclude outliers before aggregation.
            predictions: ``Predictions`` instance for partition lookup.
                Required when *aggregate* is set.
            pred_index: Pre-built prediction index from ``_build_prediction_index``.
                If None, will build index internally (slower).
            report_naming: Naming convention (``"nirs"`` or ``"ml"``).
            verbose: Verbosity level. When >= 2, consistency checks are
                logged as warnings.

        Returns:
            Formatted table string with chemometrics-standard column names.
        """
        valid_entries = [e for e in refit_entries if e.get("test_score") is not None]
        if not valid_entries:
            return ""

        # Sort by RMSEP (test_score after refit), falling back to RMSECV
        # then selection_score when test_score is unavailable.
        def _sort_key(e: dict) -> float:
            test = e.get("test_score")
            if test is not None:
                return float(test)
            rmsecv = e.get("rmsecv")
            if rmsecv is not None:
                return float(rmsecv)
            sel = e.get("selection_score")
            if sel is not None:
                return float(sel)
            return float('inf') if ascending else float('-inf')

        entries = sorted(valid_entries, key=_sort_key, reverse=not ascending)

        # Infer task type from first entry (all entries in a report should have same task type)
        task_type = entries[0].get("task_type", "regression") if entries else "regression"
        is_regression = task_type == "regression"

        # Get metric names using the configurable naming system
        task_type_str = "regression" if is_regression else "classification"
        metric_names = get_metric_names(report_naming, task_type_str, metric, pooled_cv=True)  # type: ignore[arg-type]  # report_naming validated upstream
        test_metric_name = metric_names["test_score"]
        cv_metric_name = metric_names["cv_score"]
        ens_test_name = metric_names["ens_test"]
        w_ens_test_name = metric_names["w_ens_test"]
        mf_val_name = metric_names["mean_fold_cv"]

        # Normalize aggregate parameter
        effective_aggregate: str | None = None
        if aggregate is True:
            effective_aggregate = 'y'
        elif isinstance(aggregate, str):
            effective_aggregate = aggregate

        # Build prediction index once to avoid O(N*M) complexity (if not provided)
        if pred_index is None and predictions is not None:
            pred_index = TabReportManager._build_prediction_index(predictions)

        # Compute aggregated test scores when aggregation is configured
        agg_scores: dict[int, float | None] = {}
        if effective_aggregate and predictions is not None and pred_index is not None:
            eval_metric = metric
            for idx, entry in enumerate(entries):
                agg_score = TabReportManager._compute_aggregated_test_score_indexed(
                    entry, predictions, pred_index, effective_aggregate,
                    aggregate_method, aggregate_exclude_outliers, eval_metric,
                )
                agg_scores[idx] = agg_score

        show_agg = bool(agg_scores) and any(v is not None for v in agg_scores.values())

        def _fmt(value: float | None) -> str:
            """Format a numeric value for display (no transformations)."""
            if value is None:
                return "N/A"
            return f"{value:.4f}"

        def _truncate(text: str, max_len: int = 30) -> str:
            """Truncate text if too long."""
            if len(text) <= max_len:
                return text
            return text[:max_len-3] + "..."

        # Check if we have multiple datasets (global summary)
        datasets = {e.get("dataset_name") for e in entries}
        show_dataset = len(datasets) > 1

        # Check if we have multi-criteria refit (extract from config_name)
        criteria_labels = {}
        has_multi_criteria = False
        for idx, entry in enumerate(entries):
            config_name = entry.get("config_name", "")
            label = TabReportManager._extract_criterion_label(config_name)
            if label:
                criteria_labels[idx] = label
                has_multi_criteria = True

        # Determine best model per criterion (first in RMSEP-sorted order)
        best_per_criterion: dict[str, int] = {}
        if has_multi_criteria:
            for idx, _entry in enumerate(entries):
                label = criteria_labels.get(idx, "")
                for part in label.split(", "):
                    key = part.split("(")[0]  # "rmsecv" or "mean_val"
                    if key and key not in best_per_criterion:
                        best_per_criterion[key] = idx

        headers = ["#", "Model"]
        if show_dataset:
            headers.append("Dataset")
        headers.append(test_metric_name)
        if show_agg:
            headers.append(f"{test_metric_name}*")
        headers.extend([
            ens_test_name,
            w_ens_test_name,
            cv_metric_name,
            mf_val_name,
        ])
        if has_multi_criteria:
            headers.append("Selected_By")
        headers.append("Preprocessing")

        rows = []
        for i, entry in enumerate(entries):
            model_name = entry.get("model_name", "unknown")
            dataset_name = entry.get("dataset_name", "")
            preprocessing = entry.get("preprocessings", "")

            # Add star marker for best model per criterion
            rank_str = str(i + 1)
            if has_multi_criteria:
                for _crit_key, best_idx in best_per_criterion.items():
                    if best_idx == i:
                        rank_str = f"{i + 1}*"
                        break

            row = [
                rank_str,
                model_name,
            ]
            if show_dataset:
                row.append(_truncate(dataset_name, 25))

            row.append(_fmt(entry.get("test_score")))

            if show_agg:
                row.append(_fmt(agg_scores.get(i)))

            # Read pre-computed values from enriched entries
            row.extend([
                _fmt(entry.get("ens_test")),
                _fmt(entry.get("w_ens_test")),
                _fmt(entry.get("rmsecv")),
                _fmt(entry.get("mf_val")),
            ])

            if has_multi_criteria:
                row.append(criteria_labels.get(i, ""))

            row.append(_truncate(preprocessing, 40))
            rows.append(row)

        all_rows = [headers] + rows
        col_widths = [
            max(max(len(str(row[j])) for row in all_rows), 6)
            for j in range(len(headers))
        ]

        # Add sorting indicator header
        sort_direction = "ascending (lower is better)" if ascending else "descending (higher is better)"
        sorting_info = f"Sorted by: {test_metric_name} ({sort_direction})"

        lines = [sorting_info, ""]  # Start with sorting info and blank line
        separator = "|" + "|".join("-" * (w + 2) for w in col_widths) + "|"
        lines.append(separator)
        lines.append("|" + "|".join(f" {h:<{col_widths[j]}} " for j, h in enumerate(headers)) + "|")
        lines.append(separator)
        for row in rows:
            lines.append("|" + "|".join(f" {row[j]:<{col_widths[j]}} " for j in range(len(row))) + "|")
        lines.append(separator)

        # Run consistency checks when verbose >= 2
        if verbose >= 2 and pred_index is not None:
            TabReportManager._check_consistency(entries, pred_index, metric)

        return "\n".join(lines)

    @staticmethod
    def _check_consistency(
        entries: list,
        pred_index: dict,
        metric: str,
    ) -> None:
        """Run lightweight consistency checks and log warnings.

        Checks for:
        1. OOF index completeness: whether the union of fold validation
           predictions covers all expected samples (based on the refit
           entry's n_samples).
        2. Score sign consistency: whether scores for the same metric are
           all positive, all negative, or mixed (which suggests
           inconsistent sign conventions).
        3. Fold count mismatch: whether different configs report different
           numbers of CV folds.

        Args:
            entries: Sorted refit entries with test_score populated.
            pred_index: Pre-built prediction index from
                ``_build_prediction_index``.
            metric: Metric name (for sign-consistency check context).
        """
        fold_counts: dict[str, int] = {}
        for entry in entries:
            producer = TabReportManager._producer_partitions(entry, pred_index, cv=True)
            rows = TabReportManager._validation_folds(producer)
            if not rows:
                continue
            config_name = entry.get("config_name", "")
            model_name = entry.get("model_name")
            fold_counts[f"{config_name}/{model_name}"] = len(rows)
            expected_n = entry.get("n_samples", 0)
            if expected_n > 0:
                ids = [row.get("sample_indices") for row in rows]
                total = (len({item for indices in ids if indices is not None for item in indices})
                         if all(indices is not None and len(indices) for indices in ids)
                         else sum(len(row["y_true"]) for row in rows if row.get("y_true") is not None))
                if total < expected_n:
                    logger.warning(
                        f"[Consistency] OOF predictions for '{model_name}' (config='{config_name}'): "
                        f"union covers {total}/{expected_n} samples. Some folds may have missing predictions."
                    )

        # -- Check 2: Score sign consistency --
        scores_for_metric: list[float] = []
        for entry in entries:
            score = entry.get("test_score")
            if score is not None:
                scores_for_metric.append(score)

        if len(scores_for_metric) >= 2:
            has_positive = any(s > 0 for s in scores_for_metric)
            has_negative = any(s < 0 for s in scores_for_metric)
            if has_positive and has_negative:
                logger.warning(
                    f"[Consistency] Mixed positive/negative test scores detected for metric '{metric}': "
                    f"min={min(scores_for_metric):.4f}, max={max(scores_for_metric):.4f}. "
                    f"This may indicate inconsistent sign conventions."
                )

        # -- Check 3: Fold count mismatch --
        if fold_counts:
            unique_counts = set(fold_counts.values())
            if len(unique_counts) > 1:
                details = ", ".join(f"'{k}'={v}" for k, v in fold_counts.items())
                logger.warning(
                    f"[Consistency] Different configs report different fold counts: {details}. "
                    f"This may indicate heterogeneous CV strategies."
                )

    @staticmethod
    def enrich_refit_entries(
        refit_entries: list[dict],
        pred_index: dict,
        metric: str = "rmse",
    ) -> None:
        """Compute CV metrics and store them on refit entries.

        Enriches each refit entry in-place with:

        - ``rmsecv``: Pooled out-of-fold CV metric (RMSECV for regression).
        - ``ens_test``: Ensemble test score (avg fold's test_score).
        - ``w_ens_test``: Weighted ensemble test score (w_avg fold's test_score).
        - ``mf_val``: Mean of per-fold validation scores (MF_Val).

        These values are computed once from the CV fold predictions
        referenced by ``pred_index`` and stored on the entry dicts so
        that downstream consumers (reports, sorting) can read them
        directly without recomputing.

        Args:
            refit_entries: List of refit prediction entry dicts
                (``fold_id="final"``).  Modified in-place.
            pred_index: Pre-built prediction index from
                ``_build_prediction_index``.
            metric: Metric name (e.g. ``"rmse"``).
        """
        for entry in refit_entries:
            producer = TabReportManager._producer_partitions(entry, pred_index, cv=True)
            entry["rmsecv"], entry["mf_val"] = TabReportManager._validation_report(
                producer, metric, entry.get("task_type", "regression")
            )
            entry["ens_test"] = producer.get(("avg", "test"), {}).get("test_score")
            entry["w_ens_test"] = producer.get(("w_avg", "test"), {}).get("test_score")

    @staticmethod
    def _build_prediction_index(predictions: Any) -> dict[str, Any]:
        """Index all partitions of each producer together, including both ensembles.

        Refit and CV can have different execution IDs. Preserve every populated
        identifier so that missing provenance cannot make insertion order
        decide which chain supplies a score.
        """
        partitions: dict[tuple, dict[tuple, dict[tuple, dict] | None]] = {}
        for row in predictions.iter_entries():
            kind = row.get("partition")
            if kind not in ("train", "val", "test"):
                continue
            key = (row.get("dataset_name"), row.get("config_name", ""), row.get("model_name"), row.get("step_idx", 0))
            identity = TabReportManager._producer_identity(row)
            choices = partitions.setdefault(key, {})
            producer = choices.setdefault(identity, {})
            if producer is None:
                continue
            slot = (row.get("fold_id"), kind)
            if slot in producer:
                if producer[slot].get("op_counter") == row.get("op_counter"):
                    raise ValueError(f"Ambiguous {kind} predictions for {key} at fold {slot[0]}")
                # Distinct operations can share a chain on old ensemble records.
                # Operation counters vary across folds, so they cannot link a
                # refit to a producer. Keep this identity unavailable as a whole.
                logger.warning(f"Cannot link {key} to one producer at fold {slot[0]}. Omitting its report scores.")
                choices[identity] = None
                continue
            producer[slot] = row
        return {"partitions": partitions}

    @staticmethod
    def _producer_identity(entry: dict) -> tuple:
        return (entry.get("pipeline_id"), entry.get("pipeline_uid"), entry.get("chain_id"),
                entry.get("branch_id"), tuple(entry.get("branch_path") or ()),
                entry.get("preprocessings"), entry.get("target_processing"))

    @staticmethod
    def _producer_partitions(entry: dict, pred_index: dict, *, cv: bool) -> dict[tuple, dict]:
        """Resolve one receipt, never combine partitions from different producers."""
        config = entry.get("config_name", "")
        if cv and entry.get("fold_id") == "final":
            config = TabReportManager._resolve_cv_config_name(config)
        key = (entry.get("dataset_name"), config, entry.get("model_name"), entry.get("step_idx", 0))
        choices = pred_index["partitions"].get(key, {})
        identity = TabReportManager._producer_identity(entry)
        matches = [
            rows for candidate, rows in choices.items()
            if all(wanted in (None, "", ()) or actual == wanted
                   for wanted, actual in zip(identity, candidate, strict=True))
            and (rows is None or not cv or any(fold != "final" for fold, _ in rows))
        ]
        return matches[0] if len(matches) == 1 and matches[0] is not None else {}

    @staticmethod
    def _validation_folds(producer: dict[tuple, dict]) -> list[dict]:
        return [
            row for (fold, partition), row in producer.items()
            if partition == "val" and fold not in (None, "", "avg", "w_avg", "final")
        ]

    @staticmethod
    def _validation_report(producer: dict[tuple, dict], metric: str, task: str) -> tuple[float | None, float | None]:
        from nirs4all_core import validation_diagnostics

        validation = TabReportManager._validation_folds(producer)
        if any(_has_hidden_truth(row) for row in validation):
            import dag_ml

            # The dense diagnostic pools cells. The linked report is reduced
            # per target, and can supply only the separate mean of fold scores.
            canonical = evaluator._METRIC_NAMES.get(metric.lower(), metric.lower())
            _, _, mean = dag_ml.validation_diagnostic_plan(
                task, metric, [_linked_measurement_scores(row, "val").get(canonical) for row in validation],
            )
            return None, mean
        folds = [
            {
                "truth": row.get("y_true"), "predicted": row.get("y_pred"),
                "probabilities": row.get("y_proba"), "sample_ids": row.get("sample_indices"),
                "class_labels": evaluator.prediction_classes(row),
                "score": row.get("val_score"),
            }
            for row in validation
        ]
        return validation_diagnostics(folds, metric=metric, task=task)

    @staticmethod
    def _compute_aggregated_test_score_indexed(
        entry: dict,
        predictions: Any,
        pred_index: dict,
        aggregate: str,
        aggregate_method: str | None,
        aggregate_exclude_outliers: bool,
        metric: str,
    ) -> float | None:
        """Compute aggregated test score using pre-built index.

        Args:
            entry: Refit prediction entry.
            predictions: ``Predictions`` instance.
            pred_index: Pre-built prediction index from ``_build_prediction_index``.
            aggregate: Aggregation column name.
            aggregate_method: Aggregation method.
            aggregate_exclude_outliers: Exclude outliers flag.
            metric: Metric name for evaluation.

        Returns:
            Aggregated score or ``None`` if aggregation is not possible.
        """
        from nirs4all.data.predictions import Predictions

        producer = TabReportManager._producer_partitions(entry, pred_index, cv=False)
        test_entry = producer.get((entry.get("fold_id", ""), "test"))
        if test_entry is None or test_entry.get("y_true") is None or test_entry.get("y_pred") is None:
            return None
        if _has_hidden_truth(test_entry):
            return None
        labels = evaluator.prediction_classes(test_entry)
        truth, predicted, probabilities, aggregated = Predictions._apply_aggregation(
            np.asarray(test_entry["y_true"]), np.asarray(test_entry["y_pred"]), _specimen_probabilities(test_entry),
            Predictions._grouping_metadata(test_entry, aggregate), aggregate, "test", aggregate_method, aggregate_exclude_outliers,
            class_labels=labels, task_type=test_entry.get("task_type"),
        )
        if aggregated and truth is not None and predicted is not None:
            return evaluator.prediction_scores(truth, predicted, [metric], probabilities=probabilities, class_labels=labels)[metric]
        return None

    @staticmethod
    def _resolve_cv_config_name(config_name: str) -> str:
        """Derive the original CV config_name from a refit config_name.

        Refit entries get a suffix appended during the refit phase.  This
        method strips known suffixes to recover the original CV
        config_name so that report code can look up CV fold predictions
        that correspond to a given refit entry.

        Supported suffix patterns (checked in order of specificity):

        - ``_stacking_refit`` -- stacking refit pipelines.
        - ``_refit_<criteria>`` -- multi-criteria refit with encoded
          criterion labels (e.g. ``_refit_rmsecvt3_mean_valt3``).
        - ``_refit`` -- simple single-criterion refit.

        Args:
            config_name: Refit pipeline config name, e.g.
                ``"PLS_10_refit"`` or ``"PLS_10_refit_rmsecvt3"``.

        Returns:
            The original CV config name with refit suffixes removed,
            e.g. ``"PLS_10"``.  If no known suffix is found, returns
            *config_name* unchanged.
        """
        import re

        # Handle stacking refit first (more specific)
        if config_name.endswith("_stacking_refit"):
            return config_name[: -len("_stacking_refit")]

        # Handle multi-criteria refit: _refit_<criteria> (e.g., _refit_rmsecvt3_mean_valt3)
        # Pattern: _refit_ followed by criterion labels (rmsecvt3, mean_valt3, etc.)
        match = re.search(r"_refit_[a-z0-9_]+$", config_name)
        if match:
            return config_name[: match.start()]

        # Handle simple refit
        if config_name.endswith("_refit"):
            return config_name[: -len("_refit")]

        return config_name

    @staticmethod
    def _extract_criterion_label(config_name: str) -> str:
        """Extract criterion label from refit config_name.

        Args:
            config_name: Config name like ``model_refit_rmsecvt3_mean_valt3``.

        Returns:
            Human-readable criterion label like ``"rmsecv(top3), mean_val(top3)"``
            or empty string if not a multi-criteria refit.
        """
        import re

        # Extract multi-criteria suffix: _refit_<criteria>
        match = re.search(r"_refit_([a-z0-9_]+)$", config_name)
        if not match:
            return ""

        suffix = match.group(1)
        criteria = []

        # Parse rmsecvt<N> patterns
        for m in re.finditer(r"rmsecvt(\d+)", suffix):
            k = m.group(1)
            criteria.append(f"rmsecv(top{k})")

        # Parse mean_valt<N> patterns
        for m in re.finditer(r"mean_valt(\d+)", suffix):
            k = m.group(1)
            criteria.append(f"mean_val(top{k})")

        return ", ".join(criteria) if criteria else ""

    @staticmethod
    def _compute_oof_cv_metric_indexed(
        entry: dict,
        pred_index: dict,
        metric: str = "rmse",
        task_type: str = "regression",
    ) -> float | None:
        """Read the paired-observation validation diagnostic for one producer."""
        producer = TabReportManager._producer_partitions(entry, pred_index, cv=True)
        return TabReportManager._validation_report(producer, metric, task_type)[0]

    @staticmethod
    def _aggregate_predictions(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        aggregate: str,
        metadata: dict[str, Any],
        partition_name: str = "",
        method: str | None = None,
        exclude_outliers: bool = False
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """
        Aggregate predictions by a group column.

        Args:
            y_true: True values array
            y_pred: Predicted values array
            aggregate: Group column name or 'y' to group by y_true
            metadata: Metadata dictionary containing group column
            partition_name: Partition name for error messages
            method: Aggregation method ('mean', 'median', 'vote'). Default is 'mean'.
            exclude_outliers: If True, exclude outliers by the modified z-score (median and MAD, limit 3.5) before aggregation.

        Returns:
            Tuple of (aggregated_y_true, aggregated_y_pred) or None if aggregation fails
        """
        from nirs4all.data.predictions import Predictions

        truth, prediction, _, aggregated = Predictions._apply_aggregation(
            y_true, y_pred, None, metadata, aggregate, partition_name, method, exclude_outliers,
        )
        return (truth, prediction) if aggregated and truth is not None and prediction is not None else None

    @staticmethod
    def _get_task_type_from_entry(entry: dict[str, Any]) -> TaskType:
        """
        Get task type from a prediction entry's metadata.

        Prioritizes stored task_type from metadata, falls back to detection only
        if metadata is missing (for backward compatibility with old predictions).

        Args:
            entry: Prediction entry dictionary

        Returns:
            TaskType: The task type for this prediction
        """
        # First, try to get from metadata
        task_type_str = entry.get('task_type')
        if task_type_str:
            # Convert string to TaskType enum
            try:
                if isinstance(task_type_str, str):
                    return TaskType(task_type_str)
                elif isinstance(task_type_str, TaskType):
                    return task_type_str
            except (ValueError, KeyError):
                pass  # Fall through to detection

        # A row can miss some of the fitted classes, so its truth alone does not tell their number.
        labels = evaluator.prediction_classes(entry)
        if labels is not None and len(labels) > 2:
            return TaskType.MULTICLASS_CLASSIFICATION

        # Fallback: detect from y_true (for backward compatibility)
        logger.warning("task_type not found in prediction metadata, detecting from data")
        y_true = np.array(entry.get('y_true', []))
        if len(y_true) == 0:
            return TaskType.REGRESSION
        return detect_task_type(y_true)

    @staticmethod
    def _format_as_table_string(
        partitions_data: dict[str, dict[str, Any]],
        n_features: int,
        task_type: TaskType,
        aggregated_partitions_data: dict[str, dict[str, Any]] | None = None,
        aggregate_column: str | None = None
    ) -> str:
        """Format the report data as a table string (matching PredictionHelpers format).

        Args:
            partitions_data: Dict of partition name to metrics data
            n_features: Number of features
            task_type: Task type (regression or classification)
            aggregated_partitions_data: Optional dict of partition name to aggregated metrics
            aggregate_column: Name of column used for aggregation (for footer note)

        Returns:
            Formatted table string
        """
        if not partitions_data:
            return "No partition data available"

        # Prepare headers based on task type
        if task_type == TaskType.REGRESSION:
            headers = ['', 'Nsample', 'Nfeature', 'Mean', 'Median', 'Min', 'Max', 'SD', 'CV',
                       'R2', 'RMSE', 'MSE', 'SEP', 'MAE', 'RPD', 'Bias', 'Consistency']
        else:  # Classification
            is_binary = 'roc_auc' in partitions_data.get('val', {}) or 'roc_auc' in partitions_data.get('test', {})
            if is_binary:
                headers = ['', 'Nsample', 'Nfeatures', 'Accuracy', 'Bal. Acc', 'Precision', 'Bal. Prec', 'Recall', 'Bal. Rec', 'F1-score', 'Specificity', 'AUC']
            else:
                headers = ['', 'Nsample', 'Nfeatures', 'Accuracy', 'Bal. Acc', 'Precision', 'Bal. Prec', 'Recall', 'Bal. Rec', 'F1-score', 'Specificity']

        # Check if we have aggregated data
        has_aggregated = aggregated_partitions_data is not None and len(aggregated_partitions_data) > 0

        # Prepare rows
        rows = []

        # Add partition rows in order: val (Cross Val), train, test
        for partition_name in ['val', 'train', 'test']:
            if partition_name not in partitions_data:
                continue

            data = partitions_data[partition_name]
            display_name = "Cros Val" if partition_name == 'val' else partition_name.capitalize()

            # Add raw (non-aggregated) row
            row = TabReportManager._build_table_row(
                display_name, data, n_features, task_type,
                'roc_auc' in partitions_data.get('val', {}) or 'roc_auc' in partitions_data.get('test', {})
            )
            rows.append(row)

            # Add aggregated row if available
            if has_aggregated and aggregated_partitions_data is not None and partition_name in aggregated_partitions_data:
                agg_data = aggregated_partitions_data[partition_name]
                agg_row = TabReportManager._build_table_row(
                    f"{display_name}*", agg_data, n_features, task_type,
                    'roc_auc' in partitions_data.get('val', {}) or 'roc_auc' in partitions_data.get('test', {}),
                    is_aggregated=True
                )
                rows.append(agg_row)

        # Calculate column widths (minimum 6 characters per column)
        all_rows = [headers] + rows
        col_widths = []
        for col_idx in range(len(headers)):
            max_width = max(len(str(all_rows[row_idx][col_idx])) for row_idx in range(len(all_rows)))
            col_widths.append(max(max_width, 6))

        # Generate formatted table string
        lines = []

        # Create separator line
        separator = '|' + '|'.join('-' * (width + 2) for width in col_widths) + '|'
        lines.append(separator)

        # Add header
        header_row = '|' + '|'.join(f" {str(headers[j]):<{col_widths[j]}} " for j in range(len(headers))) + '|'
        lines.append(header_row)
        lines.append(separator)

        # Add data rows
        for row in rows:
            data_row = '|' + '|'.join(f" {str(row[j]):<{col_widths[j]}} " for j in range(len(row))) + '|'
            lines.append(data_row)

        lines.append(separator)

        # Add footer note if aggregated
        if has_aggregated and aggregate_column:
            agg_label = "y (target values)" if aggregate_column == 'y' else aggregate_column
            lines.append(f"* Aggregated by {agg_label}")

        return '\n'.join(lines)

    @staticmethod
    def _build_table_row(
        display_name: str,
        data: dict[str, Any],
        n_features: int,
        task_type: TaskType,
        is_binary: bool = False,
        is_aggregated: bool = False
    ) -> list:
        """Build a single table row for either raw or aggregated data.

        Args:
            display_name: Row label (e.g., 'Train', 'Test', 'Train*')
            data: Metrics dictionary for this partition
            n_features: Number of features
            task_type: Task type (regression or classification)
            is_binary: Whether this is binary classification
            is_aggregated: Whether this is an aggregated row

        Returns:
            List of formatted cell values
        """
        if task_type == TaskType.REGRESSION:
            row = [
                display_name,
                str(data.get('nsample', '')),
                str(n_features) if n_features > 0 else '',
                f"{data.get('mean', ''):.3f}" if data.get('mean') is not None else '',
                f"{data.get('median', ''):.3f}" if data.get('median') is not None else '',
                f"{data.get('min', ''):.3f}" if data.get('min') is not None else '',
                f"{data.get('max', ''):.3f}" if data.get('max') is not None else '',
                f"{data.get('sd', ''):.3f}" if data.get('sd') is not None else '',
                f"{data.get('cv', ''):.3f}" if data.get('cv') is not None else '',
                f"{data.get('r2', ''):.3f}" if data.get('r2') else '',
                f"{data.get('rmse', ''):.3f}" if data.get('rmse') is not None else '',
                f"{data.get('mse', ''):.3f}" if data.get('mse') is not None else '',
                f"{data.get('sep', ''):.3f}" if data.get('sep') is not None else '',
                f"{data.get('mae', ''):.3f}" if data.get('mae') is not None else '',
                f"{data.get('rpd', ''):.2f}" if data.get('rpd') and data.get('rpd') != float('inf') else '',
                f"{data.get('bias', ''):.3f}" if data.get('bias') is not None else '',
                f"{data.get('consistency', ''):.3f}" if data.get('consistency') is not None else ''
            ]
        else:  # Classification
            row = [
                display_name,
                str(data.get('nsample', '')),
                str(n_features) if n_features > 0 else '',
                f"{data.get('accuracy', ''):.3f}" if data.get('accuracy') is not None else '',
                f"{data.get('balanced_accuracy', ''):.3f}" if data.get('balanced_accuracy') is not None else '',
                f"{data.get('precision', ''):.3f}" if data.get('precision') is not None else '',
                f"{data.get('balanced_precision', ''):.3f}" if data.get('balanced_precision') is not None else '',
                f"{data.get('recall', ''):.3f}" if data.get('recall') is not None else '',
                f"{data.get('balanced_recall', ''):.3f}" if data.get('balanced_recall') is not None else '',
                f"{data.get('f1', ''):.3f}" if data.get('f1') else '',
                f"{data.get('specificity', ''):.3f}" if data.get('specificity') is not None else ''
            ]
            if is_binary:
                row.append(f"{data.get('roc_auc', ''):.3f}" if data.get('roc_auc') is not None else '')

        return row

    @staticmethod
    def _format_as_csv_string(
        partitions_data: dict[str, dict[str, Any]],
        n_features: int,
        task_type: TaskType,
        aggregated_partitions_data: dict[str, dict[str, Any]] | None = None,
        aggregate_column: str | None = None
    ) -> str:
        """Generate CSV string content.

        Args:
            partitions_data: Dict of partition name to metrics data
            n_features: Number of features
            task_type: Task type (regression or classification)
            aggregated_partitions_data: Optional dict of partition name to aggregated metrics
            aggregate_column: Name of column used for aggregation (for data annotation)

        Returns:
            CSV formatted string
        """
        # Prepare headers based on task type
        if task_type == TaskType.REGRESSION:
            headers = ['', 'Nsample', 'Nfeature', 'Mean', 'Median', 'Min', 'Max', 'SD', 'CV',
                       'R2', 'RMSE', 'MSE', 'SEP', 'MAE', 'RPD', 'Bias', 'Consistency', 'Aggregated']
        else:  # Classification
            is_binary = 'roc_auc' in partitions_data.get('val', {}) or 'roc_auc' in partitions_data.get('test', {})
            if is_binary:
                headers = ['', 'Nsample', 'Nfeatures', 'Accuracy', 'Bal. Acc', 'Precision', 'Bal. Prec', 'Recall', 'Bal. Rec', 'F1-score', 'Specificity', 'AUC', 'Aggregated']
            else:
                headers = ['', 'Nsample', 'Nfeatures', 'Accuracy', 'Bal. Acc', 'Precision', 'Bal. Prec', 'Recall', 'Bal. Rec', 'F1-score', 'Specificity', 'Aggregated']

        # Check if we have aggregated data
        has_aggregated = aggregated_partitions_data is not None and len(aggregated_partitions_data) > 0

        # Prepare rows
        rows = [headers]

        # Add partition rows in order: val (Cross Val), train, test
        for partition_name in ['val', 'train', 'test']:
            if partition_name not in partitions_data:
                continue

            data = partitions_data[partition_name]
            display_name = "Cros Val" if partition_name == 'val' else partition_name.capitalize()

            # Add raw (non-aggregated) row
            row = TabReportManager._build_csv_row(
                display_name, data, n_features, task_type,
                'roc_auc' in partitions_data.get('val', {}) or 'roc_auc' in partitions_data.get('test', {}),
                is_aggregated=False
            )
            rows.append(row)

            # Add aggregated row if available
            if has_aggregated and aggregated_partitions_data is not None and partition_name in aggregated_partitions_data:
                agg_data = aggregated_partitions_data[partition_name]
                agg_row = TabReportManager._build_csv_row(
                    f"{display_name}*", agg_data, n_features, task_type,
                    'roc_auc' in partitions_data.get('val', {}) or 'roc_auc' in partitions_data.get('test', {}),
                    is_aggregated=True,
                    aggregate_column=aggregate_column
                )
                rows.append(agg_row)

        # Generate CSV content
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerows(rows)

        # Return as string
        csv_content = output.getvalue()
        output.close()

        return csv_content

    @staticmethod
    def _build_csv_row(
        display_name: str,
        data: dict[str, Any],
        n_features: int,
        task_type: TaskType,
        is_binary: bool = False,
        is_aggregated: bool = False,
        aggregate_column: str | None = None
    ) -> list:
        """Build a single CSV row for either raw or aggregated data.

        Args:
            display_name: Row label (e.g., 'Train', 'Test', 'Train*')
            data: Metrics dictionary for this partition
            n_features: Number of features
            task_type: Task type (regression or classification)
            is_binary: Whether this is binary classification
            is_aggregated: Whether this is an aggregated row
            aggregate_column: Name of column used for aggregation

        Returns:
            List of cell values for CSV row
        """
        aggregated_label = aggregate_column if is_aggregated and aggregate_column else ''

        if task_type == TaskType.REGRESSION:
            row = [
                display_name,
                data.get('nsample', ''),
                n_features if n_features > 0 else '',
                f"{data.get('mean', ''):.3f}" if data.get('mean') is not None else '',
                f"{data.get('median', ''):.3f}" if data.get('median') is not None else '',
                f"{data.get('min', ''):.3f}" if data.get('min') is not None else '',
                f"{data.get('max', ''):.3f}" if data.get('max') is not None else '',
                f"{data.get('sd', ''):.3f}" if data.get('sd') is not None else '',
                f"{data.get('cv', ''):.3f}" if data.get('cv') is not None else '',
                f"{data.get('r2', ''):.3f}" if data.get('r2') else '',
                f"{data.get('rmse', ''):.3f}" if data.get('rmse') is not None else '',
                f"{data.get('mse', ''):.3f}" if data.get('mse') is not None else '',
                f"{data.get('sep', ''):.3f}" if data.get('sep') is not None else '',
                f"{data.get('mae', ''):.3f}" if data.get('mae') is not None else '',
                f"{data.get('rpd', ''):.2f}" if data.get('rpd') and data.get('rpd') != float('inf') else '',
                f"{data.get('bias', ''):.3f}" if data.get('bias') is not None else '',
                f"{data.get('consistency', ''):.3f}" if data.get('consistency') is not None else '',
                aggregated_label if is_aggregated else ''
            ]
        else:  # Classification
            row = [
                display_name,
                data.get('nsample', ''),
                n_features if n_features > 0 else '',
                f"{data.get('accuracy', ''):.3f}" if data.get('accuracy') is not None else '',
                f"{data.get('balanced_accuracy', ''):.3f}" if data.get('balanced_accuracy') is not None else '',
                f"{data.get('precision', ''):.3f}" if data.get('precision') is not None else '',
                f"{data.get('balanced_precision', ''):.3f}" if data.get('balanced_precision') is not None else '',
                f"{data.get('recall', ''):.3f}" if data.get('recall') is not None else '',
                f"{data.get('balanced_recall', ''):.3f}" if data.get('balanced_recall') is not None else '',
                f"{data.get('f1', ''):.3f}" if data.get('f1') else '',
                f"{data.get('specificity', ''):.3f}" if data.get('specificity') is not None else ''
            ]
            if is_binary:
                row.append(f"{data.get('roc_auc', ''):.3f}" if data.get('roc_auc') is not None else '')
            row.append(aggregated_label)

        return row

    @staticmethod
    def _calculate_partition_data(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        task_type: str,
        *,
        probabilities: np.ndarray | None = None,
        class_labels: Any = None,
        stored_scores: dict[str, float] | None = None,
        masked_measurement: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Calculate metrics and statistics for a single partition."""
        if masked_measurement is not None:
            return {"nsample": len(y_true), **masked_measurement}
        # Get descriptive statistics for y_true
        stats = evaluator.get_stats(y_true)

        # Get metrics based on task type
        if task_type.lower() == 'regression':
            metric_names = ['mse', 'rmse', 'mae', 'r2', 'bias', 'sep', 'rpd', 'consistency']
        elif task_type.lower() == 'binary_classification':
            metric_names = ['accuracy', 'balanced_accuracy', 'precision', 'balanced_precision', 'recall', 'balanced_recall', 'f1', 'specificity', 'roc_auc']
        else:  # multiclass_classification
            metric_names = ['accuracy', 'balanced_accuracy', 'precision', 'balanced_precision', 'recall', 'balanced_recall', 'f1', 'specificity']

        partition_data: dict[str, Any] = {**stats, "nsample": len(y_true)}
        partition_data.update(evaluator.prediction_scores(
            y_true, y_pred, metric_names, probabilities=probabilities, class_labels=class_labels,
            multiclass=task_type.lower() == "multiclass_classification",
        ))
        if "roc_auc" in metric_names and partition_data["roc_auc"] is None and stored_scores:
            partition_data["roc_auc"] = stored_scores.get("roc_auc", stored_scores.get("auc"))
        if "consistency" in metric_names and evaluator._has_constant_target(y_true):
            partition_data["consistency"] = None  # 1 - RMSE / 0 is not defined.

        return partition_data
