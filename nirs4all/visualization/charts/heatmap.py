"""
HeatmapChart - Heatmap visualization of performance across two variables.

CORE LOGIC:
1. Get all predictions
2. Rank predictions by rank_metric on rank_partition using rank_agg
3. Group by (x_var, y_var)
4. For each cell, get display_metric from display_partition using display_agg
5. Normalize per dataset if requested
6. Render with color based on normalized scores
"""
import contextlib
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Optional

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.figure import Figure

from nirs4all.core import metrics as evaluator
from nirs4all.core.logging import get_logger
from nirs4all.core.metrics import abbreviate_metric
from nirs4all.visualization.chart_utils.annotator import ChartAnnotator
from nirs4all.visualization.chart_utils.matrix_builder import MatrixBuilder
from nirs4all.visualization.chart_utils.normalizer import ScoreNormalizer
from nirs4all.visualization.charts.base import BaseChart

logger = get_logger(__name__)

if TYPE_CHECKING:
    from nirs4all.visualization.predictions import PredictionAnalyzer

class HeatmapChart(BaseChart):
    """Heatmap visualization of performance across two variables.

    Supports flexible ranking and display configurations with multiple
    aggregation strategies.
    """

    def __init__(
        self,
        predictions,
        dataset_name_override: str | None = None,
        config=None,
        analyzer: Optional['PredictionAnalyzer'] = None
    ):
        """Initialize heatmap chart.

        Args:
            predictions: Predictions object instance.
            dataset_name_override: Optional dataset name override.
            config: Optional ChartConfig for customization.
            analyzer: Optional PredictionAnalyzer for cached data access.
        """
        super().__init__(predictions, dataset_name_override, config, analyzer=analyzer)
        self.normalizer = ScoreNormalizer()
        self.annotator = ChartAnnotator(self.config)
        self.matrix_builder = MatrixBuilder()

    def _select_top_k_by_borda(
        self,
        matrix: np.ndarray,
        y_labels: list[str],
        top_k: int,
        higher_better: bool
    ) -> tuple:
        """Select top K models using Borda count ranking.

        Selection strategy:
        1. Always keep the top-1 model for each column (dataset/partition)
        2. Rank remaining models by Borda count (sum of ranks per column)
        3. Select top_k models total

        Args:
            matrix: Score matrix of shape (n_models, n_columns).
            y_labels: List of model names (rows).
            top_k: Number of top models to keep.
            higher_better: If True, higher scores are better.

        Returns:
            Tuple of (filtered_matrix, filtered_y_labels, selected_indices).
        """
        n_models, n_cols = matrix.shape

        if top_k >= n_models:
            return matrix, y_labels, list(range(n_models))

        # Compute per-column ranks (1 = best, n = worst)
        # Handle NaN by assigning worst rank
        ranks = np.zeros_like(matrix)
        for j in range(n_cols):
            col = matrix[:, j].copy()
            valid_mask = ~np.isnan(col)
            n_valid = valid_mask.sum()

            if n_valid == 0:
                ranks[:, j] = n_models  # All worst
                continue

            # Argsort: ascending by default
            if higher_better:
                # Higher is better -> descending order -> negate for argsort
                order = np.argsort(-col)
            else:
                # Lower is better -> ascending order
                order = np.argsort(col)

            # Assign ranks
            for rank_pos, idx in enumerate(order):
                if valid_mask[idx]:
                    ranks[idx, j] = rank_pos + 1  # 1-indexed rank
                else:
                    ranks[idx, j] = n_models  # NaN gets worst rank

        # Step 1: Find top-1 model for each column (must be kept)
        top1_indices = set()
        for j in range(n_cols):
            col = matrix[:, j]
            valid_mask = ~np.isnan(col)
            if valid_mask.any():
                best_idx = np.nanargmax(col) if higher_better else np.nanargmin(col)
                top1_indices.add(best_idx)

        # Step 2: Compute Borda count for all models (lower is better - sum of ranks)
        borda_scores = np.nansum(ranks, axis=1)

        # Step 3: Select remaining models by Borda count
        # First, rank all models by Borda score
        borda_order = np.argsort(borda_scores)  # Lower borda score = better

        selected_set = set(top1_indices)
        for idx in borda_order:
            if len(selected_set) >= top_k:
                break
            selected_set.add(idx)

        # Sort selected indices to maintain original order
        selected_indices_list = sorted(selected_set)

        # Filter matrix and labels
        filtered_matrix = matrix[selected_indices_list, :]
        filtered_labels = [y_labels[i] for i in selected_indices_list]

        return filtered_matrix, filtered_labels, selected_indices_list

    def _compute_ranks_per_column(self, matrix: np.ndarray, higher_better: bool) -> np.ndarray:
        """Compute per-column ranks (1 = best, n = worst).

        Args:
            matrix: Score matrix of shape (n_models, n_columns).
            higher_better: If True, higher scores are better.

        Returns:
            Rank matrix of same shape (1 = best, n = worst, NaN gets n).
        """
        n_models, n_cols = matrix.shape
        ranks = np.zeros_like(matrix)

        for j in range(n_cols):
            col = matrix[:, j].copy()
            valid_mask = ~np.isnan(col)
            n_valid = valid_mask.sum()

            if n_valid == 0:
                ranks[:, j] = n_models
                continue

            order = np.argsort(-col) if higher_better else np.argsort(col)

            for rank_pos, idx in enumerate(order):
                if valid_mask[idx]:
                    ranks[idx, j] = rank_pos + 1
                else:
                    ranks[idx, j] = n_models

        return ranks

    def _sort_by_method(
        self,
        matrix: np.ndarray,
        count_matrix: np.ndarray,
        y_labels: list[str],
        x_labels: list[str],
        rank_partition: str,
        higher_better: bool,
        method: str = 'value'
    ) -> tuple:
        """Sort matrix rows by specified ranking method.

        Args:
            matrix: Score matrix of shape (n_models, n_columns).
            count_matrix: Count matrix of shape (n_models, n_columns).
            y_labels: List of model names (rows).
            x_labels: List of x-axis labels (columns).
            rank_partition: Partition to use for 'value' sorting.
            higher_better: If True, higher scores are better.
            method: Sorting method - one of:
                - 'value': Sort by ranking score on rank_partition column.
                - 'mean': Sort by mean score across all columns.
                - 'median': Sort by median score across all columns.
                - 'borda': Sort by Borda count (sum of ranks, lower = better).
                - 'condorcet': Sort by pairwise wins (Copeland score).
                - 'consensus': Sort by consensus (product of normalized ranks).

        Returns:
            Tuple of (sorted_matrix, sorted_count_matrix, sorted_y_labels).
        """
        n_models = matrix.shape[0]

        if method == 'value':
            # Original behavior: sort by single column
            rank_col_idx = x_labels.index(rank_partition) if rank_partition in x_labels else 0

            rank_scores = matrix[:, rank_col_idx]
            sort_scores = np.where(
                np.isnan(rank_scores),
                float('-inf') if higher_better else float('inf'),
                rank_scores
            )

            sorted_indices = np.argsort(-sort_scores) if higher_better else np.argsort(sort_scores)

        elif method == 'mean':
            # Mean score across all columns
            mean_scores = np.nanmean(matrix, axis=1)
            sort_scores = np.where(
                np.isnan(mean_scores),
                float('-inf') if higher_better else float('inf'),
                mean_scores
            )
            sorted_indices = np.argsort(-sort_scores) if higher_better else np.argsort(sort_scores)

        elif method == 'median':
            # Median score across all columns
            median_scores = np.nanmedian(matrix, axis=1)
            sort_scores = np.where(
                np.isnan(median_scores),
                float('-inf') if higher_better else float('inf'),
                median_scores
            )
            sorted_indices = np.argsort(-sort_scores) if higher_better else np.argsort(sort_scores)

        elif method == 'borda':
            # Borda count: sum of ranks (lower = better)
            ranks = self._compute_ranks_per_column(matrix, higher_better)
            borda_scores = np.nansum(ranks, axis=1)
            # Handle all-NaN rows
            borda_scores = np.where(
                np.all(np.isnan(matrix), axis=1),
                float('inf'),
                borda_scores
            )
            sorted_indices = np.argsort(borda_scores)  # Lower is better

        elif method == 'condorcet':
            # Condorcet/Copeland: count pairwise wins
            # For each pair of models, compare across all columns
            wins = np.zeros(n_models)

            for i in range(n_models):
                for j in range(i + 1, n_models):
                    # Compare model i vs model j across all columns
                    i_scores = matrix[i, :]
                    j_scores = matrix[j, :]

                    # Count columns where i beats j (handling NaN)
                    valid_mask = ~np.isnan(i_scores) & ~np.isnan(j_scores)
                    if not valid_mask.any():
                        continue

                    if higher_better:
                        i_wins = np.sum(i_scores[valid_mask] > j_scores[valid_mask])
                        j_wins = np.sum(j_scores[valid_mask] > i_scores[valid_mask])
                    else:
                        i_wins = np.sum(i_scores[valid_mask] < j_scores[valid_mask])
                        j_wins = np.sum(j_scores[valid_mask] < i_scores[valid_mask])

                    if i_wins > j_wins:
                        wins[i] += 1
                    elif j_wins > i_wins:
                        wins[j] += 1
                    # Ties: no points awarded

            # Handle all-NaN rows
            wins = np.where(
                np.all(np.isnan(matrix), axis=1),
                float('-inf'),
                wins
            )
            sorted_indices = np.argsort(-wins)  # Higher wins = better

        elif method == 'consensus':
            # Consensus: geometric mean of normalized ranks
            # Models that consistently rank well get higher scores
            ranks = self._compute_ranks_per_column(matrix, higher_better)
            n_cols = matrix.shape[1]

            # Normalize ranks to [0, 1] where 1 = best
            normalized_ranks = 1 - (ranks - 1) / max(n_models - 1, 1)

            # Geometric mean (product ^ (1/n))
            # Use log-sum for numerical stability
            with np.errstate(divide='ignore'):
                log_ranks = np.log(normalized_ranks + 1e-10)
            consensus_scores = np.exp(np.nanmean(log_ranks, axis=1))

            # Handle all-NaN rows
            consensus_scores = np.where(
                np.all(np.isnan(matrix), axis=1),
                float('-inf'),
                consensus_scores
            )
            sorted_indices = np.argsort(-consensus_scores)  # Higher = better

        else:
            raise ValueError(
                f"Unknown sort method: {method}. "
                f"Use 'value', 'mean', 'median', 'borda', 'condorcet', or 'consensus'."
            )

        # Reorder everything
        sorted_matrix = matrix[sorted_indices, :]
        sorted_count_matrix = count_matrix[sorted_indices, :]
        sorted_y_labels = [y_labels[i] for i in sorted_indices]

        return sorted_matrix, sorted_count_matrix, sorted_y_labels

    def validate_inputs(self, x_var: str, y_var: str, rank_metric: str, **kwargs) -> None:
        """Validate inputs."""
        if not x_var or not isinstance(x_var, str):
            raise ValueError("x_var must be a non-empty string")
        if not y_var or not isinstance(y_var, str):
            raise ValueError("y_var must be a non-empty string")
        if not rank_metric or not isinstance(rank_metric, str):
            raise ValueError("rank_metric must be a non-empty string")

    def render(
        self,
        x_var: str,
        y_var: str,
        rank_metric: str | None = None,
        rank_partition: str = 'val',
        display_metric: str = '',
        display_partition: str = 'test',
        figsize: tuple | None = None,
        normalize: bool = False,
        rank_agg: str = 'best',
        display_agg: str = 'mean',
        show_counts: bool = True,
        local_scale: bool = False,
        column_scale: bool = False,
        aggregate: bool | str | None = None,
        aggregate_method: str | None = None,
        aggregate_exclude_outliers: bool | None = None,
        score_scope: str = 'refit',
        top_k: int | None = None,
        sort_by: str | None = None,
        task_type: str | None = None,
        **filters
    ) -> Figure | list[Figure]:
        """Render performance heatmap (Optimized with Polars).

        Uses vectorized operations for 20x+ speedup.
        When aggregate is provided, uses the slower but accurate aggregation path.

        Args:
            x_var: Variable for X-axis (columns).
            y_var: Variable for Y-axis (rows).
            rank_metric: Metric used for ranking models.
            rank_partition: Partition used for ranking ('val', 'test', 'train').
            display_metric: Metric displayed in cells.
            display_partition: Partition for display metric.
            figsize: Figure size (auto-computed if None).
            normalize: Whether to normalize displayed values.
            rank_agg: Ranking aggregation ('best', 'worst', 'mean', 'median').
            display_agg: Display aggregation strategy.
            show_counts: Whether to show sample counts.
            local_scale: If True, use local scale for colors.
            column_scale: If True, normalize colors per column (best in column = 1.0).
                         Automatically sets local_scale=False when enabled.
            aggregate: Aggregation mode for sample-level aggregation.
            aggregate_method: Aggregation method (``"mean"``, ``"median"``,
                or ``"vote"``).
            aggregate_exclude_outliers: Whether grouped aggregation excludes
                outliers before reducing each group.
            top_k: If provided, show only top K models. Selection uses Borda count:
                   first keeps top-1 per column, then ranks by Borda count.
            sort_by: Sorting method for Y-axis (rows). Options:
                - None: Alphabetical sorting (default).
                - 'value': Sort by ranking score on rank_partition column.
                - 'mean': Sort by mean score across all columns.
                - 'median': Sort by median score across all columns.
                - 'borda': Sort by Borda count (sum of ranks across columns).
                - 'condorcet': Sort by pairwise wins (Copeland method).
                - 'consensus': Sort by consensus (geometric mean of normalized ranks).
            task_type: If provided, filter predictions to this task type. When None
                and mixed task types exist, renders separate figures per task type.
            **filters: Additional filters for predictions.

        Returns:
            Matplotlib Figure with the heatmap, or a list of Figures when auto-separating by task type.
        """
        t0 = time.time()

        # Auto-separate when mixed task types and no explicit task_type
        if task_type is None:
            unique_types = self._get_unique_task_types()
            has_clf = any('classification' in t for t in unique_types)
            has_reg = 'regression' in unique_types
            if has_clf and has_reg:
                import warnings
                warnings.warn(
                    "Mixed task types detected — rendering separate figures per task type.",
                    UserWarning,
                    stacklevel=2,
                )
                figures = []
                for tt in unique_types:
                    fig = self.render(
                        x_var=x_var, y_var=y_var, rank_metric=rank_metric,
                        rank_partition=rank_partition, display_metric=display_metric,
                        display_partition=display_partition, figsize=figsize,
                        normalize=normalize, rank_agg=rank_agg, display_agg=display_agg,
                        show_counts=show_counts, local_scale=local_scale,
                        column_scale=column_scale, aggregate=aggregate,
                        aggregate_method=aggregate_method,
                        aggregate_exclude_outliers=aggregate_exclude_outliers,
                        score_scope=score_scope, top_k=top_k,
                        sort_by=sort_by, task_type=tt,
                        **filters,
                    )
                    if isinstance(fig, list):
                        figures.extend(fig)
                    else:
                        figures.append(fig)
                return figures

        # Auto-detect metric if not provided
        if rank_metric is None:
            rank_metric = display_metric if display_metric else self._get_default_metric(task_type_filter=task_type)

        self.validate_inputs(x_var, y_var, rank_metric)

        if figsize is None:
            figsize = self.config.get_figsize('medium')

        if not display_metric:
            display_metric = rank_metric

        effective_aggregate = self._normalize_aggregate(aggregate)

        # If aggregation is requested, use the slower but accurate path
        if effective_aggregate is not None:
            return self._render_with_aggregation(
                x_var=x_var,
                y_var=y_var,
                rank_metric=rank_metric,
                rank_partition=rank_partition,
                display_metric=display_metric,
                display_partition=display_partition,
                figsize=figsize,
                normalize=normalize,
                rank_agg=rank_agg,
                display_agg=display_agg,
                show_counts=show_counts,
                local_scale=local_scale,
                column_scale=column_scale,
                aggregate=effective_aggregate,
                aggregate_method=aggregate_method,
                aggregate_exclude_outliers=aggregate_exclude_outliers,
                score_scope=score_scope,
                top_k=top_k,
                sort_by=sort_by,
                task_type=task_type,
                **filters
            )

        # Determine if partition or dataset_name is used as a grouping variable
        is_partition_grouped = (x_var == 'partition' or y_var == 'partition')
        is_dataset_grouped = (x_var == 'dataset_name' or y_var == 'dataset_name')

        # Remove grouping variables from filters
        all_filters = dict(filters)
        if is_partition_grouped:
            all_filters.pop('partition', None)
        if is_dataset_grouped:
            all_filters.pop('dataset_name', None)

        # Remove internal parameters
        for k in ['aggregation', 'rank_agg', 'display_agg', 'show_counts', 'figsize', 'aggregate']:
            all_filters.pop(k, None)

        # --- POLARS OPTIMIZATION START ---
        df = self._filter_score_scope(self.predictions.to_dataframe(), score_scope)

        # Filter by task_type if specified
        if task_type is not None and 'task_type' in df.columns:
            tt_lower = task_type.lower()
            if tt_lower in ('classification', 'clf'):
                df = df.filter(pl.col('task_type').str.contains('classification'))
            elif tt_lower == 'binary':
                df = df.filter(pl.col('task_type') == 'binary_classification')
            elif tt_lower == 'multiclass':
                df = df.filter(pl.col('task_type') == 'multiclass_classification')
            else:
                df = df.filter(pl.col('task_type') == ('regression' if tt_lower in ('reg', 'regression') else task_type))

        # Normalize model_name to lowercase to merge case-insensitive duplicates
        if 'model_name' in df.columns:
            df = df.with_columns(pl.col('model_name').str.to_lowercase())

        # 1. Apply Filters
        for k, v in all_filters.items():
            if k in df.columns:
                df = df.filter(pl.col(k) == (v.lower() if k == "model_name" and isinstance(v, str) else v))

        if df.height == 0:
            return self._create_empty_figure(
                figsize,
                f'No predictions found for x={x_var}, y={y_var}, metric={display_metric}'
            )

        # 2. Define Score Extraction Logic (Vectorized)
        def get_score_expr(metric_name, partition_name):
            # Priority 1: Direct column if metric matches
            # Priority 2: JSON metric from scores
            # Priority 3: Null

            # Direct column (e.g. 'val_score')
            col_score = f"{partition_name}_score"

            # Decode the selected JSON number, preserving sign and exponent.
            score_path = f'$["{partition_name}"]["{metric_name}"]'

            return (
                pl.when(pl.col("metric") == metric_name)
                .then(pl.col(col_score))
                .otherwise(
                    pl.col("scores").str.replace_all(r'(:\s*)(?:NaN|-?Infinity)(\s*[,}])', '${1}null${2}').str.json_path_match(score_path).cast(pl.Float64, strict=False)
                )
            )

        # 3. Prepare Rank and Display Data
        # We need to join rank partition data with display partition data
        # Identity columns for joining
        join_cols = ['dataset_name', 'model_name', 'config_name', 'fold_id', 'step_idx', 'op_counter']
        # Ensure columns exist
        join_cols = [c for c in join_cols if c in df.columns]

        # Rank Data
        rank_select_cols = list(set(join_cols + ["rank_score", x_var, y_var]))
        df_rank = (
            df.filter(pl.col("partition") == rank_partition)
            .with_columns(get_score_expr(rank_metric, rank_partition).alias("rank_score"))
            .select(rank_select_cols)  # Include grouping vars if present
        )

        # Display Data
        if is_partition_grouped:
            # If grouped by partition, we need all partitions, not just display_partition
            # Compute score for each partition, then select based on row's partition value
            df_disp = df.with_columns(
                get_score_expr(display_metric, "test").alias("display_score_test"),
                get_score_expr(display_metric, "val").alias("display_score_val"),
                get_score_expr(display_metric, "train").alias("display_score_train"),
            ).with_columns(
                pl.when(pl.col("partition") == "test").then(pl.col("display_score_test"))
                .when(pl.col("partition") == "val").then(pl.col("display_score_val"))
                .when(pl.col("partition") == "train").then(pl.col("display_score_train"))
                .otherwise(None)
                .alias("display_score")
            )
        else:
            disp_select_cols = list(set(join_cols + ["display_score", x_var, y_var]))
            df_disp = (
                df.filter(pl.col("partition") == display_partition)
                .with_columns(get_score_expr(display_metric, display_partition).alias("display_score"))
                .select(disp_select_cols)
            )

        # 4. Join
        # If rank and display partitions are same, we don't need join, just filter
        if rank_partition == display_partition and rank_metric == display_metric and not is_partition_grouped:
            combined = df_rank.with_columns(pl.col("rank_score").alias("display_score"))
        elif is_partition_grouped:
            # If partition grouped, we join rank info (for selection) onto all rows
            # This allows selecting the "best fold" based on val, but showing all partitions for that fold
            combined = df_disp.join(df_rank.select(join_cols + ["rank_score"]), on=join_cols, how="left")
        else:
            combined = df_disp.join(df_rank.select(join_cols + ["rank_score"]), on=join_cols, how="left")

        # 5. Group and Aggregate
        # We need to group by (x_var, y_var)
        # And aggregate: select best model based on rank_score, then take its display_score

        # Filter out nulls. A refit model has no validation rows, so it needs no rank score.
        ranked = pl.col("rank_score").is_not_null() | (pl.col("fold_id").cast(pl.String) == "final")
        combined = combined.filter(ranked & pl.col("display_score").is_not_null())

        if combined.height == 0:
            return self._create_empty_figure(
                figsize, f"No valid scores found for {x_var} vs {y_var} "
                f"(scope={score_scope}, rank={rank_partition}/{rank_metric}, display={display_partition}/{display_metric})"
            )

        # Sort for ranking
        rank_higher_better = self._is_higher_better(rank_metric)
        combined = combined.sort("rank_score", descending=rank_higher_better)

        # Display reduction is independent of the rank metric/aggregation.
        display_score = pl.col("display_score")
        display_higher_better = self._is_higher_better(display_metric)
        if display_agg == 'best':
            score_expr = display_score.max() if display_higher_better else display_score.min()
        elif display_agg == 'worst':
            score_expr = display_score.min() if display_higher_better else display_score.max()
        elif display_agg == 'mean':
            score_expr = display_score.mean()
        elif display_agg == 'median':
            score_expr = display_score.median()
        else:
            raise ValueError(f"Unsupported display aggregation: {display_agg}")
        agg_df = combined.group_by([x_var, y_var]).agg([
            score_expr.alias("agg_score"), pl.len().alias("count")
        ])

        # 6. Build Matrix (Pivot)
        # Polars pivot is great
        # We need a matrix of scores and a matrix of counts

        # Collect unique labels
        x_labels = sorted([str(x) for x in agg_df[x_var].unique().to_list()], key=self._natural_sort_key)
        y_labels = sorted([str(y) for y in agg_df[y_var].unique().to_list()], key=self._natural_sort_key)

        # Create mapping for indices
        x_map = {x: i for i, x in enumerate(x_labels)}
        y_map = {y: i for i, y in enumerate(y_labels)}

        matrix = np.full((len(y_labels), len(x_labels)), np.nan)
        count_matrix = np.zeros((len(y_labels), len(x_labels)), dtype=int)

        # Fill matrix
        # Iterate over aggregated rows (much fewer than raw predictions)
        for row in agg_df.to_dicts():
            x_val = str(row[x_var])
            y_val = str(row[y_var])
            score = row["agg_score"]
            count = row["count"]

            if x_val in x_map and y_val in y_map:
                matrix[y_map[y_val], x_map[x_val]] = score
                count_matrix[y_map[y_val], x_map[x_val]] = count

        t1 = time.time()
        logger.debug(f"Data wrangling time: {t1 - t0:.4f} seconds")

        # --- POLARS OPTIMIZATION END ---

        # Determine if higher is better for display/ranking metric
        display_higher_better = self._is_higher_better(display_metric)
        rank_higher_better = self._is_higher_better(rank_metric)

        # Sort by specified method if requested (before top_k filtering)
        if sort_by:
            matrix, count_matrix, y_labels = self._sort_by_method(
                matrix, count_matrix, y_labels, x_labels,
                rank_partition, rank_higher_better, sort_by
            )

        # Apply top_k filtering if requested
        if top_k is not None and top_k > 0:
            matrix, y_labels, selected_indices = self._select_top_k_by_borda(
                matrix, y_labels, top_k, display_higher_better
            )
            count_matrix = count_matrix[selected_indices, :]

        # Auto-compute figsize based on number of labels (always recompute for dynamic sizing)
        figsize = self._compute_figsize(len(x_labels), len(y_labels))

        # Normalize for colors
        normalize_per_row = is_dataset_grouped and (y_var == 'dataset_name')

        # column_scale overrides local_scale and per_row normalization
        if column_scale:
            local_scale = False
            normalized_matrix = self.normalizer.normalize(
                matrix, display_higher_better, per_column=True
            )
        else:
            normalized_matrix = self.normalizer.normalize(
                matrix, display_higher_better, per_row=normalize_per_row
            )

        # Render
        fig = self._render_heatmap(
            matrix, normalized_matrix, count_matrix,
            x_labels, y_labels, x_var, y_var,
            rank_metric, rank_partition, rank_agg,
            display_metric, display_partition, display_agg,
            figsize, normalize, show_counts, local_scale, display_higher_better,
            column_scale, top_k, sort_by
        )

        t2 = time.time()
        logger.debug(f"Matplotlib render time: {t2 - t1:.4f} seconds")

        return fig

    def _compute_figsize(self, n_x: int, n_y: int) -> tuple:
        """Compute optimal figure size based on number of labels.

        Ensures labels don't overlap by scaling height with number of Y labels
        and width with number of X labels.

        Args:
            n_x: Number of X-axis labels.
            n_y: Number of Y-axis labels.

        Returns:
            Tuple of (width, height) in inches.
        """
        # Base sizes
        if n_y <= 8:
            base_width, base_height = self.config.get_figsize('small')
        else:
            base_width, base_height = self.config.get_figsize('medium')

        # Minimum cell size (in inches) to avoid overlap
        min_cell_height = 0.35  # ~0.35 inches per Y label
        min_cell_width = 0.6   # ~0.6 inches per X label (rotated labels need more width)

        # Compute required size
        required_height = max(base_height, n_y * min_cell_height + 2)  # +2 for margins/title
        required_width = max(base_width, n_x * min_cell_width + 3)     # +3 for y-labels/colorbar

        # Cap at reasonable maximum
        max_height = 40
        max_width = 30

        return (min(required_width, max_width), min(required_height, max_height))

    def _build_heatmap_title(
        self,
        display_agg: str,
        display_metric: str,
        display_partition: str,
        rank_agg: str,
        rank_metric: str,
        rank_partition: str,
        column_scale: bool = False,
        top_k: int | None = None,
        sort_by: str | None = None,
        aggregate: str | None = None
    ) -> tuple:
        """Build compact heatmap title with optional two-line layout.

        Uses metric abbreviations and short indicators to keep titles readable.
        Splits into two lines if content is too long.

        Args:
            display_agg: Display aggregation method.
            display_metric: Display metric name.
            display_partition: Display partition name.
            rank_agg: Ranking aggregation method.
            rank_metric: Ranking metric name.
            rank_partition: Ranking partition name.
            column_scale: Whether column scaling is enabled.
            top_k: Number of top models shown (if any).
            sort_by: Sorting method (if any).
            aggregate: Aggregation column (if any).

        Returns:
            Tuple of (title_string, fontsize).
        """
        # Use abbreviated metric names
        display_abbrev = abbreviate_metric(display_metric)
        rank_abbrev = abbreviate_metric(rank_metric)

        # Abbreviate aggregation methods
        agg_abbrev = {'best': 'Best', 'worst': 'Worst', 'mean': 'Mean', 'median': 'Med'}
        display_agg_short = agg_abbrev.get(display_agg, display_agg.title())
        rank_agg_short = agg_abbrev.get(rank_agg, rank_agg.title())

        # Build main title part: "Mean RMSE [test]"
        main_title = f"{display_agg_short} {display_abbrev} [{display_partition}]"

        # Build modifiers (short form)
        modifiers = []
        if top_k is not None and top_k > 0:
            modifiers.append(f"Top{top_k}")
        if aggregate:
            modifiers.append(f"agg:{aggregate}")
        if column_scale:
            modifiers.append("col-norm")
        if sort_by and sort_by != 'value':
            modifiers.append(f"sort:{sort_by}")

        # Build ranking info if different from display
        rank_info = ""
        if rank_partition != display_partition or rank_metric != display_metric or rank_agg != display_agg:
            rank_info = f"(rank: {rank_agg_short} {rank_abbrev} [{rank_partition}])"

        # Combine parts
        if modifiers:
            modifier_str = " ".join(modifiers)
            line1 = f"{main_title} [{modifier_str}]"
        else:
            line1 = main_title

        # Determine if we need two lines
        full_title = f"{line1} {rank_info}".strip() if rank_info else line1
        title_fontsize = self.config.title_fontsize

        # If title is too long, use two lines and reduce font
        if len(full_title) > 60:
            title = f"{line1}\n{rank_info}" if rank_info else line1
            title_fontsize = self.config.title_fontsize - 2
        else:
            title = full_title

        return title, title_fontsize

    @staticmethod
    def _is_higher_better(metric: str) -> bool:
        """Check if metric is higher-is-better."""
        from nirs4all.core.metrics import is_higher_better
        return is_higher_better(metric)

    def _render_heatmap(
        self,
        matrix: np.ndarray,
        normalized_matrix: np.ndarray,
        count_matrix: np.ndarray,
        x_labels: list[str],
        y_labels: list[str],
        x_var: str,
        y_var: str,
        rank_metric: str,
        rank_partition: str,
        rank_agg: str,
        display_metric: str,
        display_partition: str,
        display_agg: str,
        figsize: tuple,
        normalize: bool,
        show_counts: bool,
        local_scale: bool,
        display_higher_better: bool,
        column_scale: bool = False,
        top_k: int | None = None,
        sort_by: str | None = None
    ) -> Figure:
        """Render the heatmap figure."""
        fig, ax = plt.subplots(figsize=figsize)

        # Determine scaling mode
        # Force local_scale=True for regression metrics (unbounded) unless explicitly set
        is_bounded_0_1 = display_metric.lower() in [
            'accuracy', 'balanced_accuracy', 'precision', 'recall', 'f1',
            'specificity', 'auc', 'roc_auc', 'jaccard'
        ] or any(m in display_metric.lower() for m in ['accuracy', 'precision', 'recall', 'f1'])

        use_local_scale = local_scale or not is_bounded_0_1

        # When column_scale is enabled, use normalized matrix for coloring
        # with 0-1 scale (each column independently normalized)
        # ALWAYS use normalized_matrix for coloring - it maps best→1.0 (green), worst→0.0 (red)
        # But colorbar can show actual values (when normalize=False) or 0-1 (when normalize=True)
        if column_scale:
            display_data = np.ma.masked_invalid(normalized_matrix)
            if normalize:
                vmin = 0
                vmax = 1
                cbar_label = f'Normalized {display_metric.upper()}\n(per-column: green=best)'
            else:
                vmin = 0
                vmax = 1
                cbar_label = f'{display_metric.upper()}\n(per-column: green=best)'
        elif use_local_scale:
            display_data = np.ma.masked_invalid(normalized_matrix)
            if normalize:
                vmin = 0
                vmax = 1
                cbar_label = f'Normalized {display_metric.upper()}\n(green=best, red=worst)'
            else:
                vmin = 0
                vmax = 1
                cbar_label = f'{display_metric.upper()}\n(green=best, red=worst)'
        else:
            display_data = np.ma.masked_invalid(normalized_matrix)
            if normalize:
                vmin = 0
                vmax = 1
                cbar_label = f'Normalized {display_metric.upper()}\n(green=best, red=worst)'
            else:
                vmin = 0
                vmax = 1
                cbar_label = f'{display_metric.upper()}\n(green=best, red=worst)'

        # Use colormap directly - normalizer already handles direction inversion
        # (best values always map to 1.0, worst to 0.0)
        cmap_name = self.config.heatmap_colormap

        im = ax.imshow(
            display_data,
            cmap=cmap_name,
            aspect='auto',
            vmin=vmin,
            vmax=vmax
        )

        # Colorbar with actual or normalized ticks
        cbar = plt.colorbar(im, ax=ax, shrink=0.8)

        # If not normalizing, override colorbar ticks to show actual metric values
        if not normalize and not column_scale:
            # Map normalized 0-1 range to actual metric range
            actual_min = np.nanmin(matrix)
            actual_max = np.nanmax(matrix)
            if not np.isnan(actual_min) and not np.isnan(actual_max):
                # Create ticks at 0, 0.25, 0.5, 0.75, 1.0 normalized positions
                # For lower-is-better metrics: 0.0→max (worst/red), 1.0→min (best/green)
                # For higher-is-better metrics: 0.0→min (worst/red), 1.0→max (best/green)
                norm_ticks = [0.0, 0.25, 0.5, 0.75, 1.0]
                if display_higher_better:
                    # 0.0 → min (worst), 1.0 → max (best)
                    actual_ticks = [actual_min + (actual_max - actual_min) * t for t in norm_ticks]
                else:
                    # 0.0 → max (worst), 1.0 → min (best) - reversed!
                    actual_ticks = [actual_max - (actual_max - actual_min) * t for t in norm_ticks]
                cbar.set_ticks(norm_ticks)
                cbar.set_ticklabels([f'{v:.3g}' for v in actual_ticks])

        cbar.set_label(cbar_label, fontsize=self.config.label_fontsize)
        cbar.ax.tick_params(labelsize=self.config.tick_fontsize)

        # Adapt font size based on number of labels to avoid overlap
        n_y = len(y_labels)
        tick_fontsize = self.config.tick_fontsize
        if n_y > 30:
            tick_fontsize = max(5, tick_fontsize - 3)
        elif n_y > 20:
            tick_fontsize = max(6, tick_fontsize - 2)
        elif n_y > 15:
            tick_fontsize = max(7, tick_fontsize - 1)

        # Axis labels
        x_labels_display = [str(lbl)[:25] + '...' if len(str(lbl)) > 25 else str(lbl) for lbl in x_labels]
        y_labels_display = [str(lbl)[:25] + '...' if len(str(lbl)) > 25 else str(lbl) for lbl in y_labels]

        ax.set_xticks(range(len(x_labels)))
        ax.set_yticks(range(len(y_labels)))
        ax.set_xticklabels(x_labels_display, rotation=45, ha='right', fontsize=tick_fontsize)
        ax.set_yticklabels(y_labels_display, fontsize=tick_fontsize)
        ax.set_xlabel(x_var.replace('_', ' ').title(), fontsize=self.config.label_fontsize)
        ax.set_ylabel(y_var.replace('_', ' ').title(), fontsize=self.config.label_fontsize)

        # Build title using helper method
        title, title_fontsize = self._build_heatmap_title(
            display_agg=display_agg,
            display_metric=display_metric,
            display_partition=display_partition,
            rank_agg=rank_agg,
            rank_metric=rank_metric,
            rank_partition=rank_partition,
            column_scale=column_scale,
            top_k=top_k,
            sort_by=sort_by,
            aggregate=None
        )
        ax.set_title(title, fontsize=title_fontsize, pad=10)

        # Cell annotations
        # Use normalized matrix if normalize=True, otherwise use raw matrix
        display_matrix = normalized_matrix if normalize else matrix
        self.annotator.add_heatmap_annotations(
            ax, display_matrix, normalized_matrix, count_matrix,
            x_labels, y_labels, show_counts
        )

        plt.tight_layout()
        return fig

    def _render_with_aggregation(
        self,
        x_var: str,
        y_var: str,
        rank_metric: str,
        rank_partition: str,
        display_metric: str,
        display_partition: str,
        figsize: tuple,
        normalize: bool,
        rank_agg: str,
        display_agg: str,
        show_counts: bool,
        local_scale: bool,
        column_scale: bool,
        aggregate: str,
        aggregate_method: str | None = None,
        aggregate_exclude_outliers: bool | None = None,
        score_scope: str = 'refit',
        top_k: int | None = None,
        sort_by: str | None = None,
        task_type: str | None = None,
        **filters
    ) -> Figure:
        """Render heatmap with aggregation support.

        CRITICAL FIX: This method now performs GLOBAL ranking first, then builds
        the matrix from ranked results. This ensures consistency with confusion
        matrix and top list displays.

        Flow:
        1. Get ALL predictions with aggregation applied (one call to top with large n)
        2. Build rank_scores dict keyed by y_var value (model_name, etc.)
        3. Build matrix using display_metric scores from the globally ranked predictions
        4. Sort by rank_score (not display_score) to maintain ranking consistency
        """
        t0 = time.time()

        # Determine if partition or dataset_name is used as a grouping variable
        is_partition_grouped = (x_var == 'partition' or y_var == 'partition')
        is_dataset_grouped = (x_var == 'dataset_name' or y_var == 'dataset_name')

        # Remove internal parameters from filters
        all_filters = dict(filters)
        for k in ['aggregation', 'rank_agg', 'display_agg', 'show_counts', 'figsize', 'aggregate', 'column_scale']:
            all_filters.pop(k, None)

        df = self._filter_score_scope(self.predictions.to_dataframe(), score_scope)

        # Filter by task_type if specified
        if task_type is not None and 'task_type' in df.columns:
            tt_lower = task_type.lower()
            if tt_lower in ('classification', 'clf'):
                df = df.filter(pl.col('task_type').str.contains('classification'))
            elif tt_lower == 'binary':
                df = df.filter(pl.col('task_type') == 'binary_classification')
            elif tt_lower == 'multiclass':
                df = df.filter(pl.col('task_type') == 'multiclass_classification')
            else:
                df = df.filter(pl.col('task_type') == ('regression' if tt_lower in ('reg', 'regression') else task_type))

        # For case-insensitive grouping, create a lowercase version of model_name
        original_model_names = {}
        if 'model_name' in df.columns:
            for row in df.select(['model_name']).unique().to_dicts():
                orig = row['model_name']
                lower = orig.lower() if orig else orig
                if lower not in original_model_names:
                    original_model_names[lower] = orig
            df = df.with_columns(pl.col('model_name').str.to_lowercase())

        # Apply filters
        for k, v in all_filters.items():
            if k in df.columns:
                df = df.filter(pl.col(k) == (v.lower() if k == "model_name" and isinstance(v, str) else v))

        if df.height == 0:
            return self._create_empty_figure(
                figsize,
                f'No predictions found for x={x_var}, y={y_var}, metric={display_metric}'
            )

        # Get unique combinations of x_var and y_var
        source_df = df if is_partition_grouped else df.filter(pl.col("partition") == display_partition)

        if source_df.height == 0:
            return self._create_empty_figure(
                figsize,
                f'No predictions found for partition: {display_partition}'
            )

        # Get unique x and y values
        x_labels = sorted([str(x) for x in source_df[x_var].unique().to_list()], key=self._natural_sort_key)
        y_labels = sorted([str(y) for y in source_df[y_var].unique().to_list()], key=self._natural_sort_key)

        # Create mappings
        x_map = {x: i for i, x in enumerate(x_labels)}
        y_map = {y: i for i, y in enumerate(y_labels)}

        matrix = np.full((len(y_labels), len(x_labels)), np.nan)
        count_matrix = np.zeros((len(y_labels), len(x_labels)), dtype=int)

        # Select the best aggregated prediction for each cell. Partition axes
        # are filled from the selected prediction's enriched partition data.
        try:
            group_by_cols = list(dict.fromkeys(var for var in (y_var, x_var) if var != 'partition'))

            all_top_preds = self._get_ranked_predictions(
                n=10000,  # Retain the population for independent display reduction.
                rank_metric=rank_metric,
                rank_partition=rank_partition,
                display_metrics=[display_metric, rank_metric] if display_metric != rank_metric else [rank_metric],
                display_partition=display_partition,
                aggregate_partitions=True,
                aggregate=aggregate,
                aggregate_method=aggregate_method,
                aggregate_exclude_outliers=aggregate_exclude_outliers,
                group_by=group_by_cols,
                score_scope=score_scope,
                task_type=task_type,
                **all_filters
            )
        except Exception as e:
            raise ValueError(f"Failed to get aggregated predictions: {e}") from e

        if not all_top_preds:
            return self._create_empty_figure(
                figsize,
                f'No predictions found for x={x_var}, y={y_var}, metric={display_metric}'
            )

        # Predictions retain rank order, so first occurrence selects each row's
        # best rank score while all of its cells remain available.
        rank_higher_better = self._is_higher_better(rank_metric)

        cell_predictions: dict[tuple[str, ...], dict[str, Any]] = {}
        for pred in all_top_preds:
            key = tuple(
                str(pred.get(var, 'Unknown')).lower() if var in ['model_name', 'model_classname']
                else str(pred.get(var, 'Unknown'))
                for var in group_by_cols
            )
            cell_predictions.setdefault(key, pred)

        # Build y_labels from unique y_var values (in rank order)
        if y_var != 'partition':
            y_labels = list(dict.fromkeys(key[group_by_cols.index(y_var)] for key in cell_predictions))

        # Apply top_k limit after grouping
        if top_k is not None and top_k > 0:
            y_labels = y_labels[:top_k]

        # Update y_map with new labels
        y_map = {y: i for i, y in enumerate(y_labels)}

        # Rebuild matrix with correct dimensions
        matrix = np.full((len(y_labels), len(x_labels)), np.nan)
        count_matrix = np.zeros((len(y_labels), len(x_labels)), dtype=int)

        # Fill matrix from predictions (already in rank order)
        cell_scores: dict[tuple[int, int], list[float]] = {}
        for pred in all_top_preds:
            y_val = pred.get(y_var, 'Unknown')
            y_label = str(y_val).lower() if y_var in ['model_name', 'model_classname'] else str(y_val)
            if y_var != 'partition' and y_label not in y_map:
                continue
            partitions = pred.get('partitions', {})

            # Fill in scores for each x_var (partition) column
            if is_partition_grouped:
                # Fill either orientation of the partition axis.
                for partition_name in ['train', 'val', 'test']:
                    x_label = partition_name if x_var == 'partition' else str(pred.get(x_var, 'Unknown'))
                    if x_var in ['model_name', 'model_classname']:
                        x_label = x_label.lower()
                    row_label = partition_name if y_var == 'partition' else y_label
                    if x_label not in x_map or row_label not in y_map:
                        continue
                    x_idx = x_map[x_label]
                    y_idx = y_map[row_label]

                    partition_data = partitions.get(partition_name, {})
                    score = partition_data.get(display_metric)

                    if score is None:
                        y_true = partition_data.get('y_true')
                        y_pred = partition_data.get('y_pred')
                        if y_true is not None and y_pred is not None:
                            with contextlib.suppress(Exception):
                                score = evaluator.eval(y_true, y_pred, display_metric)

                    if score is not None:
                        cell_scores.setdefault((y_idx, x_idx), []).append(float(score))
                        y_pred_arr = partition_data.get('y_pred')
                        count_matrix[y_idx, x_idx] += len(y_pred_arr) if y_pred_arr is not None else 1
            else:
                y_idx = y_map[y_label]
                # Single partition display
                partition_data = partitions.get(display_partition, {})
                score = partition_data.get(display_metric)

                if score is None:
                    y_true = partition_data.get('y_true')
                    y_pred = partition_data.get('y_pred')
                    if y_true is not None and y_pred is not None:
                        with contextlib.suppress(Exception):
                            score = evaluator.eval(y_true, y_pred, display_metric)

                # Fill the selected prediction's own (x, y) cell.
                if x_labels:
                    x_val = pred.get(x_var, x_labels[0])
                    x_val_str = str(x_val).lower() if x_var == 'model_name' else str(x_val)
                    if x_val_str in x_map:
                        x_idx = x_map[x_val_str]
                        if score is not None:
                            cell_scores.setdefault((y_idx, x_idx), []).append(float(score))
                            y_pred_arr = partition_data.get('y_pred')
                            count_matrix[y_idx, x_idx] += len(y_pred_arr) if y_pred_arr is not None else 1

        display_higher_better = self._is_higher_better(display_metric)
        reducers: dict[str, Callable[[list[float]], Any]] = {
            'best': np.max if display_higher_better else np.min,
            'worst': np.min if display_higher_better else np.max,
            'mean': np.mean, 'median': np.median,
        }
        if display_agg not in reducers:
            raise ValueError(f"Unsupported display aggregation: {display_agg}")
        for (y_idx, x_idx), scores in cell_scores.items():
            matrix[y_idx, x_idx] = reducers[display_agg](scores)

        t1 = time.time()
        logger.debug(f"Data wrangling time (with aggregation): {t1 - t0:.4f} seconds")

        # Determine if higher is better for display/ranking metric
        display_higher_better = self._is_higher_better(display_metric)

        # Matrix is already in rank order from top(), no need to re-sort for 'value'
        # Only apply other sort methods if explicitly requested
        if sort_by and sort_by != 'value':
            # Use other sorting methods (borda, mean, etc.) on the matrix
            matrix, count_matrix, y_labels = self._sort_by_method(
                matrix, count_matrix, y_labels, x_labels,
                rank_partition, rank_higher_better, sort_by
            )

        # Note: top_k is already applied earlier when slicing all_top_preds
        # No need to apply it again here

        # Auto-compute figsize
        figsize = self._compute_figsize(len(x_labels), len(y_labels))

        # Normalize for colors
        normalize_per_row = is_dataset_grouped and (y_var == 'dataset_name')

        if column_scale:
            local_scale = False
            normalized_matrix = self.normalizer.normalize(
                matrix, display_higher_better, per_column=True
            )
        else:
            normalized_matrix = self.normalizer.normalize(
                matrix, display_higher_better, per_row=normalize_per_row
            )

        # Render
        fig = self._render_heatmap_aggregated(
            matrix, normalized_matrix, count_matrix,
            x_labels, y_labels, x_var, y_var,
            rank_metric, rank_partition, rank_agg,
            display_metric, display_partition, display_agg,
            figsize, normalize, show_counts, local_scale, display_higher_better,
            aggregate, column_scale, top_k, sort_by
        )

        t2 = time.time()
        logger.debug(f"Matplotlib render time: {t2 - t1:.4f} seconds")

        return fig

    def _render_heatmap_aggregated(
        self,
        matrix: np.ndarray,
        normalized_matrix: np.ndarray,
        count_matrix: np.ndarray,
        x_labels: list[str],
        y_labels: list[str],
        x_var: str,
        y_var: str,
        rank_metric: str,
        rank_partition: str,
        rank_agg: str,
        display_metric: str,
        display_partition: str,
        display_agg: str,
        figsize: tuple,
        normalize: bool,
        show_counts: bool,
        local_scale: bool,
        display_higher_better: bool,
        aggregate: str,
        column_scale: bool = False,
        top_k: int | None = None,
        sort_by: str | None = None
    ) -> Figure:
        """Render the heatmap figure with aggregation note."""
        fig, ax = plt.subplots(figsize=figsize)

        # Use normalized matrix for colors (always)
        masked_matrix = np.ma.masked_invalid(normalized_matrix)

        # Determine scaling mode
        is_bounded_0_1 = display_metric.lower() in [
            'accuracy', 'balanced_accuracy', 'precision', 'recall', 'f1',
            'specificity', 'auc', 'roc_auc', 'jaccard'
        ] or any(m in display_metric.lower() for m in ['accuracy', 'precision', 'recall', 'f1'])

        use_local_scale = local_scale or not is_bounded_0_1

        # When column_scale is enabled, use normalized matrix for coloring
        # with 0-1 scale (each column independently normalized)
        # ALWAYS use normalized_matrix for coloring - it maps best→1.0 (green), worst→0.0 (red)
        # But colorbar can show actual values (when normalize=False) or 0-1 (when normalize=True)
        if column_scale:
            display_data = np.ma.masked_invalid(normalized_matrix)
            if normalize:
                vmin = 0
                vmax = 1
                cbar_label = f'Normalized {display_metric.upper()}\n(per-column: green=best)'
            else:
                vmin = 0
                vmax = 1
                cbar_label = f'{display_metric.upper()}\n(per-column: green=best)'
        elif use_local_scale:
            display_data = np.ma.masked_invalid(normalized_matrix)
            if normalize:
                vmin = 0
                vmax = 1
                cbar_label = f'Normalized {display_metric.upper()}\n(green=best, red=worst)'
            else:
                vmin = 0
                vmax = 1
                cbar_label = f'{display_metric.upper()}\n(green=best, red=worst)'
        else:
            display_data = np.ma.masked_invalid(normalized_matrix)
            if normalize:
                vmin = 0
                vmax = 1
                cbar_label = f'Normalized {display_metric.upper()}\n(green=best, red=worst)'
            else:
                vmin = 0
                vmax = 1
                cbar_label = f'{display_metric.upper()}\n(green=best, red=worst)'

        # Use colormap directly - normalizer already handles direction inversion
        # (best values always map to 1.0, worst to 0.0)
        cmap_name = self.config.heatmap_colormap

        im = ax.imshow(
            display_data,
            cmap=cmap_name,
            aspect='auto',
            vmin=vmin,
            vmax=vmax
        )

        # Colorbar with actual or normalized ticks
        cbar = plt.colorbar(im, ax=ax, shrink=0.8)

        # If not normalizing, override colorbar ticks to show actual metric values
        if not normalize and not column_scale:
            # Map normalized 0-1 range to actual metric range
            actual_min = np.nanmin(matrix)
            actual_max = np.nanmax(matrix)
            if not np.isnan(actual_min) and not np.isnan(actual_max):
                # Create ticks at 0, 0.25, 0.5, 0.75, 1.0 normalized positions
                # For lower-is-better metrics: 0.0→max (worst/red), 1.0→min (best/green)
                # For higher-is-better metrics: 0.0→min (worst/red), 1.0→max (best/green)
                norm_ticks = [0.0, 0.25, 0.5, 0.75, 1.0]
                if display_higher_better:
                    # 0.0 → min (worst), 1.0 → max (best)
                    actual_ticks = [actual_min + (actual_max - actual_min) * t for t in norm_ticks]
                else:
                    # 0.0 → max (worst), 1.0 → min (best) - reversed!
                    actual_ticks = [actual_max - (actual_max - actual_min) * t for t in norm_ticks]
                cbar.set_ticks(norm_ticks)
                cbar.set_ticklabels([f'{v:.3g}' for v in actual_ticks])

        cbar.set_label(cbar_label, fontsize=self.config.label_fontsize)
        cbar.ax.tick_params(labelsize=self.config.tick_fontsize)

        # Adapt font size based on number of labels to avoid overlap
        n_y = len(y_labels)
        tick_fontsize = self.config.tick_fontsize
        if n_y > 30:
            tick_fontsize = max(5, tick_fontsize - 3)
        elif n_y > 20:
            tick_fontsize = max(6, tick_fontsize - 2)
        elif n_y > 15:
            tick_fontsize = max(7, tick_fontsize - 1)

        # Axis labels
        x_labels_display = [str(lbl)[:25] + '...' if len(str(lbl)) > 25 else str(lbl) for lbl in x_labels]
        y_labels_display = [str(lbl)[:25] + '...' if len(str(lbl)) > 25 else str(lbl) for lbl in y_labels]

        ax.set_xticks(range(len(x_labels)))
        ax.set_yticks(range(len(y_labels)))
        ax.set_xticklabels(x_labels_display, rotation=45, ha='right', fontsize=tick_fontsize)
        ax.set_yticklabels(y_labels_display, fontsize=tick_fontsize)
        ax.set_xlabel(x_var.replace('_', ' ').title(), fontsize=self.config.label_fontsize)
        ax.set_ylabel(y_var.replace('_', ' ').title(), fontsize=self.config.label_fontsize)

        # Build title using helper method
        title, title_fontsize = self._build_heatmap_title(
            display_agg=display_agg,
            display_metric=display_metric,
            display_partition=display_partition,
            rank_agg=rank_agg,
            rank_metric=rank_metric,
            rank_partition=rank_partition,
            column_scale=column_scale,
            top_k=top_k,
            sort_by=sort_by,
            aggregate=aggregate
        )
        ax.set_title(title, fontsize=title_fontsize, pad=10)

        # Cell annotations
        display_matrix = normalized_matrix if normalize else matrix
        self.annotator.add_heatmap_annotations(
            ax, display_matrix, normalized_matrix, count_matrix,
            x_labels, y_labels, show_counts
        )

        plt.tight_layout()
        return fig
