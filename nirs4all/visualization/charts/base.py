"""
BaseChart - Abstract base class for all prediction visualization charts.
"""
import contextlib
import re
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Optional, Union

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from nirs4all.core.metrics import abbreviate_metric
from nirs4all.visualization.charts.config import ChartConfig

if TYPE_CHECKING:
    from nirs4all.visualization.predictions import PredictionAnalyzer

class BaseChart(ABC):
    """Abstract base class for all prediction visualization charts.

    Provides common interface and shared functionality for chart implementations.
    Each chart type should inherit from this class and implement required methods.

    Charts can be initialized in two modes:
    1. With predictions only (legacy): Direct access to Predictions object
    2. With analyzer (recommended): Access through PredictionAnalyzer with caching

    When an analyzer is provided, charts use analyzer.get_cached_predictions()
    to benefit from caching of expensive aggregation operations.

    Designed to be operator-ready for future integration with the controller/operator
    pattern.

    Attributes:
        predictions: Predictions object containing prediction data.
        analyzer: Optional PredictionAnalyzer for cached data access.
        dataset_name_override: Optional dataset name override for display.
        config: ChartConfig instance for customization.
    """

    def __init__(
        self,
        predictions,
        dataset_name_override: str | None = None,
        config: ChartConfig | dict[str, Any] | None = None,
        analyzer: Optional['PredictionAnalyzer'] = None
    ):
        """Initialize chart with predictions object.

        Args:
            predictions: Predictions object instance.
            dataset_name_override: Optional dataset name override.
            config: Optional ChartConfig or dict for customization.
                   If a dict is provided, it will be used to create a ChartConfig.
            analyzer: Optional PredictionAnalyzer for cached data access.
                     When provided, charts use analyzer.get_cached_predictions()
                     instead of direct predictions.top() calls.
        """
        self.predictions = predictions
        self.analyzer = analyzer
        self.dataset_name_override = dataset_name_override
        # Handle dict config - convert to ChartConfig
        if isinstance(config, dict):
            self.config = ChartConfig(**config)
        else:
            self.config = config or ChartConfig()

    @abstractmethod
    def render(self, *args: Any, **kwargs: Any) -> Any:
        """Render the chart and return matplotlib Figure.

        This method must be implemented by all chart subclasses.

        Args:
            *args: Chart-specific positional parameters.
            **kwargs: Chart-specific rendering parameters.

        Returns:
            matplotlib Figure object (or list of Figures).

        Raises:
            NotImplementedError: If not implemented by subclass.
        """
        pass

    @abstractmethod
    def validate_inputs(self, *args: Any, **kwargs: Any) -> None:
        """Validate input parameters for the chart.

        This method should be called before rendering to ensure
        all required parameters are present and valid.

        Args:
            *args: Chart-specific positional parameters.
            **kwargs: Chart-specific parameters to validate.

        Raises:
            ValueError: If validation fails.
        """
        pass

    def _create_empty_figure(self, figsize, message: str) -> Figure:
        """Create empty figure with message.

        Args:
            figsize: Figure size tuple.
            message: Message to display.

        Returns:
            matplotlib Figure object.
        """
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, message, ha='center', va='center', fontsize=14)
        ax.set_title('No Data Available')
        ax.axis('off')
        return fig

    @staticmethod
    def _natural_sort_key(text: str):
        """Generate natural sorting key for strings with numbers.

        E.g., 'PLSRegression_10_cp' will sort after 'PLSRegression_2_cp'.

        Args:
            text: Input string to generate key for.

        Returns:
            List of alternating strings and integers for sorting.
        """
        def convert(part):
            return int(part) if part.isdigit() else part.lower()
        return [convert(c) for c in re.split(r'(\d+)', str(text))]

    def _get_default_metric(self, task_type_filter: str | None = None) -> str:
        """Get default metric based on task type from predictions.

        Uses task_type already stored in predictions - does NOT recompute.

        When predictions contain mixed task types and no *task_type_filter*
        is supplied, defaults to ``'rmse'`` (regression).  Use
        *task_type_filter* to request the metric for a specific task type.

        Args:
            task_type_filter: Restrict to this task type when choosing the
                default metric (e.g. ``"classification"``, ``"regression"``).

        Returns:
            ``'balanced_accuracy'`` for classification, ``'rmse'`` for regression.
        """
        if task_type_filter is not None:
            if "classification" in task_type_filter.lower() or task_type_filter.lower() in ("clf", "binary", "multiclass"):
                return 'balanced_accuracy'
            return 'rmse'

        if self.predictions.num_predictions > 0:
            try:
                task_types = self.predictions.get_unique_values('task_type')
                has_clf = any(t and 'classification' in str(t).lower() for t in task_types)
                has_reg = any(t and str(t).lower() == 'regression' for t in task_types)
                if has_clf and not has_reg:
                    return 'balanced_accuracy'
                # Mixed or regression-only -> regression default
            except Exception:
                pass
        return 'rmse'

    def _get_unique_task_types(self) -> list[str]:
        """Return the distinct task types present in the predictions buffer."""
        try:
            return [str(t) for t in self.predictions.get_unique_values('task_type') if t]
        except Exception:
            return []

    def _normalize_aggregate(self, aggregate: bool | str | None) -> str | None:
        """Normalize chart aggregate input to an explicit column name."""
        if aggregate in (None, False, ""):
            return None

        if aggregate is True:
            repetition_column = getattr(self.predictions, "repetition_column", None)
            if callable(repetition_column):
                with contextlib.suppress(Exception):
                    repetition_column = repetition_column()
            if isinstance(repetition_column, str) and repetition_column:
                return repetition_column
            return None

        return str(aggregate)

    def _get_score(self, partition_data: dict[str, Any], metric: str) -> float | None:
        """Get score from partition data, computing it if necessary.

        Args:
            partition_data: Dictionary containing partition data (metrics, y_true, y_pred).
            metric: Metric name to retrieve.

        Returns:
            Score value or None if not found/computable.
        """
        if not partition_data:
            return None

        # 1. Try direct access
        if metric in partition_data:
            val = partition_data[metric]
            if isinstance(val, dict):
                return None
            return float(val)

        # 2. Compute from y_true/y_pred
        y_true = partition_data.get('y_true')
        y_pred = partition_data.get('y_pred')

        if y_true is not None and y_pred is not None:
            try:
                from nirs4all.core import metrics as evaluator
                result = evaluator.eval(y_true, y_pred, metric)
                return float(result) if isinstance(result, (int, float)) else None
            except Exception:
                pass

        return None

    def _get_ranked_predictions(
        self,
        n: int,
        rank_metric: str,
        rank_partition: str = 'val',
        score_scope: str = 'cv',
        display_partition: str = 'test',
        display_metrics: list[str] | None = None,
        aggregate: bool | str | None = None,
        aggregate_method: str | None = None,
        aggregate_exclude_outliers: bool | None = None,
        group_by: str | list[str] | None = None,
        aggregate_partitions: bool = True,
        task_type: str | None = None,
        **filters
    ):
        """
        Get ranked predictions using a common interface for all charts.

        This method provides a unified way to retrieve ranked predictions
        with consistent behavior across all chart types. When an analyzer
        is available, it uses the analyzer's caching layer to avoid
        redundant computations.

        The ranking flow follows this order:
        1. FILTER: Apply user-provided filters (dataset_name, model_name, etc.)
        2. SELECT PARTITION: Filter to rank_partition for ranking scores
        3. AGGREGATE (optional): If aggregate is set, aggregate by metadata column
        4. SORT: Sort globally by rank_score
        5. GROUP (optional): If group_by is set, keep first (best) per group
        6. LIMIT: Take top n results
        7. FETCH DISPLAY: Get data from display_partition for results

        Args:
            n: Number of top predictions to return.
            rank_metric: Metric to rank by (e.g., 'rmse', 'balanced_accuracy').
            rank_partition: Partition to rank on (default: 'val').
            score_scope: Defaults to ``"cv"`` for the requested partition and
                metric. Explicit ``"refit"`` preserves the artifact's saved
                selection metric and score, unless ``rank_partition`` is
                ``"train"`` or ``"test"``.
            display_partition: Partition to display results from (default: 'test').
            display_metrics: List of metrics to compute for display.
            aggregate: Aggregation mode for the query.
                ``None`` disables aggregation, ``True`` uses the dataset
                repetition column, and strings select an explicit grouping key.
            aggregate_method: Aggregation method (``"mean"``, ``"median"``,
                or ``"vote"``).
            aggregate_exclude_outliers: Whether grouped aggregation excludes
                outliers before reducing each group.
            group_by: Group predictions and keep only the best per group.
                     Can be a single column name (str) or list of columns.
                     Examples: 'model_name', ['model_name', 'preprocessings']
            aggregate_partitions: If True, include all partition data (default: True).
            **filters: Additional filter criteria (dataset_name, config_name, etc.)

        Returns:
            PredictionResultsList containing ranked predictions.

        Notes:
            - When analyzer is provided, uses cached data access for performance
            - Charts that need one result per model should use
              group_by=['model_name'] with n=1, then slice the ranked list
              to the desired total count.
            - Charts that show distributions should NOT use group_by (or set it to None)
            - The global sort order is always preserved - group_by takes first per group

        Examples:
            >>> # TopK/ConfusionMatrix: one best per model
            >>> preds = self._get_ranked_predictions(
            ...     n=1, rank_metric='rmse', group_by=['model_name']
            ... )[:5]
            >>>
            >>> # Histogram/Candlestick: all predictions for distribution
            >>> preds = self._get_ranked_predictions(
            ...     n=10000, rank_metric='rmse', group_by=None
            ... )
            >>>
            >>> # Heatmap: one best per (model_name, config_name) cell
            >>> preds = self._get_ranked_predictions(
            ...     n=10000, rank_metric='rmse',
            ...     group_by=['model_name', 'preprocessings']
            ... )
        """
        # Inject task_type into filters for the analyzer/top() paths
        if task_type is not None:
            filters["task_type"] = task_type

        # Use analyzer's cached method if available
        if self.analyzer is not None:
            return self.analyzer.get_cached_predictions(
                n=n,
                rank_metric=rank_metric,
                rank_partition=rank_partition,
                score_scope=score_scope,
                display_partition=display_partition,
                display_metrics=display_metrics,
                aggregate=aggregate,
                aggregate_method=aggregate_method,
                aggregate_exclude_outliers=aggregate_exclude_outliers,
                group_by=group_by,
                aggregate_partitions=aggregate_partitions,
                **filters
            )

        # Fallback to direct predictions.top() (legacy path)
        # Determine ascending order based on metric type
        ascending = not self._is_higher_better(rank_metric)

        # Prepare display_metrics if not provided
        if display_metrics is None:
            display_metrics = [rank_metric]
        elif rank_metric not in display_metrics:
            display_metrics = [rank_metric] + list(display_metrics)

        return self.predictions.top(
            n=n,
            rank_metric=rank_metric,
            rank_partition=rank_partition,
            score_scope=score_scope,
            display_partition=display_partition,
            display_metrics=display_metrics,
            ascending=ascending,
            aggregate_partitions=aggregate_partitions,
            by_repetition=aggregate,
            repetition_method=aggregate_method,
            repetition_exclude_outliers=bool(aggregate_exclude_outliers),
            group_by=group_by,
            **filters
        )

    @staticmethod
    def _filter_score_scope(df, score_scope: str):
        """Apply the public CV/refit population contract to vectorized charts."""
        import polars as pl

        if df.height == 0:
            return df
        scope = {'final': 'refit', 'cv': 'folds', 'auto': 'all', 'mix': 'all'}.get(score_scope, score_scope)
        fold = pl.col('fold_id').cast(pl.String).fill_null('')
        df = df.filter(~fold.str.ends_with('_agg'))
        if scope == 'refit':
            return df.filter(fold == 'final')
        if scope == 'folds':
            df = df.filter(~fold.is_in(['final', 'avg', 'w_avg']))
            if 'refit_context' in df.columns:
                df = df.filter(pl.col('refit_context').is_null())
        return df

    @staticmethod
    def _is_higher_better(metric: str) -> bool:
        """Check if metric is higher-is-better."""
        from nirs4all.core.metrics import is_higher_better
        return is_higher_better(metric)
