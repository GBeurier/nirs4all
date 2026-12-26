"""
Unit tests for PredictionAnalyzer.

Tests cover:
- Constructor initialization and parameter handling
- Cache management (clear_cache, get_cache_stats)
- Resolve helpers (_resolve_aggregate, _resolve_aggregate_method, _resolve_aggregate_exclude_outliers)
- Plot methods dispatch to correct chart classes (top_k, histogram, heatmap, candlestick, confusion_matrix)
- get_cached_predictions caching behavior
"""

from unittest.mock import MagicMock, Mock, call, patch

import numpy as np
import pytest

from nirs4all.data.predictions import Predictions
from nirs4all.visualization.charts import ChartConfig
from nirs4all.visualization.predictions import PredictionAnalyzer

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_predictions():
    """Basic mock Predictions object."""
    preds = Mock(spec=Predictions)
    preds.num_predictions = 5
    preds.get_datasets.return_value = ["dataset_a"]
    preds.get_unique_values.return_value = ["regression"]
    preds.top.return_value = []
    preds.repetition_column = None
    return preds

@pytest.fixture
def analyzer(mock_predictions):
    """Default PredictionAnalyzer with no default_aggregate."""
    return PredictionAnalyzer(mock_predictions)

@pytest.fixture
def analyzer_with_default(mock_predictions):
    """PredictionAnalyzer with default_aggregate='sample_id'."""
    return PredictionAnalyzer(mock_predictions, default_aggregate="sample_id")

# ---------------------------------------------------------------------------
# TestPredictionAnalyzerInit
# ---------------------------------------------------------------------------

class TestPredictionAnalyzerInit:
    """Test PredictionAnalyzer initialization."""

    def test_default_aggregate_none_by_default(self, mock_predictions):
        """Test that default_aggregate is None when not specified."""
        analyzer = PredictionAnalyzer(mock_predictions)
        assert analyzer.default_aggregate is None

    def test_default_aggregate_is_not_inferred_from_predictions_repetition(self, mock_predictions):
        """Plots should stay raw unless aggregation is requested explicitly."""
        mock_predictions.repetition_column = "sample_id"
        analyzer = PredictionAnalyzer(mock_predictions)
        assert analyzer.default_aggregate is None

    def test_default_aggregate_set(self, mock_predictions):
        """Test setting default_aggregate via constructor."""
        analyzer = PredictionAnalyzer(mock_predictions, default_aggregate="sample_id")
        assert analyzer.default_aggregate == "sample_id"

    def test_explicit_default_aggregate_ignores_repetition_context(self, mock_predictions):
        """Test that explicit constructor argument wins over repetition context."""
        mock_predictions.repetition_column = "sample_id"
        analyzer = PredictionAnalyzer(mock_predictions, default_aggregate="lot_id")
        assert analyzer.default_aggregate == "lot_id"

    def test_default_aggregate_method_none(self, mock_predictions):
        """Test that default_aggregate_method is None by default."""
        analyzer = PredictionAnalyzer(mock_predictions)
        assert analyzer.default_aggregate_method is None

    def test_default_aggregate_method_set(self, mock_predictions):
        """Test setting default_aggregate_method."""
        analyzer = PredictionAnalyzer(mock_predictions, default_aggregate_method="median")
        assert analyzer.default_aggregate_method == "median"

    def test_default_aggregate_exclude_outliers_false(self, mock_predictions):
        """Test that default_aggregate_exclude_outliers is False by default."""
        analyzer = PredictionAnalyzer(mock_predictions)
        assert analyzer.default_aggregate_exclude_outliers is False

    def test_default_aggregate_exclude_outliers_set(self, mock_predictions):
        """Test setting default_aggregate_exclude_outliers."""
        analyzer = PredictionAnalyzer(mock_predictions, default_aggregate_exclude_outliers=True)
        assert analyzer.default_aggregate_exclude_outliers is True

    def test_predictions_stored(self, mock_predictions):
        """Test that predictions object is stored."""
        analyzer = PredictionAnalyzer(mock_predictions)
        assert analyzer.predictions is mock_predictions

    def test_default_config_created(self, mock_predictions):
        """Test that a default ChartConfig is created when none provided."""
        analyzer = PredictionAnalyzer(mock_predictions)
        assert isinstance(analyzer.config, ChartConfig)

    def test_custom_config_stored(self, mock_predictions):
        """Test that a custom ChartConfig is stored."""
        config = ChartConfig()
        analyzer = PredictionAnalyzer(mock_predictions, config=config)
        assert analyzer.config is config

    def test_dataset_name_override(self, mock_predictions):
        """Test dataset_name_override is stored."""
        analyzer = PredictionAnalyzer(mock_predictions, dataset_name_override="my_dataset")
        assert analyzer.dataset_name_override == "my_dataset"

    def test_output_dir_default(self, mock_predictions):
        """Test that output_dir is disabled by default."""
        analyzer = PredictionAnalyzer(mock_predictions)
        assert analyzer.output_dir is None
        assert analyzer.save is False

    def test_output_dir_default_when_save_enabled(self, mock_predictions):
        """Test that save=True enables the default figures directory."""
        analyzer = PredictionAnalyzer(mock_predictions, save=True)
        assert analyzer.output_dir is not None
        assert isinstance(analyzer.output_dir, str)
        assert analyzer.save is True

    def test_output_dir_custom(self, mock_predictions):
        """Test setting a custom output_dir."""
        analyzer = PredictionAnalyzer(mock_predictions, output_dir="/tmp/my_figs")
        assert analyzer.output_dir == "/tmp/my_figs"
        assert analyzer.save is True

    def test_save_figure_is_noop_when_saving_disabled(self, mock_predictions):
        """Test that _save_figure does nothing when saving is disabled."""
        analyzer = PredictionAnalyzer(mock_predictions)
        fig = Mock()

        analyzer._save_figure(fig, "top_k")

        fig.savefig.assert_not_called()

    def test_save_figure_writes_when_output_dir_is_configured(self, mock_predictions, tmp_path):
        """Test that _save_figure writes when chart saving is enabled."""
        analyzer = PredictionAnalyzer(mock_predictions, output_dir=str(tmp_path))
        fig = Mock()

        analyzer._save_figure(fig, "top_k")

        fig.savefig.assert_called_once()

# ---------------------------------------------------------------------------
# TestResolveAggregate
# ---------------------------------------------------------------------------

class TestResolveAggregate:
    """Test _resolve_aggregate helper method."""

    def test_returns_default_when_none_given(self, mock_predictions):
        """Test that _resolve_aggregate returns default when None is given."""
        analyzer = PredictionAnalyzer(mock_predictions, default_aggregate="sample_id")
        assert analyzer._resolve_aggregate(None) == "sample_id"

    def test_returns_explicit_value_over_default(self, mock_predictions):
        """Test that explicit value overrides default."""
        analyzer = PredictionAnalyzer(mock_predictions, default_aggregate="sample_id")
        assert analyzer._resolve_aggregate("batch_id") == "batch_id"

    def test_empty_string_disables_aggregation(self, mock_predictions):
        """Test that empty string disables aggregation even with default set."""
        analyzer = PredictionAnalyzer(mock_predictions, default_aggregate="sample_id")
        assert analyzer._resolve_aggregate("") is None

    def test_none_when_no_default(self, mock_predictions):
        """Test returns None when no default is set and None is given."""
        analyzer = PredictionAnalyzer(mock_predictions)
        assert analyzer._resolve_aggregate(None) is None

    def test_explicit_none_uses_default(self, mock_predictions):
        """Test that explicitly passing None uses default."""
        analyzer = PredictionAnalyzer(mock_predictions, default_aggregate="ID")
        assert analyzer._resolve_aggregate(None) == "ID"

    def test_true_uses_repetition_column_when_available(self, mock_predictions):
        """Test that aggregate=True resolves to the repetition column."""
        mock_predictions.repetition_column = "sample_id"
        analyzer = PredictionAnalyzer(mock_predictions)
        assert analyzer._resolve_aggregate(True) == "sample_id"

    def test_true_returns_none_without_repetition_column(self, mock_predictions):
        """Test that aggregate=True becomes raw when no repetition column exists."""
        analyzer = PredictionAnalyzer(mock_predictions)
        assert analyzer._resolve_aggregate(True) is None

    def test_false_disables_default_aggregation(self, mock_predictions):
        """Test that explicit False disables aggregation even with a default set."""
        analyzer = PredictionAnalyzer(mock_predictions, default_aggregate="sample_id")
        assert analyzer._resolve_aggregate(False) is None

# ---------------------------------------------------------------------------
# TestCacheManagement
# ---------------------------------------------------------------------------

class TestCacheManagement:
    """Test cache management methods."""

    def test_get_cache_stats_returns_dict(self, analyzer):
        """Test that get_cache_stats returns a dictionary."""
        stats = analyzer.get_cache_stats()
        assert isinstance(stats, dict)
        assert "analyzer_cache" in stats

    def test_clear_cache_works(self, analyzer):
        """Test that clear_cache does not raise."""
        analyzer.clear_cache()  # Should not raise

    def test_clear_cache_calls_predictions_clear(self, mock_predictions):
        """Test that clear_cache calls predictions.clear_caches if available."""
        mock_predictions.clear_caches = Mock()
        analyzer = PredictionAnalyzer(mock_predictions)
        analyzer.clear_cache()
        mock_predictions.clear_caches.assert_called_once()

    def test_clear_cache_handles_no_clear_caches_on_predictions(self, mock_predictions):
        """Test that clear_cache works even if predictions has no clear_caches."""
        # Remove clear_caches from mock_predictions spec
        if hasattr(mock_predictions, 'clear_caches'):
            del mock_predictions.clear_caches
        analyzer = PredictionAnalyzer(mock_predictions)
        analyzer.clear_cache()  # Should not raise

# ---------------------------------------------------------------------------
# TestPlotCandlestick
# ---------------------------------------------------------------------------

class TestPlotCandlestick:
    """Test plot_candlestick method dispatches to CandlestickChart."""

    @patch("nirs4all.visualization.predictions.CandlestickChart")
    def test_plot_candlestick_calls_chart(self, mock_chart_class, mock_predictions):
        """Test that plot_candlestick creates and renders CandlestickChart."""
        mock_chart = Mock()
        mock_figure = Mock()
        mock_chart.render.return_value = mock_figure
        mock_chart_class.return_value = mock_chart

        analyzer = PredictionAnalyzer(mock_predictions)
        result = analyzer.plot_candlestick("model_name")

        mock_chart.render.assert_called_once()
        assert result is mock_figure

    @patch("nirs4all.visualization.predictions.CandlestickChart")
    def test_plot_candlestick_uses_default_aggregate(self, mock_chart_class, mock_predictions):
        """Test that plot_candlestick uses default_aggregate."""
        mock_chart = Mock()
        mock_chart.render.return_value = Mock()
        mock_chart_class.return_value = mock_chart

        analyzer = PredictionAnalyzer(mock_predictions, default_aggregate="sample_id")
        analyzer.plot_candlestick("model_name")

        call_kwargs = mock_chart.render.call_args[1]
        assert call_kwargs.get("aggregate") == "sample_id"

# ---------------------------------------------------------------------------
# TestGetCachedPredictions
# ---------------------------------------------------------------------------

class TestGetCachedPredictions:
    """Test get_cached_predictions caching behavior."""

    def test_first_call_queries_predictions(self, mock_predictions):
        """Test that the first call fetches from predictions."""
        mock_predictions.top.return_value = []

        analyzer = PredictionAnalyzer(mock_predictions)
        analyzer.get_cached_predictions(n=5, rank_metric="rmse")

        mock_predictions.top.assert_called_once()

    def test_second_call_uses_cache(self, mock_predictions):
        """Test that the second call with same params uses cache."""
        mock_predictions.top.return_value = []

        analyzer = PredictionAnalyzer(mock_predictions)
        analyzer.get_cached_predictions(n=5, rank_metric="rmse")
        analyzer.get_cached_predictions(n=5, rank_metric="rmse")

        # top() should only be called once (second call hits cache)
        assert mock_predictions.top.call_count == 1

    def test_different_params_different_cache_entries(self, mock_predictions):
        """Test that different params create different cache entries."""
        mock_predictions.top.return_value = []

        analyzer = PredictionAnalyzer(mock_predictions)
        analyzer.get_cached_predictions(n=5, rank_metric="rmse")
        analyzer.get_cached_predictions(n=5, rank_metric="r2")

        # top() should be called twice (different rank_metrics)
        assert mock_predictions.top.call_count == 2

    def test_clear_cache_invalidates_predictions(self, mock_predictions):
        """Test that clear_cache forces re-fetch on next call."""
        mock_predictions.top.return_value = []

        analyzer = PredictionAnalyzer(mock_predictions)
        analyzer.get_cached_predictions(n=5, rank_metric="rmse")
        analyzer.clear_cache()
        analyzer.get_cached_predictions(n=5, rank_metric="rmse")

        # top() should be called twice after cache clear
        assert mock_predictions.top.call_count == 2

    def test_uses_default_aggregate_method(self, mock_predictions):
        """Test that get_cached_predictions uses default_aggregate_method."""
        mock_predictions.top.return_value = []

        analyzer = PredictionAnalyzer(mock_predictions, default_aggregate_method="median")
        analyzer.get_cached_predictions(n=5, rank_metric="rmse")

        call_kwargs = mock_predictions.top.call_args[1]
        assert call_kwargs.get("repetition_method") == "median"

    def test_explicit_aggregate_method_overrides_default(self, mock_predictions):
        """Test that explicit aggregate_method overrides default."""
        mock_predictions.top.return_value = []

        analyzer = PredictionAnalyzer(mock_predictions, default_aggregate_method="median")
        analyzer.get_cached_predictions(n=5, rank_metric="rmse", aggregate_method="mean")

        call_kwargs = mock_predictions.top.call_args[1]
        assert call_kwargs.get("repetition_method") == "mean"

    def test_aggregate_is_forwarded_as_by_repetition(self, mock_predictions):
        """Visualization aggregation must use the Predictions by_repetition API."""
        mock_predictions.top.return_value = []

        analyzer = PredictionAnalyzer(mock_predictions)
        analyzer.get_cached_predictions(n=5, rank_metric="rmse", aggregate="sample_id")

        call_kwargs = mock_predictions.top.call_args[1]
        assert call_kwargs.get("by_repetition") == "sample_id"

    def test_true_aggregate_resolves_to_repetition_column(self, mock_predictions):
        """aggregate=True should use the dataset repetition column."""
        mock_predictions.top.return_value = []
        mock_predictions.repetition_column = "sample_id"

        analyzer = PredictionAnalyzer(mock_predictions)
        analyzer.get_cached_predictions(n=5, rank_metric="rmse", aggregate=True)

        call_kwargs = mock_predictions.top.call_args[1]
        assert call_kwargs.get("by_repetition") == "sample_id"

    def test_true_aggregate_without_repetition_column_disables_aggregation(self, mock_predictions):
        """aggregate=True should fall back to raw predictions when no repetition column exists."""
        mock_predictions.top.return_value = []

        analyzer = PredictionAnalyzer(mock_predictions)
        analyzer.get_cached_predictions(n=5, rank_metric="rmse", aggregate=True)

        call_kwargs = mock_predictions.top.call_args[1]
        assert call_kwargs.get("by_repetition") is None

    def test_grouped_queries_do_not_overfetch(self, mock_predictions):
        """Grouped queries must use exact n because n means per-group."""
        mock_predictions.top.return_value = []

        analyzer = PredictionAnalyzer(mock_predictions)
        analyzer.get_cached_predictions(n=1, rank_metric="rmse", group_by=["model_name"])

        call_kwargs = mock_predictions.top.call_args[1]
        assert call_kwargs.get("n") == 1

    def test_grouped_queries_use_n_in_cache_key(self, mock_predictions):
        """Different grouped n values must not share the same cache entry."""
        mock_predictions.top.return_value = []

        analyzer = PredictionAnalyzer(mock_predictions)
        analyzer.get_cached_predictions(n=1, rank_metric="rmse", group_by=["model_name"])
        analyzer.get_cached_predictions(n=2, rank_metric="rmse", group_by=["model_name"])

        assert mock_predictions.top.call_count == 2
