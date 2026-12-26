# Visualization

This section covers visualization tools for analysis and interpretation.

```{toctree}
:maxdepth: 2

in_pipeline_charts
prediction_charts
pipeline_diagram
shap
```

## Overview

NIRS4ALL provides comprehensive visualization tools for analyzing predictions, understanding model behavior, and interpreting results.

::::{grid} 2
:gutter: 3

:::{grid-item-card} � In-Pipeline Charts
:link: in_pipeline_charts
:link-type: doc

Visualize spectra, folds, targets, augmentation, and exclusions during pipeline execution.

+++
{bdg-info}`Pipeline`
:::

:::{grid-item-card} 📊 Prediction Charts
:link: prediction_charts
:link-type: doc

Visualize predictions, residuals, and model performance.

+++
{bdg-primary}`Analysis`
:::

:::{grid-item-card} 🔀 Pipeline Diagram
:link: pipeline_diagram
:link-type: doc

Visualize pipeline structure as interactive diagrams.

+++
{bdg-warning}`Structure`
:::

:::{grid-item-card} 🔍 SHAP Analysis
:link: shap
:link-type: doc

Explain model predictions with SHAP values.

+++
{bdg-success}`Explainability`
:::

::::

## Quick Example

```python
import nirs4all
from nirs4all.visualization import PredictionAnalyzer, chart

result = nirs4all.run(pipeline, dataset="data/")

chart("top_models", result, k=5).save("top_models.svg")          # The best models
chart("score_distribution", result).save("scores.png")           # The scores
PredictionAnalyzer(result.predictions).plot_candlestick("model_name")  # Score ranges
```

## Available Charts

| Chart | Call | Use Case |
|------------|--------|----------|
| **Best models** | `chart("top_models", result)` | Compare best models |
| **Confusion matrix** | `chart("confusion_matrix", result)` | Classification accuracy |
| **Score distribution** | `chart("score_distribution", result)` | Score distribution |
| **Heatmap** | `chart("score_heatmap", result)` | Performance across factors |
| **Candlestick** | `PredictionAnalyzer.plot_candlestick` | Score ranges per group |

## See Also

- {doc}`/examples/index` - Example visualizations
- {doc}`/reference/operator_catalog` - Chart operators in pipelines
