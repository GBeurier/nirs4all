# Visualization

```{toctree}
:maxdepth: 2

in_pipeline_charts
prediction_charts
shap
```

```python
import nirs4all

result = nirs4all.run(pipeline, dataset="data/")

result.models.chart("top_models", n=5, file="top_models.svg")
result.best.chart("measured_predicted", file="best_model.png")
result.models.chart("score_distribution").figure()                 # a figure of matplotlib
```

| Chart | Call |
| --- | --- |
| Measured and predicted values, and the residuals | `result.best.chart("measured_predicted")`, `result.best.chart("residuals")` |
| The best models | `result.models.chart("top_models")` |
| Confusion matrix | `result.best.chart("confusion_matrix")` |
| Scores of all the models | `result.models.chart("score_distribution")`, `result.models.chart("score_heatmap")` |
| Spectra, folds and targets of a dataset | {doc}`in_pipeline_charts` |
| Which wavelengths a model uses | {doc}`shap` |

## See Also

- {doc}`prediction_charts` - The options of each chart
- {doc}`/examples/index` - Runnable examples
