# Visualization

```{toctree}
:maxdepth: 2

in_pipeline_charts
prediction_charts
shap
```

```python
import nirs4all
from nirs4all.visualization import chart

result = nirs4all.run(pipeline, dataset="data/")

chart("top_models", result, k=5).save("top_models.svg")
chart("observed_predicted", result).save("best_model.png")
chart("score_distribution", result).figure()                     # a figure of matplotlib
```

| Chart | Call |
| --- | --- |
| Observed and predicted values, with the residuals | `chart("observed_predicted", result)`, `chart("residuals", result)` |
| The best models | `chart("top_models", result)` |
| Confusion matrix | `chart("confusion_matrix", result)` |
| Scores of all models | `chart("score_distribution", result)`, `chart("score_heatmap", result)` |
| Spectra, folds and targets of a dataset | {doc}`in_pipeline_charts` |
| Which wavelengths a model uses | {doc}`shap` |

## See Also

- {doc}`prediction_charts` - The options of each chart
- {doc}`/examples/index` - Runnable examples
