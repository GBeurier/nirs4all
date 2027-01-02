# Results and Predictions

A run gives one object, the results. It holds the models, and each model holds its scores, its predictions and its settings.

```
result                 the answer of nirs4all.run
  result.models        all the models, to filter, sort and compare
    model              one model: its steps, its scores, what it predicts
      predictions      measured and predicted values, by the names of the samples
```

## First steps

```python
import nirs4all
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler

result = nirs4all.run([MinMaxScaler(), KFold(5), PLSRegression(10)], "sample_data/regression.yaml", random_state=1)

print(result.text())                       # what to read first
result.best.score("cv.rmse")               # the error of the cross-validation, which chose the model
result.best.score("test.rmse")             # the error on the test samples

result.best.export("best_model.n4a")       # one file with the model
prediction = nirs4all.predict("best_model.n4a", X_new)
print(prediction.predicted)
```

## Pages

```{toctree}
:maxdepth: 1

understanding_predictions
analyzing_results
compare_models
custom_metrics
making_predictions
exporting_models
saving_results
```

| Page | What you learn |
| --- | --- |
| {doc}`understanding_predictions` | The words: partition, fold, refit, score, and which predictions a run keeps |
| {doc}`analyzing_results` | Read the scores and the table of models, choose a model, look at its errors |
| {doc}`compare_models` | Say how much better a model is, with its uncertainty |
| {doc}`custom_metrics` | Score and choose the models by your own measure |
| {doc}`making_predictions` | Predict new samples |
| {doc}`exporting_models` | Write a model to a file, and decide what this file holds |
| {doc}`saving_results` | Keep the results, open them later, add those of another program |

## See Also

- {doc}`/reference/predictions_api` - Every field and method
- {doc}`/user_guide/scoring_and_refit` - How the scores are computed
- {doc}`/migration/from_1_11` - The former names and the new ones
