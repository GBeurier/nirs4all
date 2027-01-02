# Your Own Metric

nirs4all has the usual scores: see {doc}`/reference/metrics`. When your question needs another one, write it as a function. It
receives the measured values, then the predicted values, and gives one number.

```python
import numpy as np

import nirs4all
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold


def relative_error(measured, predicted):
    """The mean error in percent of the measured value."""
    return 100 * np.mean(np.abs(predicted - measured) / np.abs(measured))
```

## Score a model with it

```python
result = nirs4all.run([KFold(3), PLSRegression(5)], "sample_data/regression.yaml", random_state=1)

result.best.score(relative_error, "cv")                        # the cross-validation
result.best.score(relative_error, "test")                      # the test samples
result.best.predictions("test").score(relative_error)          # any selection of predictions
```

## Choose the models with it

Give it as `metric`, with its direction: `"minimize"` for an error, `"maximize"` for a quality.

```python
pipeline = [KFold(3), {"model": PLSRegression(), "_grid_": {"n_components": [2, 4, 6]}}]
result = nirs4all.run(
    pipeline, "sample_data/regression.yaml", random_state=1,
    selection={"metric": relative_error, "direction": "minimize"},
)
result.best.score("cv.relative_error")                         # the score has the name of the function
result.models.sort("cv.relative_error").table()
```

`refit` takes it too, when you want the final models of two criteria:

```python
result = nirs4all.run(
    pipeline, "sample_data/regression.yaml", random_state=1,
    refit=[{"top_k": 1}, {"top_k": 1, "metric": relative_error, "direction": "minimize"}],
)
result.models.filter(refitted=True).table(columns=["name", "params.n_components", "selected_by", "cv.rmse"])
```

And a search of parameters:

```python
search = [KFold(3), {
    "model": PLSRegression(),
    "finetune_params": {
        "n_trials": 10,
        "metric": relative_error,
        "direction": "minimize",
        "model_params": {"n_components": ("int", 1, 10)},
    },
}]
nirs4all.run(search, "sample_data/regression.yaml", random_state=1).searches
```

nirs4all calls your function on validation rows only. It never sees the test rows when it chooses.

## A metric with settings

Write an object with a method `score`:

```python
class ShareWithin:
    """The share of the samples whose error is below a limit."""

    def __init__(self, limit=1.0):
        self.limit = limit

    def score(self, measured, predicted):
        return np.mean(np.abs(predicted - measured) <= self.limit)


result = nirs4all.run(
    pipeline, "sample_data/regression.yaml", random_state=1,
    selection={"metric": ShareWithin(limit=0.5), "direction": "maximize"},
)
result.best.score(ShareWithin(limit=0.2), "test")
```

These work too:

| Metric | Example |
| --- | --- |
| A scorer of scikit-learn that reads `predict` | `make_scorer(fbeta_score, beta=2, average="macro")` |
| A metric of PyTorch or `torchmetrics` | `torch.nn.HuberLoss()` |
| A metric of Keras | `keras.metrics.LogCoshError()` |

## What your function receives

- For one target, two arrays with one value for each row. For several targets, two tables with one column for each.
- For classes, the names of the classes.
- It gives one number. A value that is not a finite number leaves these rows without a score.

Define the function with `def` at the top of your file. Its name is the name of the score, and a `lambda` has no name: its
score is called `metric`.

The scores that a run computed stay when you save the results. To compute your metric on other rows after you reopen them, you need
the function again.

## See Also

- {doc}`/reference/metrics` - The metrics of nirs4all
- {doc}`/user_guide/models/hyperparameter_tuning` - Searches of parameters
- {doc}`/user_guide/scoring_and_refit` - What `selection` and `refit` do
