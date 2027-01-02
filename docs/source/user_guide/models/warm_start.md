# Start the Final Model from a Fold

A run trains one model for each fold, then a final model on all the training rows. A network needs many epochs to learn,
and the networks of the folds have done most of this work. With a warm start, the final network begins with the weights
of one of them, and needs fewer epochs.

```python
import nirs4all
import numpy as np
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(0)
X = rng.normal(size=(200, 10))
y = X[:, 0] - X[:, 1] + 0.1 * rng.normal(size=200)

network = MLPRegressor(hidden_layer_sizes=(20,), max_iter=400, random_state=1)
pipeline = [
    StandardScaler(),
    KFold(n_splits=3, shuffle=True, random_state=1),
    {
        "model": network,
        "refit_params": {"warm_start": True, "warm_start_fold": "fold1", "max_iter": 50},
    },
]
result = nirs4all.run(pipeline, (X, y), random_state=1, verbose=0)
print(result.best.score("cv.rmse"))
result.export("network.n4a")
```

| Key of `refit_params` | Meaning |
| --- | --- |
| `warm_start: True` | The final model starts from a fold |
| `warm_start_fold: "fold1"` | Which one. The first fold is `fold0`. The name is required |
| Any other key | A setting of the final training, here 50 passes in place of 400 |

For a network of PyTorch, TensorFlow or JAX, the number of passes is `epochs`:

```python
import torch

net = torch.nn.Sequential(torch.nn.Linear(10, 20), torch.nn.ReLU(), torch.nn.Linear(20, 1))
step = {
    "model": net,
    "train_params": {"epochs": 40, "lr": 0.01},
    "refit_params": {"warm_start": True, "warm_start_fold": "fold0", "epochs": 10},
}
result = nirs4all.run([StandardScaler(), pipeline[1], step], (X, y), random_state=1, verbose=0)
```

## What it changes

- **The scores of the folds stay the same.** Each fold starts from nothing, so the cross-validation is as honest as
  without a warm start.
- **The final model sees all the training rows**, also those that its first fold left out. The steps before it learn
  from all of them too.
- **With several variants**, the final model of each one starts from its own fold.

Take any fold: they are all trained on about the same number of rows. A choice by the score of the fold says more about
its validation rows than about its weights.

## Which models can do it

Networks can, and the models of scikit-learn that descend a gradient, such as `MLPRegressor`, `MLPClassifier`,
`SGDRegressor` and `SGDClassifier`. A PLS, a Ridge or a forest has no weights to continue from: the run refuses the
option and says so.

For a classifier, choose a fold whose training rows have all the classes. A stratified splitter makes sure of it.

## Other things that look like it

| You want to | Use |
| --- | --- |
| Try other settings for the final model, without weights from a fold | `refit_params` alone: {doc}`/user_guide/scoring_and_refit` |
| Train a saved model on the samples of a new season | `nirs4all.retrain`: {doc}`/user_guide/deployment/retrain_transfer` |
| Go on with a run that stopped | `run(..., checkpoint="run.checkpoint")`: {doc}`training` |

## See also

- {doc}`deep_learning`: the settings of a network
- {doc}`/reference/pipeline_keywords`: `train_params` and `refit_params`
