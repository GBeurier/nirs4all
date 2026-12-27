# Search the Structure of a Recipe

Which correction, which derivative, which model, with which parameters? A recipe can hold the choices, and the run
compares them on the same folds. There are two ways: try every combination, or let an optimiser propose a number of
trials.

| You have | Use |
| --- | --- |
| Up to some tens of combinations | `_or_`, `_cartesian_`, `_grid_`: the run tries them all |
| Hundreds of combinations, or ranges of parameters | `tuning` in `run`: 30 to 200 trials |
| The steps are fixed, only the parameters of the model are open | `finetune_params`: see {doc}`/user_guide/models/hyperparameter_tuning` |

## Try every combination

```python
import nirs4all
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

data = "sample_data/regression.yaml"
folds = KFold(5, shuffle=True, random_state=1)

pipeline = [
    folds,
    {"_or_": [None, roles.SNV(), roles.MSC()]},
    {"_or_": [None, roles.FirstDerivative()]},
    PLSRegression(n_components=10),
]
result = nirs4all.run(pipeline, data, random_state=1, verbose=0)
for row in result.top(None):
    print(row["preprocessings"] or "no preprocessing", round(row["val_score"], 2))
```

`None` leaves the step out. The run makes six pipelines, and `top(None)` gives one row for each. Only the best one has a
final model.

A choice can also hold complete recipes of other shapes, such as a stack beside a simple model:

```python
pipeline = [folds, {"_or_": [
    [roles.SNV(), PLSRegression(n_components=10)],
    [{"feature_augmentation": [roles.SNV(), roles.FirstDerivative()]}, PLSRegression(n_components=10)],
    [
        {"branch": [[roles.SNV(), PLSRegression(n_components=10)], [Ridge()]]},
        {"merge": "predictions"},
        {"model": Ridge()},
    ],
]}]
result = nirs4all.run(pipeline, data, random_state=1, verbose=0)
```

{doc}`generators` has the other words: ranges, pairs of parameters, random draws.

## Let an optimiser propose the trials

`tuning` names what is open. Give a `name` to each step that can change:

```python
pipeline = [
    folds,
    {"name": "scatter", "preprocessing": roles.SNV()},
    {"name": "derivative", "preprocessing": roles.SavitzkyGolay(window_length=11, polyorder=2, deriv=1)},
    {"_or_": [{"model": PLSRegression()}, {"model": Ridge()}]},
]
tuning = {
    "n_trials": 30,
    "seed": 1,
    "metric": "rmse",
    "space": {
        "scatter": [roles.SNV(), roles.MSC(), "passthrough"],
        "derivative": [roles.SavitzkyGolay(window_length=11, polyorder=2, deriv=1), roles.Gaussian(sigma=2), "passthrough"],
        "model.n_components": ["int", 2, 20],
        "model.alpha": ["float_log", 0.001, 100.0],
    },
}
result = nirs4all.run(pipeline, data, tuning=tuning, random_state=1, verbose=0)

print(result.tuning_best_params)
print(result.tuning_best_value, result.best_rmse)
```

| In `space` | Meaning |
| --- | --- |
| `"scatter": [...]` | The operators that the step `scatter` can be. `"passthrough"` leaves it out |
| `"model.n_components": ["int", 2, 20]` | A parameter of the model. A trial with `Ridge` ignores it, because `Ridge` does not have it |
| `"derivative.window_length": [7, 11, 15]` | A parameter of the step `derivative` |
| `"pls.n_components": [2, 5]`, `"last.alpha": [0.1, 1]` | In a {doc}`stack <stacking>`, the models `pls` and `last`. Give each model that is searched a `name` |

Without `sampler`, the search uses TPE: each trial learns from those before. `random`, `grid` and the others are in
{doc}`/user_guide/models/hyperparameter_tuning`.

## Read the trials

```python
search = result.searches[0]
best_first = sorted((trial for trial in search["trials"] if trial["status"] == "scored"), key=lambda trial: trial["score"])
for trial in best_first[:3]:
    print(round(trial["score"], 2), trial["params"])
```

A trial that failed or that was stopped never wins.

## What the scores mean

The search looks at the validation rows of the folds to choose. The score of the winner is therefore a little too good,
and more so with many trials and few samples. Keep test rows: no search reads them, and `result.best_rmse` is measured
on them. `finetune_params` searches inside each training fold, so its cross-validation score does not have this problem.

## Stop and go on

`"storage": "trials"`, `"study_name": "wheat"` and `"resume": True` in `tuning` keep the finished trials in the folder
`trials`. The same call goes on after a stop, with the same data and the same recipe. Without `resume`, a `study_name` that exists is
refused, and its trials stay. With `resume`, a name that does not exist starts a new search, and `result.notices` says so.
Only the number of trials, the folder and `resume` can change: with another list of values, even a longer one, another
fixed parameter or another recipe, the run stops before any fit and says what differs. Give another `study_name` to the
new search.

## See also

- {doc}`generators`: all the words that make variants
- {doc}`/user_guide/models/hyperparameter_tuning`: samplers, pruners and spaces
- {doc}`stacking`: a model that learns from the predictions of others
