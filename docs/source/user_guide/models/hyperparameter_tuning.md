# Hyperparameter Tuning

A search chooses the parameters of a model inside each training fold.

## Overview

Add `finetune_params` to a model. The optimizer of `n4m` runs the search. It gives the same trials in every language.
With `"engine": "optuna"`, Optuna runs it instead.

Key features:
- **Multiple search methods**: Grid search, random search, Bayesian optimization (TPE), CMA-ES
- **Flexible parameter types**: Integer ranges, float ranges, log-scale, categorical choices
- **Pruning**: Early termination of unpromising trials (median, successive halving, hyperband)
- **Multi-phase search**: Exploration followed by exploitation
- **Any metric**: RMSE, R2, MAE, accuracy and the others, or a function of yours
- **Reproducibility**: Seed support for deterministic results
- **Seamless integration**: Works with any sklearn-compatible model

## Basic Usage

Enable hyperparameter tuning by adding `finetune_params` to your model step:

```python
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit
import nirs4all

result = nirs4all.run(
    pipeline=[
        ShuffleSplit(n_splits=5, test_size=0.2, random_state=42),
        {
            "model": PLSRegression(),
            "finetune_params": {
                "n_trials": 20,
                "sampler": "tpe",
                "model_params": {
                    "n_components": ('int', 1, 20),
                }
            }
        }
    ],
    dataset="path/to/data",
    name="HyperparameterTuning"
)

print(result.best.params)
print(f"RMSECV: {result.best.score('cv.rmse'):.4f}")
```

## Configuration Options

### finetune_params Structure

<!-- docs-test: skip, outline of the options -->
```python
{
    "model": SomeModel(),
    "finetune_params": {
        "n_trials": 20,              # Number of optimization trials
        "sampler": "tpe",            # Search method
        "approach": "grouped",       # "grouped" (default) or "single"
        "eval_mode": "mean",         # For grouped: "mean" (default) or "best"
        "seed": 42,                  # Reproducible optimization
        "metric": "rmse",            # Metric to optimize, or a function of yours with "direction"
        "pruner": "median",          # Prune unpromising trials
        "model_params": {            # Parameters to optimize
            "param1": ('int', 1, 10),
            "param2": ('float', 0.01, 1.0),
            "param3": [True, False],
        },
        "train_params": {            # Training params (also sampable)
            "epochs": ('int', 50, 300),
            "verbose": 0,            # Static value (not sampled)
        },
    }
}
```

### Parameter Type Specifications

#### Tuple Format (Most Common)

<!-- docs-test: skip, part of a step -->
```python
# Integer ranges
"n_components": ('int', 1, 20)          # Uniform integer 1-20
"n_components": (1, 20)                 # The same range
"n_estimators": ('int_log', 10, 1000)   # Log-uniform integer

# Float ranges
"learning_rate": ('float', 0.001, 0.1)      # Uniform float
"alpha": ('float_log', 1e-4, 1e2)           # Log-uniform (for regularization)

# Categorical choices
"kernel": ['linear', 'rbf', 'poly']
"scale": [True, False]
"n_components": [1, 20]                 # Only these two values
```

#### Dict Format (Most Flexible)

<!-- docs-test: skip, part of a step -->
```python
# Integer with step
"n_estimators": {'type': 'int', 'min': 10, 'max': 200, 'step': 10}

# Integer with log scale
"n_components": {'type': 'int', 'min': 1, 'max': 1000, 'log': True}

# Float with log scale
"learning_rate": {'type': 'float', 'min': 1e-5, 'max': 1e-1, 'log': True}

# Categorical
"max_depth": {'type': 'categorical', 'choices': [3, 5, 7, 10]}
```

### Search Methods (Samplers)

| Method | Description | Best For |
|--------|-------------|----------|
| `grid` | Exhaustive search over all combinations | Small categorical spaces |
| `random` | Random sampling | Quick baseline, large spaces |
| `tpe` | Tree-Parzen Estimator (Bayesian) | Medium to large spaces (default) |
| `cmaes` | CMA Evolution Strategy (needs `pip install cmaes`) | Continuous parameters |
| `auto` | `tpe`. With `engine: optuna`, `grid` when every parameter is a list | When unsure |

Optuna's explicit `grid` accepts categorical choices and finite linear
integer ranges. For example, `("int", 1, 3)` visits the same choices as
`[1, 2, 3]`. List the desired values for continuous or log-spaced axes.
Optuna builds the complete grid first, even if the trial budget stops the search early.
When `n_trials` is smaller than the grid, a warning gives both numbers.

### Pruning

Pruners terminate unpromising trials early, saving computation time:

| Pruner | Description |
|--------|-------------|
| `none` | No pruning (default) |
| `median` | Prune if worse than median of completed trials |
| `successive_halving` | Prune poorest fraction at each step |
| `hyperband` | Adaptive resource allocation with early stopping |

<!-- docs-test: skip, part of a step -->
```python
"finetune_params": {
    "n_trials": 50,
    "sampler": "tpe",
    "pruner": "median",         # Enable pruning
    "model_params": {
        "n_components": ('int', 1, 30),
    }
}
```

### Custom Metrics

By default, a search minimizes the mean RMSE of the inner folds for a regression, and maximizes the balanced accuracy for a classification. Use `metric` to optimize for a different objective:

<!-- docs-test: skip, part of a step -->
```python
# Optimize for R2 (auto-infers direction=maximize)
"finetune_params": {
    "metric": "r2",
    "model_params": {"alpha": ('float_log', 1e-4, 1e2)},
}

# Optimize for RMSE (auto-infers direction=minimize)
"finetune_params": {
    "metric": "rmse",
    "model_params": {"n_components": ('int', 1, 20)},
}
```

| Metric | Direction | Task |
|--------|-----------|------|
| `mse`, `rmse`, `mae` | minimize | Regression |
| `r2` | maximize | Regression |
| `accuracy`, `balanced_accuracy`, `f1` | maximize | Classification |

The other metrics of {doc}`/reference/metrics` work too, except `bias`, which has no best direction.

**Your own metric** is a function of the measured and of the predicted values, or an object with a method
`score(measured, predicted)`. Say its direction:

```python
import numpy as np


def large_errors(measured, predicted):
    """The error that 90 % of the samples do not exceed."""
    return np.quantile(np.abs(predicted - measured), 0.9)


result = nirs4all.run([
    ShuffleSplit(n_splits=3, test_size=0.25, random_state=42),
    {
        "model": PLSRegression(),
        "finetune_params": {
            "n_trials": 10,
            "metric": large_errors,
            "direction": "minimize",
            "model_params": {"n_components": ("int", 1, 10)},
        },
    },
], "sample_data/regression.yaml", selection={"metric": large_errors, "direction": "minimize"}, random_state=1)

result.searches[["fold", "trial", "params.n_components", "score"]]
result.best.score("cv.large_errors")
```

`finetune_params` chooses the parameters with it, and `selection` the model that gets the refit. Write both, or only one.
{doc}`/user_guide/predictions/custom_metrics` has more examples.

### Where the search runs

Each outer fold has its own search, on its training rows. One more search, on all the training rows, chooses the
parameters of the final model. The outer score therefore includes the choice of the parameters.

`eval_mode` ranks a trial. `"mean"` (the default) takes the mean of its fold scores. `"best"` takes its
best single fold, so a trial that is good on one easy fold can win. One aberrant spectrum can make a whole
fold bad and so decide the mean. Remove such spectra first with [`exclude`](../data/sample_filtering.md).

A recipe ends with one tuned model. To tune several models, write them as choices of `_or_`: each variant has
its own search. After a `merge` of predictions, the last model cannot be tuned: use `_grid_` or `_range_` for it.

## Advanced Features

### Multi-Phase Optimization

Run different samplers sequentially on a shared study. Phase 1 explores broadly, Phase 2 exploits promising regions:

<!-- docs-test: skip, part of a step -->
```python
"finetune_params": {
    "seed": 42,
    "metric": "rmse",
    "phases": [
        {"n_trials": 50, "sampler": "random"},   # Broad exploration
        {"n_trials": 100, "sampler": "tpe"},      # Focused exploitation
    ],
    "model_params": {
        "alpha": ('float_log', 1e-4, 1e2),
        "l1_ratio": ('float', 0.0, 1.0),
    },
}
```

### Force-Params (Seeding Known Configurations)

Enqueue a known good configuration as trial 0 so the optimizer always evaluates your baseline first:

<!-- docs-test: skip, part of a step -->
```python
"finetune_params": {
    "n_trials": 50,
    "sampler": "tpe",
    "force_params": {"n_components": 5},
    "model_params": {
        "n_components": ('int', 1, 20),
    },
}
```

### Training Parameter Tuning

For neural networks and other models with training parameters, use `train_params` to tune training configuration alongside model hyperparameters:

<!-- docs-test: skip, part of a step -->
```python
"finetune_params": {
    "n_trials": 30,
    "sampler": "tpe",
    "model_params": {
        "filters_1": [8, 16, 32],
        "dropout_rate": ('float', 0.1, 0.5),
    },
    "train_params": {
        "epochs": ('int', 10, 100),      # Sampled by Optuna
        "batch_size": [16, 32, 64],       # Sampled (categorical)
        "verbose": 0,                     # Static value (not sampled)
    },
}
```

### Reproducibility

Use `seed` for deterministic optimization results:

<!-- docs-test: skip, part of a step -->
```python
"finetune_params": {
    "n_trials": 50,
    "sampler": "tpe",
    "seed": 42,              # Same seed + data = same results
    "model_params": {...},
}
```

### Read the trials

A search runs in each fold, and one more chooses the parameters of the final model.

```python
result.best.params                     # the parameters of the final model
result.best.search                     # its search: metric, score, number of trials

trials = result.searches               # one line for each trial of each search
trials[trials["fold"] == "refit"].sort_values("score").head()      # the search of the final model
result.best.folds()                    # the parameters that each fold chose
```

`fold` names the search: a fold, or `refit` for the final model. `state` is `completed`, `pruned` or `failed`, and a trial
without a score says why in `error`. When the folds choose very different parameters, the model depends a lot on its training samples.

The table stays with the results, in a workspace or in a folder: see {doc}`/user_guide/predictions/saving_results`.

### Stacks of scikit-learn

The parameters of the last model of a `StackingRegressor` or `StackingClassifier` start with `final_estimator__`:

```python
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import ShuffleSplit

stack = StackingRegressor([("pls", PLSRegression(n_components=5)), ("ridge", Ridge())], final_estimator=Ridge(), cv=3)
result = nirs4all.run(pipeline=[
    ShuffleSplit(n_splits=3, random_state=42),
    {"model": stack, "finetune_params": {
        "n_trials": 20,
        "model_params": {"final_estimator__alpha": ("float_log", 1e-3, 1e2)},
    }},
], dataset="data/")
```

## Choose the parameters by the prediction intervals

`run(tuning=...)` can score its trials by the intervals of `nirs4all.calibrate`, and not by the error:

```python
result = nirs4all.run([Ridge()], (X_train, y_train), tuning={
    "space": {"model.alpha": ("float_log", 1e-3, 1e3)},
    "n_trials": 30,
    "metric": "conformal_mean_width",
    "coverage": 0.9,
    "calibration_data": {"X": X_calibration, "y": y_calibration},
})
```

Each trial learns from the training rows and takes the width of its intervals from `calibration_data`. No model learns
from these rows, the final one included. A coverage of 0.9 needs 9 calibration samples or more.

A run stops when `calibration_data` or `score_data` has training samples, and when these two share samples. Two rows are the same
when you gave them one name, or when they have one place in one dataset. A dataset is known by its spectra and its targets, so the
same spectra with other targets are other rows. nirs4all cannot know the rows of an array that you cut yourself, as `X[:6]`: give
`sample_ids`.

| `metric` | Rows that it needs |
| --- | --- |
| `conformal_mean_width`, `conformal_median_width` | `calibration_data`. With `score_data` too, a warning says that these rows do not take part in the choice. |
| `conformal_interval_score`: the width, and a penalty for each value outside its interval | `calibration_data` and `score_data`, which measures the intervals. No model learns from `score_data` either. |
| `conformal_abs_coverage_gap`, `conformal_missed_rate`, `conformal_observed_coverage` | The same two. The run gives a warning. |

Do not choose a model by the last three. The calibration gives every trial the coverage that you ask for, so they rank
the draw of the score rows. Take `conformal_interval_score` or a width.

The scans of one sample, or the samples of one group, belong to one part and give one score: the largest error of their rows.
`nirs4all.calibrate` does the same for the scans of a sample. For a group, name it with `unit=`.

These rows chose the parameters, so they cannot calibrate the final model: `nirs4all.calibrate` on them gives a warning and
the guarantee `invalidated`. Give it other rows.

## Combining with Preprocessing Search

Combine `feature_augmentation` with hyperparameter tuning to find the best preprocessing + hyperparameter combination:

```python
from n4m.roles import FirstDerivative
from n4m import roles

result = nirs4all.run(pipeline=[
    # Generate preprocessing variants
    {"feature_augmentation": [roles.SNV, roles.Detrend, FirstDerivative], "action": "extend"},

    ShuffleSplit(n_splits=3, random_state=42),

    {
        "model": PLSRegression(),
        "finetune_params": {
            "n_trials": 10,
            "sampler": "tpe",
            "model_params": {
                "n_components": ('int', 1, 20),
            }
        }
    }
], dataset="data/")
```

## Generators or a search

There are two ways to try several parameters:

### 1. Pipeline Generators (`_range_`, `_or_`)
Create multiple complete pipelines upfront:
```python
pipeline = [
    {"model": PLSRegression(), "_range_": [1, 10], "param": "n_components"}
]
```
- **Pros**: Full control, parallel execution, complete reproducibility
- **Cons**: Combinatorial explosion with many parameters

### 2. A search (`finetune_params`)
Intelligent search within a single pipeline:
```python
pipeline = [
    {
        "model": PLSRegression(),
        "finetune_params": {
            "n_trials": 50,
            "sampler": "tpe",
            "model_params": {"n_components": ('int', 1, 20)}
        }
    }
]
```
- **Pros**: Efficient for large spaces, early stopping, Bayesian optimization
- **Cons**: Sequential trials, less transparent

### When to Use Each

| Scenario | Recommended |
|----------|-------------|
| Few parameters (< 10 combinations) | `_range_` / `_or_` |
| Many parameters (> 50 combinations) | `finetune_params` |
| Neural network architecture + training | `finetune_params` with `train_params` |
| Reproducible benchmark | `_range_` / `_or_` |
| Quick exploration | `finetune_params` with `random` |

## Compare the models

```python
result = nirs4all.run(pipeline, dataset)

result.models.sort().table()
result.models.chart("top_models", n=10, file="top_models.svg")
```

See {doc}`/user_guide/predictions/analyzing_results`.

## The two engines

`"engine": "n4m"` is the default. At a fixed `seed`, its trials are the same in every language. `"engine": "optuna"` uses
Optuna, with the same keys.

Keep the upper bound of `n_components` below the number of rows of the smallest
training fold. The folds of the search lie inside each training fold: with
48 rows and three folds at both levels, the smallest has 21 rows. scikit-learn
refuses a larger value, and the run stops with its error.
When you declare the folds yourself, the inner folds are the other declared
folds. See {doc}`/reference/nodes/split`.

**Approach.** Each outer fold has its own search on its training rows, and the final
model has one more on all of them. `"grouped"` scores a trial on inner folds of these
rows. `"single"` holds out 20 % of them once: one fit for each trial, and a less certain choice.

**Samplers.** `random`, `sobol` (low-discrepancy, bit-exact to
`scipy.stats.qmc.Sobol`), `lhs`, `ternary` (unimodal integers, e.g. PLS
`n_components`), `ga`, `pso`, `cmaes` (continuous spaces), `tpe`
(mixed/conditional spaces), `gp_ei` (Bayesian, sample-efficient). `auto` maps to
`tpe`. `grid` tries every choice of short lists.

**Pruners.** `median`, `successive_halving` (ASHA), `hyperband`, and `racing`.
A pruner reads the score of each inner fold, and stops a poor trial early.
`racing` is the **fold-safe** choice when folds are exchangeable (successive
halving assumes rank-preservation across rungs, which CV folds do not guarantee).

**Conditional attributes (`when`).** A parameter can be made active only when a
sibling categorical takes a given value — the `object__attribute` conditional
case. Add a `when` (or `when_not`) clause to a dict spec:

<!-- docs-test: skip, part of a step -->
```python
"model_params": {
    "kernel": ["linear", "rbf", "poly"],
    "gamma":  {"type": "float_log", "min": 1e-4, "max": 1e1, "when": {"kernel": ["rbf", "poly"]}},
    "degree": {"type": "int", "min": 2, "max": 4, "when": {"kernel": "poly"}},
}
```

`gamma` is then sampled (and passed to the model) **only** when `kernel` is `rbf`
or `poly`; `degree` only for `poly`. Conditions **nest**: a conditional attribute
can itself decide on others. Use `tpe` for these spaces. Only `n4m` reads this clause.

To choose between operators, write them as choices of `_or_` in the recipe, each with its own `finetune_params`.

## Stop and go on

`"storage": "trials"`, `"study_name": "wheat"` and `"resume": True` in `finetune_params` keep the finished trials in the
folder `trials`, with one file for the search of each fold and one for the final model. The same call goes on after a
stop, with the same data and the same recipe. A larger `n_trials` adds trials.
Without `resume`, a `study_name` that exists is refused, and its trials stay. With `resume`, a name that does not exist
starts a new search, and `result.notices` says so.
Only the number of trials, the folder and `resume` can change: with another list of values, even a longer one, another
fixed parameter or another recipe, the run stops before any fit and says what differs. Give another `study_name` to the
new search.

## Best Practices

1. **Start small**: Begin with `n_trials=10` and `sampler="random"` to establish a baseline
2. **Use TPE for refinement**: Switch to `sampler="tpe"` with more trials for fine-tuning
3. **Set reasonable bounds**: Keep parameter ranges realistic to avoid wasted trials
4. **Use log-scale for regularization**: Parameters like `alpha`, `learning_rate` benefit from `('float_log', ...)`
5. **Read the trials**: `result.searches` is a table with the parameters and the score of each trial
6. **Use cross-validation**: Ensure robust evaluation with multiple folds
7. **Seed for reproducibility**: Always set `seed` when comparing configurations
8. **Multi-phase for large spaces**: Use random exploration followed by TPE exploitation
9. **Your own metric**: give `metric` the function that says what a good model is for you

## See Also

- {doc}`training` - Basic model training
- {doc}`/reference/generator_keywords` - Pipeline generators (`_range_`, `_or_`)

```{seealso}
**Related Examples:**
- [U02: Hyperparameter Tuning](https://github.com/GBeurier/nirs4all/blob/main/examples/user/04_models/U02_hyperparameter_tuning.py) - Grid, random, Bayesian search
- [U05: Advanced Finetuning](https://github.com/GBeurier/nirs4all/blob/main/examples/user/04_models/U05_advanced_finetuning.py) - Multi-phase, custom metrics, force-params
- [U08: Native Finetuning](https://github.com/GBeurier/nirs4all/blob/main/examples/user/04_models/U08_native_finetuning.py) - The portable `n4m` optimizer engine
- [D01: Generator Syntax](https://github.com/GBeurier/nirs4all/blob/main/examples/developer/02_generators/D01_generator_syntax.py) - Generator syntax for parameter sweeps
```
