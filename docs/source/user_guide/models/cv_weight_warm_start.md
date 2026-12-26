# Start the final model from the weights of a fold

The final model learns again on every training row. By default it starts from
nothing. With `warm_start` it starts from the weights that one
cross-validation fold learned, so a short training can be enough.

```python
import nirs4all
from sklearn.linear_model import SGDRegressor
from sklearn.model_selection import KFold

result = nirs4all.run(
    [
        KFold(3, shuffle=True, random_state=31),
        {
            "model": SGDRegressor(
                loss="squared_error", penalty="l2", alpha=0.01,
                learning_rate="constant", eta0=0.01,
                random_state=19, shuffle=False, max_iter=2, tol=None,
            ),
            "refit_params": {
                "warm_start": True,
                "warm_start_fold": "fold1",
                "max_iter": 3,
            },
        },
    ],
    (X, y),
    workspace_path="workspace/sgd-warm-start",
    save_charts=False,
    verbose=0,
)
archive = result.export("sgd-warm-start.n4a")
result.close()
prediction = nirs4all.predict(archive, X_new)
```

`X` and `y` are the training matrix and the numeric target vector; `X_new` has the
same feature columns in the same order. The folds are `fold0`, `fold1` and so on, in
the order of the splitter: `fold1` is the second one, whatever its score is.

Every fold still starts from nothing, so the validation scores do not change. The
final fit uses all the training rows, the validation rows of `fold1` included. The
test rows stay outside.

## Models that can continue

| Model | What the final fit takes from the fold |
|---|---|
| Networks of PyTorch, TensorFlow and Keras, JAX and Flax | The weights, and the running averages of the normalization layers. The optimizer starts anew. |
| `SGDRegressor`, `SGDClassifier` and the other models of scikit-learn that descend a gradient by samples | `coef_` and `intercept_`. The step counter starts anew. |
| `MLPRegressor`, `MLPClassifier` | The weights. The optimizer starts anew. |

Another model, such as PLS or Ridge, has no start: its result does not depend on one.
The run refuses it before any fit.

The other keys of `refit_params` replace the parameters of the final fit, as they do
without `warm_start`: write there a smaller number of epochs or a smaller learning rate.
Steps before the model, several sources and a scaled target are allowed. The final
steps learn from all the training rows, so their output can differ a little from the
one that the fold saw.

## What is refused

- `warm_start` without `warm_start_fold`: name the fold. `best` and `last` are not
  names of folds. To start from the best fold, read the scores first and write its name.
- A fold that does not exist, such as `fold9` or `fold_1`. The message lists the folds.
- A recipe without cross-validation, which has no fold.
- A model whose out-of-fold predictions train another model, as in a stack. The weights
  of a fold have seen rows that this model must predict.
- `finetune_params`, which chooses other parameters in each fold. Use `tuning`, which
  chooses once.

The archive holds the final model only. It predicts without the fold and without a fit.

The runnable example is `examples/user/04_models/U16_cv_weight_warm_start.py`.
