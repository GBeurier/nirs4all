# Train a Saved Model on New Data

| Goal | Call | Steps before the model | Model |
| --- | --- | --- | --- |
| Predict | `nirs4all.predict(model, X)` | As fitted | As fitted |
| Train everything again | `nirs4all.retrain(model, (X, y))` | Fitted on the new rows | Fitted on the new rows |
| Keep the preprocessing | `nirs4all.retrain(model, (X, y), mode="transfer")` | As fitted | Fitted on the new rows |

`model` is a result of `nirs4all.run`, one of its models, or a `.n4a` file of this version. The new data need the
same columns, in the same order and unit, and the targets.

## Train everything again

```python
import nirs4all
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

result = nirs4all.run([StandardScaler(), KFold(3), Ridge()], (X_train, y_train))
result.export("model.n4a")

season = nirs4all.retrain("model.n4a", (X_new, y_new))
season.best.score("cv.rmse")
season.export("new_season.n4a")
```

The recipe of the model runs again on the new rows, and the answer is a result like the one of `nirs4all.run`: folds, scores and a
final model. The parameters that a search chose
stay. To search again, call `nirs4all.run` with the recipe. `random_state=3` gives another seed to the new run.

## Keep the preprocessing

```python
adapted = nirs4all.retrain("model.n4a", (X_new, y_new), mode="transfer")
adapted.predict(X_test).with_measured(y_test).score("rmse")
adapted.export("adapted.n4a")
```

The answer is one model. It has no scores of its own: measure it on labelled rows that it did not see, as above. `new_model` replaces
the model:

```python
from sklearn.ensemble import RandomForestRegressor

forest = nirs4all.retrain("model.n4a", (X_new, y_new), mode="transfer", new_model=RandomForestRegressor(50, random_state=0))
```

There is no mode that continues the training of a network.

## See Also

- {doc}`/user_guide/predictions/exporting_models` - Write a model to a file
- [D01: Transfer Analysis](https://github.com/GBeurier/nirs4all/blob/main/examples/developer/04_transfer_learning/D01_transfer_analysis.py) - Choose the preprocessing for another instrument
- [D02: Retrain Modes](https://github.com/GBeurier/nirs4all/blob/main/examples/developer/04_transfer_learning/D02_retrain_modes.py)
