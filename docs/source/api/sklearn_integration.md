# scikit-learn Integration

`nirs4all.sklearn` gives a trained model the interface of a scikit-learn estimator, for the tools that call `predict`
and `score`.

```python
import nirs4all
from nirs4all.sklearn import NIRSPipeline

result = nirs4all.run(pipeline, dataset)
model = NIRSPipeline.from_result(result)        # or NIRSPipeline.from_bundle("model.n4a")

model.predict(X_test)
model.score(X_test, y_test)                     # R2
```

The model takes raw spectra: it applies the fitted steps of the recipe. Its methods use the final model, which learned
from all training rows. `from_result(result, result.models[1])` takes another model of the result, when it has a final fit.

For classes, `NIRSPipelineClassifier` has `predict_proba`, `classes_`, and the accuracy as `score`:

```python
from nirs4all.sklearn import NIRSPipelineClassifier

classifier = NIRSPipelineClassifier.from_bundle("classifier.n4a")
classifier.predict_proba(X_test)
```

## Tools that work

```python
from sklearn.inspection import permutation_importance

importance = permutation_importance(model, X_test, y_test, n_repeats=5, random_state=0)
```

The package `shap` takes `model.predict` too: `shap.Explainer(model.predict, X_background)`. `nirs4all.explain`
needs no other package and explains a linear recipe exactly: see {doc}`/user_guide/visualization/shap`.

## Tools that do not work

`fit` raises `NotImplementedError`, so `cross_val_predict` and `GridSearchCV` cannot use these classes. Give the splitter
and the search to `nirs4all.run`: see {doc}`/user_guide/models/hyperparameter_tuning`.

## See Also

- {doc}`module_api` - `nirs4all.run`, `predict` and the other functions
- [U04_sklearn_integration.py](https://github.com/GBeurier/nirs4all/blob/main/examples/user/06_deployment/U04_sklearn_integration.py)
- [U02_shap_sklearn.py](https://github.com/GBeurier/nirs4all/blob/main/examples/user/07_explainability/U02_shap_sklearn.py)
