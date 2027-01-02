# 10. Find the function in your language

**Your goal:** find the same function in Python, R, Octave or JavaScript, give it your own arrays, and run it in a web page. The first experiment in each language is in {doc}`start`.

## The functions

In Octave and MATLAB, each name starts with `nirs4all.`, as `nirs4all.run`. In JavaScript, import the names from `nirs4all`.

| Task | Python | R | Octave / MATLAB | JavaScript |
|---|---|---|---|---|
| Train, compare and select | `nirs4all.run` | `nirs4all_run` | `run` | `run` |
| Read the scores and the predictions | `result.models`, `result.best` | `result$models`, `result$best` | `result.models`, `result.best` | `result.models`, `result.best` |
| Predict | `nirs4all.predict` | `nirs4all_predict` | `predict` | `predict` |
| See the rows after the fitted steps | `nirs4all.transform` | `nirs4all_transform` | `transform` | `transform` |
| Write the model | `result.export` | `result$export` | `result.export` | `result.export` |
| Keep a result, and open it again | `result.save`, `nirs4all.open_results` | `result$save`, `nirs4all_open_results` | `result.save`, `open_results` | `result.save`, `open_results` |
| Use the predictions of another program | `nirs4all.predictions` | `nirs4all_predictions` | `predictions` | `predictions` |
| Learn again on new data | `nirs4all.retrain` | `nirs4all_retrain` | `retrain` | `retrain` |
| Explain predictions | `nirs4all.explain` | `nirs4all_explain` | `explain` | `explain` |
| Make intervals | `nirs4all.calibrate`, `nirs4all.predict_calibrated` | `nirs4all_calibrate`, `nirs4all_predict_calibrated` | `calibrate`, `predict_calibrated` | `calibrate`, `predict_calibrated` |
| Measure the effect of changed spectra | `nirs4all.robustness` | `nirs4all_robustness` | `robustness` | `robustness` |
| Reuse a recipe on several datasets | `nirs4all.session` | `nirs4all_session` | `session` | `session` |
| See the variants of a recipe | `nirs4all.expand_recipe` | `nirs4all_expand_recipe` | `expand_recipe` | `expand_recipe` |
| Open the folder that keeps the runs | `nirs4all.open_workspace` | `nirs4all_open_workspace` | `open_workspace` | `open_workspace`, in Node.js |
| Read a dataset without a run | `nirs4all.data.DatasetConfigs` | `nirs4all_dataset` | `dataset` | `dataset` |
| Draw a chart of the results | `result.best.chart` | `result$best$chart` | `result.best.chart` | `result.best.chart` |
| Draw a chart of a dataset or of an explanation | `nirs4all.chart` | `nirs4all_chart` | `chart` | `chart` |

The [table of functions by language](https://github.com/GBeurier/nirs4all/blob/main/core/docs/SDK_API_PARITY.md) has the others, with the limits of each language.

## Give your own arrays

The data can be arrays in place of a file. The recipe can be written in your language in place of JSON:

::::{tab-set}
:sync-group: language

:::{tab-item} Python
:sync: python

```python
import nirs4all
import numpy as np
from n4m import roles
from sklearn.model_selection import KFold

rng = np.random.default_rng(1)
X = rng.normal(size=(40, 6))
y = X[:, 0] - 0.5 * X[:, 2] + 0.1 * rng.normal(size=40)

recipe = [KFold(4), {"model": roles.PLSRegression(n_components=3)}]
result = nirs4all.run(recipe, (X, y))
print(result.best.score("cv.rmse"))
print(result.predict(X[:1]).predicted)
```

:::

:::{tab-item} R
:sync: r

```r
library(nirs4all)

set.seed(1)
X <- matrix(rnorm(40 * 6), 40)
y <- X[, 1] - 0.5 * X[, 3] + 0.1 * rnorm(40)

recipe <- list(
  list(split = "kfold", params = list(n_splits = 4)),
  list(model = nirs4all_operator("n4m:models.pls.pls_regression", n_components = 3)))
result <- nirs4all_run(recipe, list(X = X, y = y))
print(result$best$score("cv.rmse"))
result$predict(X[1, , drop = FALSE])$predicted
```

:::

:::{tab-item} Octave / MATLAB
:sync: matlab

```matlab
randn('state', 1); X = randn(40, 6);
y = X(:, 1) - 0.5 * X(:, 3) + 0.1 * randn(40, 1);

recipe = {struct('split', 'kfold', 'params', struct('n_splits', 4)), ...
    struct('model', nirs4all.operator('n4m:models.pls.pls_regression', 'n_components', 3))};
result = nirs4all.run(recipe, struct('X', X, 'y', y));
disp(result.best.score('cv.rmse'))
prediction = result.predict(X(1, :)); disp(prediction.predicted)
```

:::

:::{tab-item} JavaScript
:sync: javascript

```javascript
import { operator, run } from 'nirs4all';

const X = Array.from({ length: 40 }, (_, i) => Array.from({ length: 6 }, (_, j) => Math.sin(i * (j + 1) * 0.7)));
const y = X.map((row, i) => row[0] - 0.5 * row[2] + 0.1 * Math.sin(i * 9));

const recipe = [
  { split: 'kfold', params: { n_splits: 4 } },
  { model: operator('n4m:models.pls.pls_regression', { n_components: 3 }) }];
const result = await run(recipe, { X, y });
console.log(await result.best.score('cv.rmse'));
console.log(await (await result.predict(X.slice(0, 1))).predicted);
```

:::

::::

A row is an observation, and a column is a feature. Check these points:

| Language | Rule |
|---|---|
| Python | One new spectrum is a row of a matrix: `X[:1]`, not `X[0]` |
| R | Keep one row as a matrix: `X[1, , drop = FALSE]` |
| Octave, MATLAB | Write a recipe that has `_or_` or `_range_` as JSON text: these words are no names of fields there |
| JavaScript | What you read from a result needs `await`. Options have names such as `random_state` |

## In a web page

The same JavaScript functions run in a page, with Core and Methods compiled to WebAssembly. A page has no folder: give arrays, or the text of a recipe, and keep the bytes of the `.n4a` file. `load_model` reads these bytes. A recipe that takes its model from a file (`.n4a`, `.onnx`) needs Node.js.

<!-- docs-test: page -->
```javascript
import { run, load_model } from 'nirs4all';

const X = Array.from({ length: 30 }, (_, i) => Array.from({ length: 5 }, (_, j) => Math.sin(i * (j + 1) * 0.7)));
const y = X.map((row) => 2 * row[0] - row[1]);

const result = await run([{ model: { class: 'n4m:models.regularized.ridge', params: { alpha: 0.1 } } }], { X, y });
const bytes = await result.export(); // for a download, or for IndexedDB
const model = await load_model(bytes);
const prediction = await model.predict(X.slice(0, 2));
```

[Pipelines in a web page](https://github.com/GBeurier/nirs4all/blob/main/core/docs/browser-native-pipeline.md) lists what needs Node.js.

## Your own model

- Python: any object with `fit` and `predict`, as in scikit-learn, or `controller` for functions. `register_controller` adds the objects of another library: see {doc}`/developer/architecture`.
- R: `nirs4all_operator("ranger::ranger")` for a function of a package, or `nirs4all_controller(fit = , predict = )` for yours. See the [guide of R](https://github.com/GBeurier/nirs4all/blob/main/r/docs/README.md).
- Octave and MATLAB: `controller`. See the [page of the package](https://github.com/GBeurier/nirs4all/blob/main/core/bindings/matlab/README.md#your-own-models).
- JavaScript, in Node.js: `controller`. See the [page of the package](https://github.com/GBeurier/nirs4all/blob/main/core/bindings/wasm/README.md#your-own-models).

**Checkpoint:** run the arrays of your language, and change the number of components. Continue to {doc}`tutorials`.
