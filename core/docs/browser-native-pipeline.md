# Pipelines in a web page

In a web page, `run`, `predict`, `retrain` and the other functions of the
[JavaScript package](https://github.com/GBeurier/nirs4all/blob/main/core/bindings/wasm/README.md) call Core and
Methods compiled to WebAssembly. The recipes, the folds, the choice of the variant and the scores are those of the
other languages, and the model file is the same `.n4a`.

```js
import { run, predict } from 'nirs4all';

const recipe = [
  { class: 'n4m:preprocessing.scaling.standard_scale' },
  { split: 'n4m:splitters.spxy_fold', params: { n_splits: 3 } },
  { model: { class: 'n4m:models.regularized.ridge', params: { alpha: { _or_: [0.1, 1] } } } },
];
const result = await run(recipe, { X, y }, { random_state: 3 });
console.log(result.best.name, await result.best.score('cv.rmse'));
const bytes = await result.export(); // a .n4a file, for a download or for IndexedDB
const prediction = await predict(bytes, X.slice(0, 2));
console.log(await prediction.predicted);
```

The page needs `@nirs4all/methods`, `dag-ml-wasm` and `@nirs4all/io-wasm`. When your bundler gives the module of
Methods, pass it with `use_wasm({ methods })`. A recipe can also name an ml.js model such as
`operator('ml-cart#DecisionTreeRegression')` or a synchronous [JavaScript controller](../bindings/wasm/README.md#your-own-models).

## Read files

Give `dataset` a `File`, a `{ name, bytes }` object with a `Uint8Array`, or a list of either.
IO uses the same names, contents and options as on Node.js. For a configuration, supply the files
by name alongside any tables in memory.

```js
import { dataset, rows } from 'nirs4all';

const files = Array.from(document.querySelector('input[type=file]').files);
const data = await dataset(files); // Xcal.csv and Ycal.csv
const named = await dataset({ train_x: 'Xcal.csv', train_y: 'Ycal.csv' }, null, { files });
const samples = await rows(named);
```

For one table with a target column, use `await dataset(file, null, { target: 'moisture' })`.
Use `dataset(file)` for a JCAMP-DX spectrum. Parquet needs Node.js.

## What needs Node.js

| Function | On a page |
| --- | --- |
| `storage` of `tuning`, which saves a search and resumes it | run the whole search on the page |
| paths of files, `workspace_path`, `checkpoint`, `results_path` | give values, and keep the bytes of `export` |
| `open_workspace` and `workspace` | `open_results(bytes)` with the `.zip` file of some results: see [workspace and browser transport](WORKSPACE_BROWSER_TRANSPORT.md#read-results-in-a-browser) |
| `calibrate(..., { archive })`, which writes a file | `calibrate` without `archive`; the answer holds the calibration, and `native_json` its text. A page reads a file that holds one |
| `chart(..., { file })` | `chart(..., { format: 'svg' })`, which gives the text of the picture. A page draws no PNG |
| several workers | no replacement yet |

## Search and explain

`tuning` and `finetune_params` give the trials, the scores and the winner of the other languages for the same
seed. `progress_callback` receives the finished trials after each new one, and its `false` stops the search. The page
does not answer while a run computes: run it in a worker.

```js
import { run } from 'nirs4all';

const search = [
  { split: 'kfold', params: { n_splits: 4 } },
  { model: { class: 'n4m:models.regularized.ridge' }, name: 'ridge' },
];
const tuning = {
  n_trials: 20, metric: 'rmse', space: { 'ridge.alpha': { type: 'float', low: 0.001, high: 10, log: true } },
};
const found = await run(search, { X, y }, { random_state: 3, tuning });
const trials = await found.searches;
const values = await found.explain(X.slice(0, 5), { method: 'linear' });
const svg = await found.best.chart('measured_predicted', { format: 'svg' });
```

## Copies of training rows

An augmentation is a step before the model. Core makes its copies from the training rows of each fold, and validation
and prediction use the original rows. `on_training_augmentation` receives the names and the weights of the rows of each
copy:

```js
import { use_wasm, run } from 'nirs4all';

use_wasm({ on_training_augmentation: (receipt) => keep(receipt) });
const model = await run([
  { sample_augmentation: { transformers: [{ class: 'n4m:augmentation.noise.gaussian_noise', params: { sigma: 0.01 } }] } },
  { model: { class: 'n4m:models.regularized.ridge', params: { alpha: 0.1 } } },
], { X, y }, { random_state: 3 });
```
