# Pipelines in a web page

In a web page, `run`, `predict`, `retrain` and the other functions of the
[JavaScript package](https://github.com/GBeurier/nirs4all-core/blob/main/bindings/wasm/README.md) call Core and
Methods compiled to WebAssembly. The recipes, the folds, the choice of the variant and the scores are those of the
other languages, and the model file is the same `.n4a`.

```js
import { run, results, predict, export as save } from 'nirs4all';

const recipe = [
  { class: 'n4m:preprocessing.scaling.standard_scale' },
  { split: 'n4m:splitters.spxy_fold', params: { n_splits: 3 } },
  { model: { class: 'n4m:models.regularized.ridge', params: { alpha: { _or_: [0.1, 1] } } } },
];
const model = await run(recipe, { X, y }, { randomState: 3 });
const [best] = await results(model);
const bytes = await save(model); // a .n4a file, for a download or for IndexedDB
const prediction = await predict(bytes, X.slice(0, 2));
```

The page needs `@nirs4all/methods`, `dag-ml-wasm` and `@nirs4all/io-wasm`. When your bundler gives the module of
Methods, pass it with `useWasm({ methods })`.

## What needs Node.js

| Function | On a page |
| --- | --- |
| `finetune_params` and `tuning` in a recipe | write the values with `_range_` or `_or_`: Core compares each of them |
| paths of files, `workspacePath`, `checkpoint`, `resultsPath` | give values, and keep the bytes of `export` |
| `openWorkspace` and `workspace` | `openExperiment(files)` with the files of one experiment |
| `calibrate(..., { archive })` | `calibrate` without `archive`; the answer holds the calibration, and `nativeJSON` its text |
| `chart`, `explain`, `runMultimodal`, several workers | no replacement yet |
| a model of JavaScript named in a recipe | `createJsEstimatorController`, which DAG-ML calls in the page: see [classical models](CLASSIC_ML_JS.md) |

## Copies of training rows

An augmentation is a step before the model. Core makes its copies from the training rows of each fold, and validation
and prediction use the original rows. `onTrainingAugmentation` receives the names and the weights of the rows of each
copy:

```js
import { useWasm, run } from 'nirs4all';

useWasm({ onTrainingAugmentation: (receipt) => keep(receipt) });
const model = await run([
  { sample_augmentation: { transformers: [{ class: 'n4m:augmentation.noise.gaussian_noise', params: { sigma: 0.01 } }] } },
  { model: { class: 'n4m:models.regularized.ridge', params: { alpha: 0.1 } } },
], { X, y }, { randomState: 3 });
```
