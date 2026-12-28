# nirs4all for JavaScript

`nirs4all` trains, compares and uses pipelines for near-infrared spectroscopy, in Node.js and in a web page.
It has the same functions as in Python, R and MATLAB. Core reads the recipe, makes the folds, chooses the best
variant, computes the scores and writes the files. JavaScript gives it the data and runs your own models.

Use `await readPortableArchiveV2(bytes)` to read a native package. Its `view.package_schema_version`
identifies a predictor (2) or a refit (3).

## Install

```sh
npm install nirs4all
```

In Node.js, the package needs two files of the same release, named by environment variables:

- `NIRS4ALL_CORE_CLI`: the program `nirs4all-core-archive`. With Rust:
  `cargo install nirs4all --version '~0.11' --locked --bin nirs4all-core-archive`;
- `N4M_LIBRARY_PATH`: the library `libn4m` of [nirs4all-methods](https://github.com/GBeurier/nirs4all-methods).
  The Python package `nirs4all-methods` holds it in `n4m/lib`.

A web page needs neither: see [In a web page](#in-a-web-page).

## A first model

```js
import { operator, run, results, predict, export as save } from 'nirs4all';

const X = Array.from({ length: 40 }, (_, i) => Array.from({ length: 6 }, (_, j) => Math.sin(i * (j + 1) * 0.7) + 0.02 * i));
const y = X.map((row) => 2 * row[0] - row[2] + 0.1 * Math.sin(row[4] * 9));
const recipe = [
  operator('n4m:preprocessing.scaling.standard_scale'),
  { split: 'n4m:splitters.spxy_fold', params: { n_splits: 4 } },
  { model: operator('n4m:models.pls.pls_regression', { n_components: 3 }) }];

const result = await run(recipe, { X, y }, { saveArtifacts: false });
const best = await results(result, 'best');
console.log('RMSE in cross-validation:', best.cv.val_score);

await save(result, 'model.n4a');
const prediction = await predict('model.n4a', X.slice(0, 3), { sampleIds: ['a', 'b', 'c'] });
console.log(prediction.y_pred);
```

The other languages read `model.n4a` too. `NaN` is a missing value, and text in `y` makes a classification. A
dataset can also have `sampleIds`, `metadata`, `groups`, `wavelengths`, several sources and your own `folds`: see
`DatasetOptions` in the types of the package. In Node.js it can be a file, a folder or a configuration:
`run(recipe, { X: 'wheat.csv', target: 'protein' })`. See
[datasets and folds](https://github.com/GBeurier/nirs4all-core/blob/main/docs/datasets_and_folds.md).

The option `progress` is a function that receives each finished task, with `folds_done` and `folds_total`. In a
search, `tuning.progressCallback` receives the finished trials, and `false` stops the search. An error of these
functions stops the run too.

`run` keeps its results in a workspace, the folder that `await getActiveWorkspace()` names. `saveArtifacts: false`
keeps them in memory only.

## Select and edit rows

```js
import { dataset, rows, x, addMetadataColumn, declare } from 'nirs4all';

let data = await dataset([[1, 3], [2, 4], [3, 5], [4, 6]], [1.2, 1.2, 3.2, 3.2], { metadata: { site: ['A', 'A', 'B', 'B'] } });
data = await addMetadataColumn(data, 'plant', ['p', 'p', 'q', 'q']);
data = await declare(data, { repetition: 'plant' });
const which = { partition: 'train', plant: 'q' };
console.log((await rows(data, which)).position);  // [2, 3]
console.log(await x(data, which));                // [[3, 5], [4, 6]]
```

All conditions must hold. Use a list for alternatives or `'1..3'` for a closed numeric range.
`rows` returns columns named `position`, `sample`, `partition`, `origin` and `augmentation`.
Positions start at zero. Pass `false` as the third argument to omit copies. The same selection
works with `x`, `y` and `metadata`. Use `xRows(data, ['s3', 's1'])` to take spectra in the order of the ids.
Use `metadataNumeric` for label or one-hot encoding,
`getTag` for marks, and `bands`, `signalType` and `datasetSummary` to inspect a dataset.

Each edit returns a dataset you can pass to `run` or `predict`. Append rows with `addSamples`,
`addTargets` and `addMetadata`, mark copies with `augmentSamples`, or use `updateMetadata`,
`setTag` and `setFolds`. With `declare` you can set `repetition`, `aggregate`, `groups`,
`independentUnitIds`, `identity`, `taskType`, `signalType` and `headerUnit`.

## Compare variants and search parameters

```js
import { operator, run, results, expandRecipe } from 'nirs4all';

const X = Array.from({ length: 40 }, (_, i) => Array.from({ length: 6 }, (_, j) => Math.sin(i * (j + 1) * 0.7) + 0.02 * i));
const data = { X, y: X.map((row) => 2 * row[0] - row[2] + 0.1 * Math.sin(row[4] * 9)) };
const folds = { split: 'n4m:splitters.spxy_fold', params: { n_splits: 4 } };

const variants = [folds, { _range_: [1, 4], param: 'n_components', model: operator('n4m:models.pls.pls_regression') }];
console.log((await expandRecipe(variants)).total, 'variants');
const compared = await run(variants, data, { saveArtifacts: false });
for (const row of await results(compared, 'top', { n: 2 })) console.log(row.params.n_components, 'components: RMSE', row.rank_score);

const search = [folds, { model: operator('n4m:models.regularized.ridge', { alpha: 1 }),
  finetune_params: { n_trials: 10, model_params: { alpha: ['float', 0.01, 10] } } }];
const found = await run(search, data, { randomState: 3, saveArtifacts: false });
const [first] = await results(found, 'top');
console.log('alpha', first.params.alpha);
```

`await getKeywordRegistry()` lists the words of the recipe language.

## Your own models

A module can export a controller object or a function without arguments that returns one. Save this one as `my-ridge.mjs`:

```js file=my-ridge.mjs
import { controller } from 'nirs4all';

// A ridge on the first column. x is { rows, cols, values }, row after row.
export const myRidge = () => controller({
  params: { alpha: 1 },
  fit(x, y, { alpha }) {
    let xy = 0, xx = alpha;
    for (let i = 0; i < x.rows; i++) { xy += x.values[i * x.cols] * y.values[i]; xx += x.values[i * x.cols] ** 2; }
    return { slope: xy / xx };
  },
  predict: ({ slope }, x) => Array.from({ length: x.rows }, (_, i) => slope * x.values[i * x.cols]),
});
```

A recipe names it by its file and its name. Core calls it for each fold, with the rows of this fold only:

```js
import { operator, run, predict } from 'nirs4all';

const X = Array.from({ length: 20 }, (_, i) => [Math.sin(i), Math.cos(i)]), y = X.map(([a]) => 3 * a);
const own = await run([{ split: 'n4m:splitters.spxy_fold', params: { n_splits: 4 } },
  { model: operator('./my-ridge.mjs#myRidge', { alpha: 0.1 }) }], { X, y }, { saveArtifacts: false });
console.log((await predict(own, X.slice(0, 2))).y_pred);
```

A function with arguments, exported as `change(x, params, info)`, transforms the rows without a fit.
A controller can also supply the following functions.

- `split(x, y, params, info)` returns an array of folds with `train` and `validation` row numbers from 0.
- `keep(state, x, y, info)` returns one boolean per row. Without `fit`, the state is the parameters.
  Set `metadataOnly: true` when the filter reads only `info.metadata` before the split.
- `transform(state, x, info)` also works under `sample_augmentation`. Use `info.seed` for each copy.

A fit receives group codes in `info.groups` and the spectral axis as `info.axis` (a pair of unit and
positions, or `null`). Declare a third argument on a prediction or transformation for the current
`sampleIds`, `metadata` and group names. Use `Number` for numeric columns stored as text.

In Node.js, `operator('ml-random-forest#RandomForestRegression', { nEstimators: 50 })` names a library
class directly. The `ml` package also exports `RandomForestClassifier`, `DecisionTreeRegression`,
`DecisionTreeClassifier`, `KNN` and `PCA`. Use the export name, as in `operator('ml#KNN', { k: 3 })`.

The model file keeps what `fit` returned: numbers, text, lists and objects. `ControllerFunctions` in the types
describes classes with their probabilities, several targets, weights of the rows, seeds and transformations. The
module [`nirs4all/classic-ml`](https://github.com/GBeurier/nirs4all-core/blob/main/docs/CLASSIC_ML_JS.md) has
adapters for the packages `ml`, `ml-random-forest` and `scikitjs`.

A `tuning` search scores a trial by the mean of its fold scores. Use the same
`storage` file and set `resume` to true to continue a search.

## Intervals, robustness and explanations

In the report from `robustness`, the reference and each scenario include
`sample_ids`, `point_predictions` and `intervals`.

```js
import { operator, run, predict, calibrate, predictCalibrated, robustness, robustnessRows, explain } from 'nirs4all';

const X = Array.from({ length: 40 }, (_, i) => Array.from({ length: 6 }, (_, j) => Math.sin(i * (j + 1) * 0.7) + 0.02 * i));
const y = X.map((row) => 2 * row[0] - row[2] + 0.1 * Math.sin(row[4] * 9));
const model = await run([{ model: operator('n4m:models.regularized.ridge', { alpha: 0.1 }) }], { X, y }, { saveArtifacts: false });

const fresh = { X: X.map((row) => row.map((value) => value * 1.01)), y, sampleIds: X.map((_, i) => `new${i}`) };
const calibration = await calibrate(model, fresh, { coverages: 0.8 });
const { intervals: [interval] } = await predictCalibrated(calibration, await predict(model, X.slice(0, 3)));
console.log(interval.lower, interval.upper);

const report = await robustness(model, fresh, { kind: 'spectral_offset', severity: 0.1 });
console.log((await robustnessRows(report)).length, 'rows');

const { attributions } = await explain(model, X.slice(0, 3));
```

Both `calibrate` and `robustness` also accept a function or an object with a `predict` method.
It runs in the caller, in Node.js or on a page. Core selects the partition before each call.
For example, a fitted model can use the rows of one partition and check for training samples.

```js
const data = { ...fresh, partition: 'test' };
const estimate = (X, { sampleIds, groups, metadata, numberedRows }) => X.map(([a, b, c]) => 2 * a - c);
const options = { partition: 'test', trainingIds: ['leaf1', 'leaf2'] };
const made = await calibrate(estimate, data, options);
const measured = await robustness(estimate, data, [{ kind: 'spectral_noise', severity: 0.05, seed: 7 }], options);
```

Return one number per row, a matrix with one column per target, or
`{ classes: ['a', 'b'], values: probabilities }` with one probability column per class.
When `numberedRows` is true the row numbers identify samples only inside this dataset.
The scans of one sample give one calibration score. Use `repetition` to name their metadata column.
Only a model with a recipe can use `structural_refit`.

## Other functions

| To | Functions |
| --- | --- |
| train again on new rows, or keep the fitted steps | `retrain(model, data, { mode: 'transfer' })`, `trainedOn` |
| see the rows after the fitted steps, or the columns of another instrument | `transform`, `trainingColumns` |
| cut new measured values into the classes of the training, for a score | `scoringTargets` |
| keep runs, experiments, intervals and reports | `createWorkspace`, `openWorkspace`, `workspace`, `saveExperiment`, `openExperiment`, `importWorkspace` |
| put intervals in the `.n4a` file of a model | `calibrate(file, data, { archive: true })` answers the bytes of a new file, also in a page |
| draw a chart | `chart(name, { result, file: 'chart.svg' })` |
| train on sources that some samples do not have | `runMultimodal` |
| call any command of Core | `command(name, options, record)`; `await command('help')` lists them |

On Node.js a chart step or `chart()` takes `renderer: operator('./draw.js#bars')` or `renderer: 'javascript:./draw.js#bars'`, an exported function of one description returning SVG or HTML text or `{ format, content }`.

Options have camelCase names, and the answers have the names that Core gives. Whole numbers above 2^53 are
`BigInt`, and `nativeJSON(answer)` gives the exact text of an answer.

## In a web page

The same functions run in the page, with Core and Methods compiled to WebAssembly. The page also installs
`@nirs4all/methods`, `dag-ml-wasm` and `@nirs4all/io-wasm`. `export` gives the bytes of the file, and `predict`,
`retrain` and `loadModel` read them.

In Node.js, `useWasm()` uses this form, without the program of Core:

```js
import { useWasm, operator, run, predict, export as save } from 'nirs4all';

useWasm();
const X = Array.from({ length: 20 }, (_, i) => [Math.sin(i), Math.cos(i), Math.sin(2 * i)]), y = X.map(([a, b]) => 2 * a - b);
const model = await run([{ model: operator('n4m:models.regularized.ridge', { alpha: 0.1 }) }], { X, y });
const bytes = await save(model);
const { y_pred: predicted } = await predict(bytes, X.slice(0, 2));
useWasm(false);
```

A page has no folders and starts no program. These need Node.js, and the message says so: workspaces, paths of
files, `runMultimodal`, and your own models named in a recipe. `chart(name, { result, format: 'svg' })` gives the
text of a picture. A page refuses custom renderers. Pass the description from `await chart(name, { result })` to a function in the page.
[Pipelines in a web page](https://github.com/GBeurier/nirs4all-core/blob/main/docs/browser-native-pipeline.md)
has more.

## Containers and the WebAssembly packages

The products of nirs4all also use these functions:

| To | Functions |
| --- | --- |
| read and write the members of a `.n4a` file, whole or in parts | `openN4aContainer`, `writeN4aContainer`, `writeN4aStream` |
| train, predict and train again from dataset records | `inspectN4aBytes`, `produceN4aNative`, `predictN4aNative`, `retrainN4aNative` |
| load the WebAssembly packages | `loadMethodsWasm`, `loadDagMlWasm`, `loadDagMlDataWasm`, `loadDataIoWasm`, `loadDatasetsWasm` |
| give a model of JavaScript to DAG-ML in a page | `createJsEstimatorController`, `createDagMlModelManifest`, `createDagMlNodeResult` |
| know what each language can do | `capabilityManifest` |

This writes a file that holds the model of another program, and reads it:

```js
import { openN4aContainer, writeN4aContainer, writeN4aStream } from 'nirs4all';

const { archiveBytes } = await writeN4aContainer(manifestJson, [{ path: 'payloads/model.bin', bytes: hostModelBytes }]);
const container = await openN4aContainer(archiveBytes);
const same = container.member('payloads/model.bin'); // the exact bytes
container.close();                                   // frees the memory of WebAssembly

// A File, a Blob or { size, read(offset, length) } stays where it is: only its parts are read.
const external = await openN4aContainer(file, { memoryBudgetBytes: 64n * 1024n * 1024n });
for await (const chunk of external.memberStream('payloads/model.bin')) consume(chunk);
await writeN4aStream(manifestJson, [{ path: 'payloads/model.bin', source: modelFile }], sink, { base: external });
external.close();
```

Core checks the size, the CRC and the SHA-256 of each part that it reads or writes. The last chunk of a stream
comes after this check, so keep the chunks aside until the loop ends without an error. When a write fails, `abort`
of the sink is called, and what it received must go. With `base`, the members that you do not give come from this
container. Core never runs what a container holds, and it sets no limit on its size: `memoryBudgetBytes` is yours.

## Tests

```sh
npm ci && npm run build:native   # needs wasm-pack
npm run test:js && npm run typecheck
bash tests/conformance/run.sh node      # the shared scenarios of all languages
bash tests/conformance/run.sh browser
```
