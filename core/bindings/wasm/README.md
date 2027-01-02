# nirs4all for JavaScript

`nirs4all` trains, compares and uses pipelines for near-infrared spectroscopy, in Node.js and in a web page.
It has the same functions as in Python, R and MATLAB. Core reads the recipe, makes the folds, chooses the best
variant, computes the scores and writes the files. JavaScript gives it the data and runs your own models.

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
import { operator, run, load_model } from 'nirs4all';

const X = Array.from({ length: 40 }, (_, i) => Array.from({ length: 6 }, (_, j) => Math.sin(i * (j + 1) * 0.7) + 0.02 * i));
const y = X.map((row) => 2 * row[0] - row[2] + 0.1 * Math.sin(row[4] * 9));
const recipe = [
  operator('n4m:preprocessing.scaling.standard_scale'),
  { split: 'n4m:splitters.spxy_fold', params: { n_splits: 4 } },
  { model: operator('n4m:models.pls.pls_regression', { n_components: 3 }) }];

const result = await run(recipe, { X, y }, { save_artifacts: false });
console.log(result.best.name, 'has the RMSE', await result.best.score('cv.rmse'));

await result.export('model.n4a');
const model = await load_model('model.n4a');
const predictions = await model.predict(X.slice(0, 3), { sample_ids: ['a', 'b', 'c'] });
console.log(await predictions.predicted);
```

The other languages read `model.n4a` too. `NaN` is a missing value, and text in `y` makes a classification. A
dataset can also have `sample_ids`, `metadata`, `groups`, `wavelengths`, several sources and your own `folds`: see
`DatasetOptions` in the types of the package. In Node.js it can be a file, a folder or a configuration:
`run(recipe, { X: 'wheat.csv', target: 'protein' })`. See
[datasets and folds](https://github.com/GBeurier/nirs4all/blob/main/core/docs/datasets_and_folds.md).

The option `progress` is a function that receives each finished task, with `folds_done` and `folds_total`. In a
search, `tuning.progress_callback` receives the finished trials, and `false` stops the search. An error of these
functions stops the run too.

`run` keeps its results in a workspace, the folder that `await get_active_workspace()` names. `save_artifacts: false`
keeps them out of it: they are then in a temporary folder, until `result.close()` or the end of the program.

## Read the results

`run` gives a `Results`. What you read is a question to Core, so it is a promise. `best`, its fields, `warnings`,
`notices` and `random_state` are there at once. `filter`, `sort` and `top` give a new selection, without a question.

```js
import { operator, run, predictions, open_results } from 'nirs4all';

const X = Array.from({ length: 40 }, (_, i) => Array.from({ length: 6 }, (_, j) => Math.sin(i * (j + 1) * 0.7) + 0.02 * i));
const y = X.map((row) => 2 * row[0] - row[2] + 0.1 * Math.sin(row[4] * 9)), sample_ids = X.map((_, i) => `leaf ${i}`);
const ridges = [{ split: 'kfold', params: { n_splits: 4 } },
  { model: { class: 'n4m:models.regularized.ridge' }, _range_: [1, 3], param: 'alpha' }];
const result = await run(ridges, { X, y, sample_ids }, { save_artifacts: false });

// Results: everything that the run gave.
const { columns } = await result.fold_samples;

// Models: a selection. Loop on it, or ask for a table.
for await (const model of result.models.sort('cv.rmse')) console.log(model.name, model.params.alpha);
const table = await result.models.filter({ params: { alpha: { min: 2 } } }).table(['name', 'params.alpha', 'cv.rmse']);
for (const row of table) console.log(row['params.alpha'], row['cv.rmse']);

// Model: its fields, its scores and its predictions.
const { best } = result;
console.log(best.params, await best.score('cv.r2'), (await best.folds()).rows, 'folds');

// Predictions: columns with one value for each sample, and the scores of these rows.
const held = best.predictions('cv'), first = held.filter({ sample_ids: ['leaf 0', 'leaf 1', 'leaf 2'] });
console.log(await first.predicted, await first.residuals, await first.score('mae'));

// A metric of yours is a function, or an object with a function `score`. A recipe takes it in `selection.metric` too.
const largest = (measured, predicted) => Math.max(...measured.map((value, row) => Math.abs(value - predicted[row])));
console.log(await best.score(largest, 'cv'));
// For classes it reads numbers, from 0 in the order of `classes`, and a fourth argument has the names in `class_names[0]`.

// The predictions of another program stand beside the models, by the names of the samples.
const other = await predictions(y.map((value) => value + 0.5), { sample_ids, name: 'laboratory' });
const all = await result.add(other, { partition: 'cv' });
console.log(await all.models.sort('cv.rmse').table(['name', 'cv.rmse']));

await result.save('wheat');
const again = await open_results('wheat');
```

A table has `columns`, lists of the same length by their names, and `rows`, their length. A loop on it gives one record
for each line. A column of numbers is a `Float64Array`, where a missing one is `NaN`. A missing text is `null`.

The arguments of a method go in their order, or in one record at the end: `top(5, { each: 'dataset' })` and
`top({ n: 5, each: 'dataset' })` are the same.

- A score has the name `{partition}.{metric}`, as `test.rmse`. `cv_mean.rmse` is the mean of the folds.
- `compare`, `summary`, `consensus`, `scores`, `folds`, `sample_errors` and `report` of `Models` are other tables.
- `save('table.csv')` of `Models` or `Predictions` writes a table. The suffix is csv, parquet, md, tex, html or json.
- `chart('measured_predicted', 'chart.svg')` of `Models`, `Model` or `Predictions` draws one.
- `result.save('wheat.zip')` writes one file, and `result.save('wheat.html')` a page to read.
- `predict` keeps the measured values of a dataset, so the scores are there. `with_measured` adds values that come later.
- `run` with `keep_models: 'all'` keeps the models of the folds: `predict(rows, { predictor: 'average' })` uses them.

A model file holds the model, its recipe and its scores, without the samples of the laboratory. The option `contents` of
`export` chooses more or less: `'results'`, `'all'`, a list of parts, or a record such as `{ predictions: ['test'] }`.

## Keep runs in a workspace

```js
import { create_workspace, operator, run } from 'nirs4all';

const X = Array.from({ length: 20 }, (_, i) => [Math.sin(i), Math.cos(i), Math.sin(2 * i)]), y = X.map(([a, b]) => 2 * a - b);
const recipe = [{ model: operator('n4m:models.regularized.ridge', { alpha: 0.1 }) }];
const space = await create_workspace('harvest');
await space.add(await run(recipe, { X, y }, { save_artifacts: false }), 'wheat');
await space.save_recipe('ridge', recipe, { tags: ['first'] });

const stored = await space.results({ project: 'wheat' });
console.log(await stored.best.score(), await space.find_recipes({ tags: 'first' }));
await space.export('harvest.n4a');
```

## Select and edit rows

```js
import { dataset, rows, x, add_metadata_column, declare } from 'nirs4all';

let data = await dataset([[1, 3], [2, 4], [3, 5], [4, 6]], [1.2, 1.2, 3.2, 3.2], { metadata: { site: ['A', 'A', 'B', 'B'] } });
data = await add_metadata_column(data, 'plant', ['p', 'p', 'q', 'q']);
data = await declare(data, { repetition: 'plant' });
const which = { partition: 'train', plant: 'q' };
console.log((await rows(data, which)).position);  // [2, 3]
console.log(await x(data, which));                // [[3, 5], [4, 6]]
```

All conditions must hold. Use a list for alternatives or `'1..3'` for a closed numeric range.
`rows` returns columns named `position`, `sample`, `partition`, `origin` and `augmentation`.
Positions start at zero. Pass `false` as the third argument to omit copies. The same selection
works with `x`, `y` and `metadata`. Use `x_rows(data, ['s3', 's1'])` to take spectra in the order of the ids.
Use `metadata_numeric` for label or one-hot encoding,
`get_tag` for marks, and `bands`, `signal_type` and `dataset_summary` to inspect a dataset.

Each edit returns a dataset you can pass to `run` or `predict`. Append rows with `add_samples`,
`add_targets` and `add_metadata`, mark copies with `augment_samples`, or use `update_metadata`,
`set_tag`, `remove_tag` and `set_folds`. With `declare` you can set `repetition`, `aggregate`, `groups`,
`independent_unit_ids`, `identity`, `task_type`, `signal_type` and `header_unit`.
When you list the folds of a repeated cross-validation, give each fold `metadata: { repetition: n }`, with n from 0.

`average_scans()` of `Models`, `Model` or `Predictions` joins the scans of each declared sample before the scores.
To choose a metadata column and override the run's settings, write for example
`result.models.average_scans('leaf', { method: 'median', exclude_outliers: true })`.
`score_on('sample')` counts the scores that the run has by sample, and `score_on('scan')` those of each scan.

## Compare variants and search parameters

```js
import { operator, run, expand_recipe } from 'nirs4all';

const X = Array.from({ length: 40 }, (_, i) => Array.from({ length: 6 }, (_, j) => Math.sin(i * (j + 1) * 0.7) + 0.02 * i));
const data = { X, y: X.map((row) => 2 * row[0] - row[2] + 0.1 * Math.sin(row[4] * 9)) };
const folds = { split: 'n4m:splitters.spxy_fold', params: { n_splits: 4 } };

const variants = [folds, { _range_: [1, 4], param: 'n_components', model: operator('n4m:models.pls.pls_regression') }];
console.log((await expand_recipe(variants)).total, 'variants');
const compared = await run(variants, data, { save_artifacts: false });
for await (const model of compared.models.top(2)) console.log(model.params.n_components, 'components: RMSE', await model.score('cv.rmse'));

const search = [folds, { model: operator('n4m:models.regularized.ridge', { alpha: 1 }),
  finetune_params: { n_trials: 10, model_params: { alpha: ['float', 0.01, 10] } } }];
const found = await run(search, data, { random_state: 3, save_artifacts: false });
console.log('alpha', found.best.params.alpha, 'after', (await found.searches).rows, 'trials');
```

`await get_keyword_registry()` lists the words of the recipe language.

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
  { model: operator('./my-ridge.mjs#myRidge', { alpha: 0.1 }) }], { X, y }, { save_artifacts: false });
console.log(await (await predict(own, X.slice(0, 2))).predicted);
```

A function with arguments, exported as `change(x, params, info)`, transforms the rows without a fit.
A controller can also supply the following functions.

- `split(x, y, params, info)` returns an array of folds with `train` and `validation` row numbers from 0.
- `keep(state, x, y, info)` returns one boolean per row. Without `fit`, the state is the parameters.
  Set `metadata_only: true` when the filter reads only `info.metadata` before the split.
- `transform(state, x, info)` also works under `sample_augmentation`. Use `info.seed` for each copy.

A fit receives group codes in `info.groups` and the spectral axis as `info.axis` (a pair of unit and
positions, or `null`). Declare a third argument on a prediction or transformation for the current
`sample_ids`, `metadata` and group names. Use `Number` for numeric columns stored as text.

In Node.js and in a page, `operator('ml-random-forest#RandomForestRegression', { nEstimators: 50 })` names a library
class directly. The `ml` package also exports `RandomForestClassifier`, `DecisionTreeRegression`,
`DecisionTreeClassifier`, `KNN` and `PCA`. The k-NN classifier stores the training rows. Give consent in the
step with `{ model: operator('ml-knn', { k: 3 }), allow_training_rows_in_artifact: true }`.
Declare `retains_training_rows: true` on a controller that keeps those rows too.

The model file keeps what `fit` returned: numbers, text, lists and objects. `ControllerFunctions` in the types
describes classes with their probabilities, several targets, weights of the rows, seeds and transformations. The
module [`nirs4all/classic-ml`](https://github.com/GBeurier/nirs4all/blob/main/core/docs/CLASSIC_ML_JS.md) has
adapters for the packages `ml`, `ml-random-forest` and `scikitjs`.

A `tuning` search scores a trial by the mean of its fold scores. Use the same
`storage` file and set `resume` to true to continue a search.

## Intervals, robustness and explanations

In the report from `robustness`, the reference and each scenario include
`sample_ids`, `point_predictions` and `intervals`.

```js
import { operator, run, predict, calibrate, predict_calibrated, robustness, robustness_rows, explain } from 'nirs4all';

const X = Array.from({ length: 40 }, (_, i) => Array.from({ length: 6 }, (_, j) => Math.sin(i * (j + 1) * 0.7) + 0.02 * i));
const y = X.map((row) => 2 * row[0] - row[2] + 0.1 * Math.sin(row[4] * 9));
const model = await run([{ model: operator('n4m:models.regularized.ridge', { alpha: 0.1 }) }], { X, y }, { save_artifacts: false });

const fresh = { X: X.map((row) => row.map((value) => value * 1.01)), y, sample_ids: X.map((_, i) => `new${i}`) };
const calibration = await calibrate(model, fresh, { coverages: 0.8 });
const { columns: { lower, upper } } = await (await predict_calibrated(calibration, await predict(model, X.slice(0, 3)))).intervals;
console.log(lower, upper);

const report = await robustness(model, fresh, { kind: 'spectral_offset', severity: 0.1 });
console.log((await robustness_rows(report)).length, 'rows');

const { attributions } = await explain(model, X.slice(0, 3));
const { values, axis } = await explain(model, X, { method: 'coefficients' });
```

For one native regressor, `coefficients`, `selectivity_ratio` and (for PLS) `vip` give one value per
feature or group. Use `spectral` to plot them. Affine slopes refer to measured bands. The other
profiles use model inputs and keep the wavelength axis only if every step preserves column positions.
With non-affine preprocessing, `coefficients` gives standardized slopes.

Both `calibrate` and `robustness` also accept a function or an object with a `predict` method.
It runs in the caller, in Node.js or on a page. Core selects the rows before each call, using the same selector as `rows`.
For example, a fitted model can use the rows of one partition and check for training samples.

```js
const data = { ...fresh, partition: 'test' };
const estimate = (X, { sample_ids, groups, metadata, numbered_rows }) => X.map(([a, b, c]) => 2 * a - c);
const options = { selector: { partition: 'test' }, training_ids: ['leaf1', 'leaf2'] };
const made = await calibrate(estimate, data, options);
const measured = await robustness(estimate, data, [{ kind: 'spectral_noise', severity: 0.05, random_state: 7 }], options);
```

Return one number per row, a matrix with one column per target, or
`{ classes: ['a', 'b'], values: probabilities }` with one probability column per class.
When `numbered_rows` is true the row numbers identify samples only inside this dataset.
The scans of one sample give one calibration score. Use `repetition` to name their metadata column.
Only a model with a recipe can use `structural_refit`.

## Other functions

| To | Functions |
| --- | --- |
| train again on new rows, or keep the fitted steps | `retrain(model, data, { mode: 'transfer' })`, `trained_on` |
| see the rows after the fitted steps, or the columns of another instrument | `transform`, `training_columns` |
| open, copy or read a workspace | `open_workspace`, `import_workspace`, `workspace(path, operation, fields)` |
| keep intervals and reports in a workspace | `save_workspace_calibrated_result`, `save_workspace_robustness_report` |
| put intervals in the `.n4a` file of a model | `calibrate(file, data, { archive: true })` answers the bytes of a new file, also in a page |
| compare preprocessings | `await compare_preprocessings(raw, preprocessed, { neighbors: 5 })` |
| preview the fold assignments before training | `(await chart('folds', { dataset: data, pipeline: recipe, random_state: 7 })).folds` |
| draw a chart of a dataset or of an explanation | `chart(name, { dataset, file: 'chart.svg' })`, `chart('spectral', { explanation })` |
| show the rows that a run left out | `chart('exclusion_chart', { dataset, results })` |
| call any command of Core | `command(name, options, record)`; `await command('help')` lists them |

In `compare_preprocessings`, `raw` holds one matrix per dataset name and `preprocessed` holds one such
collection per preprocessing name. Keep the samples in the same order. Both `components` and `neighbors`
default to 10. Each dataset needs more than twice as many rows as neighbours. The `summary` ranks
the mean fraction of the raw distance removed. Choose `centroid_improvement` (default) or
`spread_improvement` as `metric`. A zero raw distance has no ratio. Pass the answer to `chart`
as `explanation` for `preprocessing_planes`, `preprocessing_measures` or `dataset_distances`.

On Node.js a chart step or `chart()` takes `renderer: operator('./draw.js#bars')` or `renderer: 'javascript:./draw.js#bars'`, an exported function of one description returning SVG or HTML text or `{ format, content }`.

Options and result fields use snake_case. Whole numbers above 2^53 are
`BigInt`, and `native_json(answer)` gives the exact text of an answer.

## Predict with an ONNX neural network

Use `onnx-neural-regression@1` for an existing float32 regression network with embedded
weights, a dynamic batch dimension and ONNX opset 18. The graph can center and scale
features before the hidden Gemm/ReLU layers and the final Gemm. Core validates the
graph and stores its exact bytes in a `.n4a` file. Writing and inspection need only
the Core WASM bridge. For prediction, install `onnxruntime-web` separately and pass
it explicitly. The session uses the WASM execution provider.

```js
import { write_onnx_neural, inspect_onnx_neural, predict_onnx_neural } from 'nirs4all';
import * as ort from 'onnxruntime-web';

// graph is a Uint8Array containing a five-input, two-target model.
const archive = await write_onnx_neural(graph, {
  feature_names: ['a', 'b', 'c', 'd', 'e'], target_names: ['y1', 'y2'],
  input_representation: 'raw', output_representation: 'original',
});
const info = await inspect_onnx_neural(archive);
const result = await predict_onnx_neural(archive, {
  values: Float64Array.of(1, 2, 3, 4, 5), shape: [1, 5], sample_ids: ['s9'],
  feature_names: ['a', 'b', 'c', 'd', 'e'], input_representation: 'raw',
}, { ort });
console.log(info.graph_sha256, result.target_names, result.shape, result.values);
```

For a list of rows, use the same archive with `predict`. The `Predictions` have one column for each target.

```js
import { predict } from 'nirs4all';

const rows = await predict(archive, {
  profile: 'onnx-neural-regression@1', X: [[1, 2, 3, 4, 5]], sample_ids: ['s9'],
  feature_names: ['a', 'b', 'c', 'd', 'e'], input_representation: 'raw',
}, { ort });
console.log(await rows.predicted);
```

Supply feature names in the physical column order of the input matrix. Core rejects
a different order or representation. The typed-array function `predict_onnx_neural`
accepts Float64Array or Float32Array and returns a flat row-major Float32Array.
Prefer Float64Array for raw spectra. When `info.input_dtype` is `float64`, the graph
centers and scales the raw features before conversion to float32. Supplying
already rounded inputs can discard small differences between spectra.
The separate `write_onnx_linear`, `inspect_onnx_linear` and `predict_onnx_linear`
functions accept the linear profile and use the same calling conventions.

## In a web page

The same functions run in the page, with Core and Methods compiled to WebAssembly. The page also installs
`@nirs4all/methods`, `dag-ml-wasm` and `@nirs4all/io-wasm`. `export` gives the bytes of the file, and `predict`,
`retrain` and `load_model` read them.

A page can pass a `File` or `{ name, bytes }` with a `Uint8Array` to `dataset`. IO reads a single file or a list
such as `await dataset([xFile, yFile])`. A configuration names the supplied files, as in
`await dataset({ train_x: 'Xcal.csv', train_y: 'Ycal.csv' }, null, { files: [xFile, yFile] })`.
Use `rows` and the same edits as for arrays.
Set the same `name` on a page and in Node.js because the inferred name can include the folder in Node.js
and is part of the training identity.

In Node.js, `use_wasm()` uses this form, without the program of Core:

```js
import { use_wasm, operator, run, predict, export as save } from 'nirs4all';

use_wasm();
const X = Array.from({ length: 20 }, (_, i) => [Math.sin(i), Math.cos(i), Math.sin(2 * i)]), y = X.map(([a, b]) => 2 * a - b);
const model = await run([{ model: operator('n4m:models.regularized.ridge', { alpha: 0.1 }) }], { X, y });
const bytes = await save(model);
const predicted = await (await predict(bytes, X.slice(0, 2))).predicted;
use_wasm(false);
```

A page loads the modules of the recipe before the first fit. Install the ml.js packages you name
and make them available through your bundler or import map. A relative path such as
`./my-ridge.mjs#myRidge` starts at the page URL. Only run recipes and models you trust.

You can also give the page a controller or a class by name with
`use_wasm({ operators: { MyModel } })` and use `operator('MyModel', params)` in a recipe.
Each fit constructs `new MyModel(params)` and calls `fit(x, y, params, info)`. Write the fitted
values in the public fields of the instance. Its `predict(x, info)` or `transform(x, info)`
receives the same form of rows as a controller. These methods must be synchronous on a page, and so must a function that
makes a controller: Core calls it again for each fit, so its variables start new each time.

Give the same operators to the page that predicts with `await load_model(bytes)`.
The fitted state holds finite numbers, text, full lists and plain objects: a page refuses a `Map`, a typed array or a
function, which JSON would change. A Node.js controller can save them with the serializer of Node.js, which only Node.js reads.

Workspaces and paths of data files need Node.js. A page has no folder, so `await result.save()` gives the bytes of each
file by its name, which `open_results` reads, and `save('wheat.html')` those of a page to read. A page writes no zip file.
`chart(name, { format: 'svg' })` of the results gives the text of a picture. A page refuses custom renderers. Pass the
description from `await result.best.chart(name)` to a function in the page.
[Pipelines in a web page](https://github.com/GBeurier/nirs4all/blob/main/core/docs/browser-native-pipeline.md)
has more.

## Containers and the WebAssembly packages

The products of nirs4all also use these functions:

| To | Functions |
| --- | --- |
| read and write the members of a `.n4a` file, whole or in parts | `open_n4a_container`, `write_n4a_container`, `write_n4a_stream` |
| load the WebAssembly packages | `load_methods_wasm`, `load_dag_ml_wasm`, `load_dag_ml_data_wasm`, `load_data_io_wasm`, `load_datasets_wasm` |
| give a model of JavaScript to DAG-ML in a page | `create_js_estimator_controller`, `create_dag_ml_model_manifest`, `create_dag_ml_node_result` |

This writes a file that holds the model of another program, and reads it:

```js
import { open_n4a_container, write_n4a_container, write_n4a_stream } from 'nirs4all';

const { archive_bytes } = await write_n4a_container(manifest_json, [{ path: 'payloads/model.bin', bytes: hostModelBytes }]);
const container = await open_n4a_container(archive_bytes);
const same = container.member('payloads/model.bin'); // the exact bytes
container.close();                                   // frees the memory of WebAssembly

// A File, a Blob or { size, read(offset, length) } stays where it is: only its parts are read.
const external = await open_n4a_container(file, { memory_budget_bytes: 64n * 1024n * 1024n });
for await (const chunk of external.member_stream('payloads/model.bin')) consume(chunk);
await write_n4a_stream(manifest_json, [{ path: 'payloads/model.bin', source: modelFile }], sink, { base: external });
external.close();
```

Core checks the size, the CRC and the SHA-256 of each part that it reads or writes. The last chunk of a stream
comes after this check, so keep the chunks aside until the loop ends without an error. When a write fails, `abort`
of the sink is called, and what it received must go. With `base`, the members that you do not give come from this
container. Core never runs what a container holds, and it sets no limit on its size: `memory_budget_bytes` is yours.

## Tests

```sh
npm ci && npm run build:native   # needs wasm-pack
npm run test:js && npm run typecheck
bash tests/conformance/run.sh node      # the shared scenarios of all languages
bash tests/conformance/run.sh browser
```

## Shared names

Core lists the functions, arguments and defaults in `conformance/api.yaml`. Use snake_case for options and result fields.
A selector holds all conditions. A metadata column can therefore have the same name as an option.
For example, given spectra `X`, targets `y`, sample names `ids` and a recipe, select only original training rows as follows.

```js
const data = await n4a.dataset(X, y, { sample_ids: ids });
const selected = await n4a.rows(data, { partition: 'train' }, false);
const result = await n4a.run(recipe, data, { random_state: 7 });
console.log(result.best.run, selected.sample);
```
