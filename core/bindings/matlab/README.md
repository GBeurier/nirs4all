# nirs4all for MATLAB and Octave

`+nirs4all` trains, compares and uses pipelines for near-infrared spectroscopy. It is the MATLAB and Octave
form of the same functions as in Python, R and JavaScript. The program of `nirs4all-core` reads the recipe,
makes the folds, chooses the best variant, computes the scores and writes the files. Octave gives it the data
and runs your own models.

The tests run in Octave. MATLAB has the same source files, and no test has run in it yet.

## Install

Download `nirs4all-matlab-octave-<version>.zip` from the
[releases](https://github.com/GBeurier/nirs4all-core/releases), and add the folder `nirs4all` that it holds to
the path. In a checkout of the sources, the folder is `bindings/matlab`.

```matlab
addpath('/path/to/nirs4all')
```

The package needs two files of the same release, named by environment variables:

- `NIRS4ALL_CORE_CLI`: the program `nirs4all-core-archive`. With Rust:
  `cargo install nirs4all --version '~0.11' --locked --bin nirs4all-core-archive`;
- `N4M_LIBRARY_PATH`: the library `libn4m` of [nirs4all-methods](https://github.com/GBeurier/nirs4all-methods).
  The Python package `nirs4all-methods` holds it in `n4m/lib`.

Octave warns that `workspace.m` shadows a built-in function. The warning has no effect:
`warning('off', 'Octave:shadowed-function')` hides it.

## A first model

```matlab
rand('state', 1); X = rand(40, 6); y = X(:, 1) - 0.5 * X(:, 3) + 0.01 * rand(40, 1);
folds = struct('split', 'n4m:splitters.spxy_fold', 'params', struct('n_splits', 4));
recipe = {nirs4all.operator('n4m:preprocessing.scaling.standard_scale'), folds, ...
    struct('model', nirs4all.operator('n4m:models.pls.pls_regression', 'n_components', 3))};

result = nirs4all.run(recipe, struct('X', X, 'y', y), 'save_artifacts', false);
fprintf('RMSE in cross-validation: %g\n', result.best.score('cv.rmse'));

result.export('model.n4a');
prediction = nirs4all.predict('model.n4a', X(1:3, :), 'sample_ids', {'a', 'b', 'c'});
prediction.predicted
```

The other languages read `model.n4a` too. `NaN` is a missing value, and a cell of text for `y` makes a
classification. `help nirs4all.dataset` lists what a dataset can hold: sample names, metadata, groups,
wavelengths, several sources, your own folds. The dataset can also be a file, a folder or a configuration:
`nirs4all.run(recipe, struct('X', 'wheat.csv', 'target', 'protein'))`. See
[datasets and folds](https://github.com/GBeurier/nirs4all/blob/main/core/docs/datasets_and_folds.md).

The option `progress` is a function that receives each finished task, with `folds_done` and `folds_total`. In a
search, `tuning.progress_callback` receives the finished trials, and answers `false` to stop the search. An
error of these functions stops the run too. Both need Octave: MATLAB does not give the lines of a running program.

`nirs4all.run` keeps its results in a workspace, the folder that `nirs4all.get_active_workspace()` names.
`'save_artifacts', false` keeps them in memory only.

## Results

`result` has the models, and each model its scores and its predictions:

```matlab
result.models.table('columns', {'name', 'cv.rmse'})
errors = result.best.predictions('cv').residuals;
later = prediction.with_measured([0.1; 0.2; 0.3]);
later.score('rmse')

paper = nirs4all.predictions([1.9; 3.2], 'sample_ids', {'a', 'b'}, 'measured', [2; 3], 'name', 'paper');
paper.score('rmse')

folder = result.save('my_results');
again = nirs4all.open_results(folder);
again.best.name
```

| Object | From | Members |
| --- | --- | --- |
| results | `run`, `retrain`, `open_results`, `workspace.results()` | `best`, `models`, `runs`, `failures`, `searches`, `fold_samples`, `warnings`; `add` for the predictions of another program, `join`, `save`, `export` |
| models | `result.models` | `filter`, `sort`, `top`, `score_on` and `average_scans` select; `table`, `predictions`, `scores`, `compare`, `summary`, `report` and `chart` answer. `models(1)` is the first one |
| a model | `result.best`, `models(1)`, `load_model` | `name`, `params`, `steps`, `classes`; `score`, `predictions`, `folds`, `predict`, `explain`, `retrain`, `export`, `export_model` |
| predictions | `predictions` of a model, `predict`, `nirs4all.predictions` | `sample_ids`, `measured`, `predicted`, `residuals`, `probabilities`; `filter`, `average_scans`, `with_measured`, `score`, `table`, `save`, `chart` |
| workspace | `open_workspace`, `create_workspace` | `results`, `add`, `save_recipe`, `recipe`, `save_predictions`, `load_predictions`, `projects`, `merge`, `backup`, `export` |
| a dataset | `dataset`, and the functions that change one, as `add_samples` | `record`, its JSON text in the form `nirs4all.dataset.v4`. `rows`, `x`, `y`, `metadata`, `bands` and `dataset_summary` read it |

`help nirs4all.internal.Results` lists the members of the first one, and the same for `Models`, `Model`,
`Predictions`, `Workspace` and `Dataset`. A table is a struct with one field for each column in Octave, and a `table` in MATLAB.
Octave reads a name with a point as `rows.('cv.rmse')`. Positions count from one.

Calls follow each other after a method, as in `result.models.top(3).table()`. Octave refuses this right after a
function of the package: put the answer of `nirs4all.run(...)` in a variable first.

With repeated scans, `result.models.average_scans().sort().table()` ranks the models on one prediction for each
sample. Its options are `by`, a metadata column, `method`, such as `'median'`, and `exclude_outliers`.
`score_on('unit', 'scan')` counts each scan.

A metric can be yours, in a score and in the choice of a variant: a function of the measured and the predicted
values, or an object with a method `score`. It reads a class as its number, from 0 in the order of `classes`.
A third argument receives the names in `info.class_names`, a list for each target: `info.class_names{1}(measured + 1)`.

```matlab
largest = @(measured, predicted) max(abs(measured - predicted));
result.best.score(largest)
chosen = nirs4all.run(recipe, struct('X', X, 'y', y), 'save_artifacts', false, ...
    'selection', struct('metric', largest, 'direction', 'minimize'));
```

## Compare variants and search parameters

The words of the recipe language, as `_range_`, are no field names of MATLAB. Write such a recipe as JSON text, or
in a JSON or YAML file:

```matlab
split = '{"split": "n4m:splitters.spxy_fold", "params": {"n_splits": 4}}';
recipe = ['[' split ', {"_range_": [1, 4], "param": "n_components", ' ...
    '"model": {"class": "n4m:models.pls.pls_regression", "params": {}}}]'];
compared = nirs4all.run(recipe, struct('X', X, 'y', y), 'save_artifacts', false);
compared.models.top(2).table('columns', {'params.n_components', 'cv.rmse'})

search = ['[' split ', {"model": {"class": "n4m:models.regularized.ridge", "params": {"alpha": 1}}, ' ...
    '"finetune_params": {"n_trials": 10, "model_params": {"alpha": ["float", 0.01, 10]}}}]'];
found = nirs4all.run(search, struct('X', X, 'y', y), 'random_state', 3, 'save_artifacts', false);
found.best.params.alpha
```

`nirs4all.expand_recipe(recipe)` lists the variants without a run, and `nirs4all.get_keyword_registry()` the words
of the language.

## Your own models

Write a function that returns a controller, and put it on the path. Save this one as `my_ridge.m`:

```matlab
function made = my_ridge()
made = nirs4all.controller('fit', @learn, 'predict', @(state, x) x * state, 'params', struct('alpha', 1));
end
function state = learn(x, y, params)
state = (x.' * x + params.alpha * eye(size(x, 2))) \ (x.' * y);
end
```

A recipe names it. Core calls it for each fold, with the rows of this fold only:

```matlab
own = nirs4all.run({folds, struct('model', nirs4all.operator('my_ridge', 'alpha', 0.1))}, struct('X', X, 'y', y), ...
    'save_artifacts', false);
own.export('own.n4a');
prediction = nirs4all.predict('own.n4a', X(1:3, :));
```

The file keeps the fitted state. Another session reads it with `my_ridge.m` on its path. A recipe of Python or R names
this model `octave:my_ridge`. `help nirs4all.controller` describes classes with their probabilities, several targets,
weights of the rows, seeds and transformations.

In Octave a recipe can also use a named handle such as `@my_ridge`. A file with a function of one
matrix is a transformation, and a class with a constructor without arguments can return its controller
from `controller()`. Keep fitted state in numbers, text, structs or cells. For a model of the statistics
package, load the package in the function and keep the coefficients or the library's saved model.

- `split(x, y, params, info)` returns a cell array of structs with `train` and `validation` row numbers from 1.
- `keep(state, x, y, info)` returns a logical column. Without `fit`, the state is the parameters.
  Use `'metadata_only', true` for a filter that reads only `info.metadata` before the split.
- A transformation under `sample_augmentation` makes copies of training rows with a seed per copy.

A fit gets `info.groups` and `info.axis` (a cell with the unit and positions when known).
A prediction or transformation can take `info` as its third argument for `sample_ids`, `metadata`
and, when present, `group_names`. The host program is Octave even when MATLAB starts the run.

A `tuning` search scores a trial by the mean of its fold scores. Use the same
`storage` file and set `resume` to true to continue a search.

## Intervals, robustness and explanations

In the report from `robustness`, the reference and each scenario include
`sample_ids`, `point_predictions` and `intervals`.

```matlab
fresh = struct('X', X + 0.01 * rand(40, 6), 'y', y, 'sample_ids', {arrayfun(@(i) sprintf('new%d', i), 1:40, 'UniformOutput', false)});
calibration = nirs4all.calibrate(result, fresh, 'coverages', 0.8);
prediction = nirs4all.predict_calibrated(calibration, nirs4all.predict(result, X(1:3, :)));
intervals = prediction.intervals; [intervals.lower, intervals.upper]

report = nirs4all.robustness(result, fresh, struct('kind', 'spectral_offset', 'severity', 0.1));
rows = nirs4all.robustness_rows(report);

explained = nirs4all.explain(result, X(1:3, :));
size(explained.attributions)
profile = nirs4all.explain(result, X, 'method', 'coefficients');
disp(profile.values)
```

For one native regressor, `coefficients`, `selectivity_ratio` and (for PLS) `vip` give one value per
feature or group. Use `spectral` to plot them. Affine slopes refer to measured bands. The other
profiles use model inputs and keep the wavelength axis only if every step preserves column positions.
With non-affine preprocessing, `coefficients` gives standardized slopes.

## Other functions

| To | Functions |
| --- | --- |
| train again on new rows: the whole recipe, one model alone, or its last step | `retrain(model, data, 'mode', mode)` with `'full'`, `'model'` or `'transfer'`; `trained_on` |
| see the rows after the fitted steps, or the columns of another instrument | `transform`, `training_columns` |
| score predictions with values that were measured later | `prediction.with_measured(y)` |
| keep results and models in a folder or in a `.zip` file | `result.save(path)`, `open_results` |
| keep runs, recipes, intervals and reports of a project | `create_workspace`, `open_workspace`, `import_workspace`, `workspace` |
| write the fitted model alone, in a `.mat` file for a model of yours | `own.export_model('mine.mat')` |
| compare preprocessings | `nirs4all.compare_preprocessings(raw, preprocessed, 'neighbors', 5)` |
| draw a chart of results, of a dataset or of an explanation | `result.best.chart('measured_predicted', 'file', 'chart.svg')`, `chart(name, 'dataset', data)`, `chart(name, 'explanation', explained)`, `chart('exclusion_chart', 'dataset', data, 'results', result)` |
| call any command of Core | `command(name, options, record)`; `disp(nirs4all.command('help'))` lists them |

In `compare_preprocessings`, `raw` holds one matrix per dataset name and `preprocessed` holds one such
collection per preprocessing name. Keep the samples in the same order. Both `components` and `neighbors`
default to 10. Each dataset needs more than twice as many rows as neighbours. The `summary` ranks
the mean fraction of the raw distance removed. Choose `centroid_improvement` (default) or
`spread_improvement` as `metric`. A zero raw distance has no ratio. Pass the answer to `chart`
as `explanation` for `preprocessing_planes`, `preprocessing_measures` or `dataset_distances`.

In Octave a chart step or `nirs4all.chart` takes a `renderer` such as `@my_draw` or `octave:my_draw`, a function of one description returning SVG text, a figure handle or a struct with `format` and `content`.

`help nirs4all.<name>` describes each function. The numbers of an answer are doubles, so whole numbers above
2^53 are rounded: `nirs4all.native_json(answer)` gives the exact text of an answer that is a struct.

## Tests

```sh
export NIRS4ALL_CORE_CLI=... N4M_LIBRARY_PATH=...
for name in api values datasets objects given_predictions controllers functions workspaces page_examples; do
  octave --quiet --eval "addpath('bindings/matlab', 'bindings/matlab/tests'); $name"
done
bash bindings/matlab/tests/conformance/run.sh   # the shared scenarios of all languages
```

## Shared names

Core lists the functions, arguments and defaults in `conformance/api.yaml`. Use snake_case for options and result fields.
A selector holds all conditions. A metadata column can therefore have the same name as an option.
For example, name the rows, then select only the original training rows.

```matlab
ids = arrayfun(@(i) sprintf('scan%d', i), 1:numel(y), 'UniformOutput', false);
data = nirs4all.dataset(X, y, 'sample_ids', ids);
% Use the same selector in calibrate and robustness with the option 'selector'.
selected = nirs4all.rows(data, struct('partition', 'train'), false);
result = nirs4all.run(recipe, data, 'random_state', 7);
disp(result.best.run);
```
