# Datasets and folds in every language

## Read a dataset

One request gives the dataset of a run, whatever the language. IO has the rules, and Core has the
command `dataset`.

```sh
nirs4all-core-archive dataset --input request.json --output dataset.json
```

The request has `input` or `matrices`:

```json
{"input": "wheat.csv", "target": "protein"}
```

```json
{
  "matrices": [[[0.1, 0.2], [0.3, null], [0.2, 0.4], [0.5, 0.1]]],
  "rows": {
    "sources": [{"name": "nir", "headers": ["1100", "1102"]}],
    "targets": [[9.1, 9.4, 10.2, 8.8]],
    "metadata": {"plot": ["a", "a", "b", "b"]},
    "groups": "plot",
    "partitions": ["train", "train", "train", "test"]
  }
}
```

| Field | What it is |
| --- | --- |
| `input` | The path of a table, of a file of an instrument, of a folder, or of a configuration in YAML or JSON; a list of paths; or the configuration itself, as `{"train_x": "X.csv", "train_y": "y.csv"}` |
| `target` | The column of the target, when `input` is one table |
| `metadata` | Beside `target`, the columns of the table that are metadata: a name or a list. A configuration writes `metadata_columns` beside `target_column` |
| `base_dir` | The folder of the relative paths of a configuration |
| `signal_type` | What the spectra measure, in place of what the files say: `absorbance`, `reflectance`, `reflectance%`, `transmittance`, `transmittance%`, `log(1/R)`, `log(1/T)` or `kubelka-munk`. Another name is refused |
| `matrices` | One matrix for each source, row after row. `null` is a missing value |
| `rows` | What you say about the rows: `name`, `sources` (`name`, `headers`, `unit`), `sample_ids`, `targets` (one list for each column), `target_names`, `task_type`, `metadata`, `groups` (a column name, or one value for each row), `repetition`, `independent_unit_ids`, `partitions`, `folds` and `aggregate`. With `input`, they replace what the files say |
| `operands` | The other inputs of the steps, by name |

The most usual file is one table with names, a target and spectra, as `id;moisture;1000;1010;1020`.
`target` is enough to read it:

- a column whose cells are all texts, dates or empty is metadata, and a warning names it;
- a column that mixes numbers and texts is refused, unless `metadata` names it;
- a column of numbers is a feature. If its name is a word and most names are wavelengths, a warning says so:
  name the column in `metadata` when it holds the numbers of the samples.

The answer has `dataset`, a record that every command reads, and beside it the members of a run:
`folds`, `repetition`, `aggregate`, `row_numbers` and `operands`. `summary` counts the rows, and
`warnings` says what the reading left out. `--record record.json` writes the record in its own file.

In Octave and in JavaScript, `dataset` makes this request, and `run` takes the same values. Your options replace
what the files say. A configuration can give the role of each column:

```matlab
columns = struct('metadata', {{'plot'}}, 'targets', {{'protein'}}, 'features', 'rest');
wheat = struct('sources', {{struct('id', 'wheat', 'role', 'mixed', 'input', 'wheat.csv', 'params', struct('delimiter', ','), 'columns', columns)}});
data = nirs4all.dataset(wheat, [], 'groups', 'plot');
```

```javascript
import { dataset } from 'nirs4all';

const columns = { metadata: ['plot'], targets: ['protein'], features: 'rest' };
const wheat = { sources: [{ id: 'wheat', role: 'mixed', input: 'wheat.csv', params: { delimiter: ',' }, columns }] };
const data = await dataset(wheat, undefined, { groups: 'plot' });
```

Without other roles, the path is enough: `dataset('wheat.csv', undefined, { target: 'protein' })`.

A [web page](browser-native-pipeline.md#read-files) can give `dataset` selected files or named bytes in place of paths.

A `.npz` or `.mat` file with several arrays needs the name of the one to read: `key` for `.npz`, `variable`
for `.mat`. An array holds numbers or texts, as the names of classes.

```json
{"input": {"train_x": "wheat.npz", "train_x_params": {"key": "X"},
           "train_y": "wheat.npz", "train_y_params": {"key": "y"}}}
```

## Join scans after a run

When several scans of a sample were predicted, `average_scans` joins them before the scores, the tables and the charts. For
example, in JavaScript:

```javascript
const by_leaf = result.models.average_scans('leaf', { method: 'median' });
const best = await by_leaf.sort('cv.rmse').table();
await by_leaf.chart('measured_predicted', 'leaves.svg');
```

`by` names a metadata column. Without it, the dataset says which scans are of one sample, with `repetition` or `aggregate`.
`method` is `mean`, `median` (regression) or `vote` (classification), and `exclude_outliers` leaves out the scans far from the
others of their sample. The run supplies both defaults, otherwise Core uses the mean and keeps all scans.
`score_on('scan')` counts each scan.

This changes the scores that you read, not the fitted models nor the choice of the run. If the run did not know the
repetitions, scans of one sample can be on both sides of a fold, and the error of the cross-validation is then too small.
In a heatmap, `cell` combines the scores of each cell.

## Preview the folds of a recipe

Use the same dataset, recipe and optional seed as in `run`. Core prepares the rows and
runs the splitter. If the splitter needs spectra, as SPXY and Kennard–Stone do, it
gets the spectra prepared by the preceding steps. No model is fitted.

| Language | Read the folds |
| --- | --- |
| Python | `chart("folds", dataset=data, pipeline=recipe, random_state=7).description["folds"]` |
| R | `nirs4all_chart("folds", dataset=data, pipeline=recipe, random_state=7)$folds` |
| Octave | `c = nirs4all.chart('folds', 'dataset', data, 'pipeline', recipe, 'random_state', 7); c.folds` |
| JavaScript on Node.js or a page | `(await chart('folds', { dataset: data, pipeline: recipe, random_state: 7 })).folds` |

Each entry has `fold_id`, `train_sample_ids` and `validation_sample_ids`. The first
entry gives bars T0 and V0, the next T1 and V1, and so on. The Test bar is separate.
The `names` of each series give its sample IDs. Without a pipeline, the chart reads
the folds of the dataset. `result.models.chart('folds')` shows those of a run.

## Plot the prepared spectra in two principal components

Use the [transformed rows](native_pipeline_contract.md#run-transformations-alone)
of the last block. Put the training and held-out values in the same order as their
sample IDs. In JavaScript, the following draws the PCA of that matrix alone. Here `result` is the run of a recipe without a model.

```js
const block = result.transformed.at(-1);
const values = [...block.values, ...(block.held_out?.values ?? [])];
const compared = await compare_preprocessings({ prepared: values }, {});
const plane = await chart('preprocessing_planes', { explanation: compared });
```

To compare several preparations, give `compare_preprocessings` the raw matrices
and the matrices of each preparation in the same row order. Each panel uses a
common pair of principal components for all datasets in that panel.

## Name the folds in a recipe

A recipe names the usual folds by a word. They need no library: DAG-ML makes them.

| Word | Folds | Options with their default |
| --- | --- | --- |
| `kfold` | Parts of the same size, one after the other | `n_splits` 5, `shuffle` false, `n_repeats` 1, `random_state` |
| `stratified_kfold` | Parts that have the shares of the classes | the same |
| `group_kfold` | Whole groups, in parts of about the same number of rows | `n_splits` 5 |
| `leave_one_out` | One sample in each | |
| `leave_one_group_out` | One group in each | |
| `shuffle_split` | Random splits | `n_splits` 10, `test_size` 0.1, `random_state` |

- Every word keeps the rows of a group together: the groups of the dataset, or those of `group_by`
  beside `split`. The repetitions of a sample stay together too.
- `group_kfold` and `leave_one_group_out` need groups, and `stratified_kfold` needs classes. They refuse a
  dataset without them.
- `stratified_kfold` runs when a class has fewer samples than folds, and a warning gives each such class with its count.
- Without `shuffle`, the folds are those of scikit-learn on the same rows. With `shuffle`, or for
  `shuffle_split`, the seed is `random_state`, or else the one of the run, and the result records it.
- A splitter of a library stays available: `{"split": {"class": "n4m:splitters.spxy_fold", "params":
  {"n_splits": 5}}}`.

The same recipe in each language:

```yaml
pipeline:
  - {split: kfold, params: {n_splits: 5, shuffle: true}, group_by: plot}
  - {model: {class: "n4m:models.pls.pls_regression", params: {n_components: 5}}}
```

```python
import nirs4all

nirs4all.run([{"split": "kfold", "params": {"n_splits": 5, "shuffle": True}, "group_by": "plot"},
              {"model": {"class": "n4m:models.pls.pls_regression", "params": {"n_components": 5}}}], data)
```

```r
nirs4all_run(list(list(split = "kfold", params = list(n_splits = 5, shuffle = TRUE), group_by = "plot"),
                  list(model = nirs4all_operator("n4m:models.pls.pls_regression", n_components = 5))), data)
```

```matlab
folds = struct('split', 'kfold', 'params', struct('n_splits', 5, 'shuffle', true), 'group_by', 'plot');
recipe = {folds, struct('model', nirs4all.operator('n4m:models.pls.pls_regression', 'n_components', 5))};
result = nirs4all.run(recipe, data);
```

```javascript
import { operator, run } from 'nirs4all';

const recipe = [
  { split: 'kfold', params: { n_splits: 5, shuffle: true }, group_by: 'plot' },
  { model: operator('n4m:models.pls.pls_regression', { n_components: 5 }) },
];
const result = await run(recipe, data);
```
