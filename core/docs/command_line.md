# Command line

Core has one command line for all languages: the program `nirs4all-core-archive`, and
`nirs4all` of the Python package `nirs4all`, which starts the same commands. A command has
named options only and gives JSON on the standard output, or in the new file that
`--output` names, whose folder is made when it is missing. A refused command writes its reason on the standard error and ends with
the status 1.

```sh
nirs4all help
nirs4all workspace-runs --help
```

## Before a run

| Command | What it does |
| --- | --- |
| `recipe-check --input recipe.yaml` | Reads a recipe in JSON or YAML with DAG-ML: number of steps, number of variants and warnings. A name in `_mutex_`, `_requires_` or `_exclude_` that no choice has is one of the warnings. Nothing is fitted and no operator is created, so an unknown class or parameter is found by the run. |
| `recipe-read --input recipe.yaml` | Shows a recipe in JSON or YAML as JSON, with every digit of its numbers |
| `recipe-variants --input recipe.yaml` | Lists the variants: the steps of the first one, and what each one changes from it, such as `step 2 (ridge): alpha 10, was 0.1`. `--count` limits the list and `--seed` fixes the draws. |
| `expand_recipe`, `generate` | Give the variants themselves. `"changes": true` in the request of `expand_recipe` adds the same words. |
| `pipeline_columns --input request.json --methods-library LIB` | Gives the number of columns that each step receives and gives, without a fit: see below. |
| `get_keyword_registry` | Lists the words that a recipe can hold. |
| `dataset-check --input dataset.yaml` | Shows how IO reads a dataset file or a folder, the files that are missing and the keys that nothing reads. |
| `dataset --input request.json` | Reads files, a folder, a configuration or arrays as the dataset of a run: see [Datasets and folds](datasets_and_folds.md). `--record` writes the record in its own file, and `--output-view` the rows without the spectra. |
| `dataset-diff --input a.yaml --other b.yaml` | Lists the places where IO reads two dataset files differently, such as `sources[0].params.delimiter`. |

### Columns of each step

`pipeline_columns` reads the `pipeline` and the `dataset` of a run. In place of `dataset`, `columns` is the number
of columns, or the number of each source: `{"nir": 200, "raman": 900}`. A recipe that reads groups, metadata or
folds of the dataset needs the dataset.

```json
{"schema": "nirs4all.pipeline-columns.v1",
 "steps": [
  {"step": 1, "kind": "transform", "operators": ["n4m:preprocessing.scatter.snv"],
   "reads": {"form": "exact", "columns": 20}, "gives": {"form": "exact", "columns": 20}},
  {"step": 2, "kind": "model", "operators": ["n4m:models.pls.pls_regression"],
   "reads": {"form": "exact", "columns": 20}, "gives": {"form": "exact", "columns": 1},
   "refusal": "n_components upper bound is 20; got 50"}],
 "variants": [[]],
 "refusal": "no pipeline of the recipe can be fitted: ..."}
```

- `form` is `exact`, `at_most` or `unknown`. A selection of columns gives at most as many as it receives. The
  number is unknown for a step with a searched parameter, and for an operator that does not declare it. The
  result of a run has the real numbers.
- A step has one row for each number that its places have: `sources` and `branch` name the place, and `variants`
  the positions of the pipelines in the list `variants`. A row without `variants` is for all of them. The branches side
  by side have a row of the kind `feature_join`, under the step that opens them.
- `refusal` of a row says why the step cannot be fitted. That of the answer is there when no pipeline of the recipe can be
  fitted: a run then stops with this text before its first fit.

## Runs of a workspace

Every command takes `--workspace DIR`.

| Command | What it does |
| --- | --- |
| `create_workspace` | Creates an empty workspace. The folder can hold other files. |
| `workspace-inspect` | Gives the identity and the revision, and counts the runs, failed runs, recipes, datasets, predictions and records. |
| `workspace-runs` | Lists the runs with their name, status (`finished` or `failed`), dates, dataset, project, number of models, best model and its score, or their error. The newest comes first, or the best with `--order best`. Options: `--dataset`, `--project`, `--status`. |
| `workspace-records` | Lists the saved tuning, conformal and robustness results, with their name and metadata. `--profile` keeps one kind. |
| `robustness_rows --input report.json` | Writes a robustness report as a page: one row for each scenario, slice, target and coverage. `--format` is `markdown`, `html`, or `json` for the rows with every metric. `--workspace trial --record-id leaves` reads a report of a workspace instead. |
| `workspace-record` | Shows one of them: `--profile` and `--record-id`. |
| `workspace-recipes` | Lists the named recipes. Options: `--category`, `--tag`, `--text`. |
| `workspace-recipe` | Shows the recipe `--recipe-id`. |
| `workspace-recipe-save` | Saves a recipe as `--recipe-id`: the file `--input` in JSON or YAML, or the recipe of the run `--from-run`. Options: `--category`, `--description`, `--tags a,b`, `--replace true`. |
| `workspace-recipe-remove` | Removes the recipe `--recipe-id`. |
| `workspace-export-model` | Writes the best model of the run `--run-id`, or the one of `--model`, to the new file `--destination`, a `.n4a` file. |
| `workspace-import` | Adds the runs of the folder of results `--input`, which `run` and `save` write. |
| `workspace-remove-run` | Removes the run `--run-id`. A backup then has no file of this run. |
| `workspace-remove-predictions` | Removes the predictions and the files of the `--models a,b` of the run `--run-id`, and keeps their scores. `--dry-run true` only counts the bytes. |
| `workspace-merge` | Copies what the workspace `--input` has and this one does not. |
| `workspace-backup` | Copies the workspace to the new folder `--destination`. |

The best model of a run is the one that its cross-validation chose. Runs on different datasets or with different metrics have no common
order: keep one dataset with `--dataset`. To read the models, their scores, their predictions and their charts, open the workspace in a
language, or write a run as a page with `save`.

`workspace --input request.json` gives access to all [workspace operations](native_workspace.md).

## Results, models and files

`run` fits a recipe and writes a folder of results: see [below](#fit-a-recipe). To search, put `tuning` in the recipe. A trial
takes the mean of the fold scores. Set `search_checkpoint` to `{"storage":"study.json"}`
in the request, then add `"resume":true` to that object to continue the search.

| Command | What it does |
| --- | --- |
| `save --input request.json --destination PATH` | Writes `{"results": ["folder"]}`, one or several folders, as a new folder, a `.zip` file or an `.html` page to read. `{"workspace": "folder"}` writes the runs of a workspace. |
| `export --archive PATH --destination model.n4a` | Writes a model of a folder of results, the best one or that of `--model`. An `--input` can have `contents`: see [`.n4a` files](n4a_native_actions.md). |
| `load_model --archive PATH` | Says what the model of a file or of a folder is. |
| `predict`, `transform`, `explain`, `retrain`, `calibrate`, `robustness` | Use the model of `--archive`, a `.n4a` file, a folder of results or a workspace, with `--model` for another one than the best. `--at-revision` and `--workspace-id` refuse a workspace that changed. |
| `predictions`, `add_predictions`, `with_measured`, `predict_calibrated` | Make a folder of predictions, put it beside a run, add measured values, or add intervals. |
| `ask` | Answers a question on results: models, scores, predictions, tables, charts. The languages use it. Its answer is binary, and not JSON. |

`chart` draws a dataset or an explanation. For `folds`, `targets` and `spectral_distribution`, give it the dataset item with
its declared folds. To preview a run, give `folds` a dataset and set `options.pipeline` and optionally `options.random_state`.
The [description](datasets_and_folds.md#preview-the-folds-of-a-recipe) includes the sample IDs in each fold. For `spectral`,
`beeswarm` and `waterfall`, use the answer of `explain` with `include_rows` enabled as
`result`. The spectral axis comes from the explanation. Chart options `bin_size` (20)
and `bin_stride` (10) count input columns, rounded to whole groups. `bin_aggregation`
takes `sum`, `mean`, `sum_abs` or `mean_abs`. A waterfall always sums disjoint bins.
`max_display` defaults to 20 regions for beeswarms and waterfalls.

`calibrate` calibrates the model or predicts with its calibration.
`robustness` returns the reference and each scenario with `sample_ids`,
`point_predictions` and `intervals`. Use `calibrate_predictions` and
`robustness_report` to supply predictions directly.

`predict`, `explain`, `transform` and `transfer-choice` compute with the Methods library that
`--methods-library` names. `trained_on` reads `model` and `dataset` from its input, and
answers whether this dataset trained the model.

`predict --archive` predicts the `dataset`, or `x` with `sample_ids` and `metadata`, of its input, and gives JSON. With `--destination`, it
writes a folder of predictions, which has the scores when the dataset has measured values. `retrain` fits the model again on the `dataset`
of its input: `mode` is `full` or `transfer`, which keeps the fitted steps, and `new_model` replaces the
last one. Its `--destination` is a folder of results for `full`, and a `.n4a` file for `transfer`.

`inspect_n4a`, `n4a-read` and `n4a-write` work on [`.n4a` files](n4a_native_actions.md).

## Fit a recipe

`run` needs three things:

| Option | Value |
| --- | --- |
| `--input` | A JSON file with the recipe in `pipeline` and the data in `dataset`: a dataset file, or a record |
| `--run-id` | A name for this run |
| `--methods-library` | The path of the library of Methods. `python -c "import n4m; print(n4m.library_path())"` prints it |

The dataset file `dataset.json` names the files of the spectra and of the target:

```json
{"train_x": "spectra.csv", "train_y": "moisture.csv"}
```

Here `spectra.csv` has the wavelengths in its first line, then one line for each sample, with `;` between the cells.
`moisture.csv` has the name of the target, then one value on each line.

The request `run.json` holds the recipe. An operator of Methods starts with `n4m:`:

```json
{
  "pipeline": [
    "n4m:preprocessing.scatter.snv",
    {"split": "kfold", "n_splits": 3},
    {"model": {"class": "n4m:models.pls.pls_regression", "params": {"n_components": 2}}}
  ],
  "dataset": "dataset.json"
}
```

```bash
LIBRARY=$(python -c "import n4m; print(n4m.library_path())")

nirs4all run --input run.json --run-id first --methods-library "$LIBRARY" --destination first
nirs4all export --archive first --destination model.n4a
nirs4all predict --archive model.n4a --input new.json --run-id first-prediction --methods-library "$LIBRARY"
```

`run` writes its results in the new folder `first`. `export` writes the best model of this folder, or the one that `--model` names, in a
`.n4a` file. An `--input` can say what the file holds, such as `{"contents": "results"}`.
`new.json` has the new spectra and their names, such as
`{"x": [[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]], "sample_ids": ["new"]}`, with as many columns as `spectra.csv`.

To read the scores, write the results as a page, and open `first.html` in a browser. Every language also opens the folder, as
`nirs4all.open_results("first")` in Python.

```bash
echo '{"results": ["first"]}' > page.json
nirs4all save --input page.json --destination first.html
```

To keep the run in a workspace:

```bash
nirs4all create_workspace --workspace trial
nirs4all workspace-import --workspace trial --input first
nirs4all workspace-runs --workspace trial --order best
```

An operator of another language has its language before its name, and a variable names the program
that runs it: see [Operators of several languages](host_programs.md).

```bash
# In run.json: {"model": {"class": "python:sklearn.linear_model.Ridge"}}
export NIRS4ALL_HOST_PYTHON=$(which python)
```

`--progress stderr` writes a line for each finished task and `--trials stderr` one for each new trial of a search.
`--stop FILE` stops the run when this file exists. `--source-id` names one source of the dataset.
