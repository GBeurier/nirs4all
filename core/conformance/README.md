# Shared conformance pack

The same analysis must give the same result in Python, R, Octave, JavaScript and Rust.
This folder holds the tests that prove it, once for all five SDKs.

- **`scenarios/`**: 280 scenarios. Each one names a dataset, a recipe, the
  operations to run and the expected result, or the expected refusal.
- **`functions/choices.json`** checks the operator and scores of the final AOM-PLS
  fit against a direct Methods fit in Python, R, Octave and JavaScript.
- **`functions/target_tables.json`** holds three shared cases for Python, R, Octave
  and JavaScript. They cover calibration, a warning for unnamed columns and
  partition tables in memory.
- **`verifier/`**: `n4t-verify`, the only program that judges a result.
- **`batteries/`**: the declaration of every Methods node, which each SDK runs
  directly, in a pipeline and from its archive. It has its own
  [README](batteries/README.md).
- **`archives/`**: the exchange of saved files between the installed SDKs.
- **`tools/`**: the programs that compute the data and the expected values, and
  the negative controls of the verifier.

The program that calls an SDK is a *launcher*. It lives in the repository of the
SDK, not here.

Nothing in this folder is part of a released package. The verifier is its own
Cargo workspace with `publish = false`, and no crate, wheel or npm package lists
these files.

## Run it

One command per host, from the directory in the table:

| Host | Directory | Command | Interpreter and package |
| --- | --- | --- | --- |
| Python | Repository root | `tests/conformance/run.sh <out>` | `PYTHON`, with `nirs4all` installed |
| R | `r/` | `tests/conformance/run.sh <out>` | `RSCRIPT`, with `nirs4all` installed |
| Octave | `core/` | `bindings/matlab/tests/conformance/run.sh <out>` | `OCTAVE`, `NIRS4ALL_MATLAB` (default: this checkout) |
| Node | `core/` | `bindings/wasm/tests/conformance/run.sh <out>` | `NODE` (22), `NODE_CLIENT`: the folder whose `node_modules` holds `nirs4all`, `@nirs4all/methods` and `dag-ml-wasm` |
| Rust | `core/` | `bindings/rust/nirs4all/tests/conformance/run.sh <out>` | Cargo, which builds the launcher, or `RUST_LAUNCHER`: one that is already built |

Run all five hosts and compare them from `core/`.

```sh
conformance/run_all.sh <out>
```

- Every host needs `NIRS4ALL_CORE_CLI`, `NIRS4ALL_DAGML_CLI` and
  `N4M_LIBRARY_PATH`, as for the workflow examples. Rust needs only the last one for Methods recipes.
- The scenarios `host.sklearn.*`, `host.languages.*`, `host.residual.*` and `host.tune.*` name
  operators of Python or R on every host. `NIRS4ALL_HOST_PYTHON` names a Python with `nirs4all-core` and scikit-learn, and
  `NIRS4ALL_HOST_R` the `Rscript` of an R with `nirs4all` and `pls`: see
  [Operators of several languages](../docs/host_programs.md). A host prints `SKIP` for the
  scenarios that need an absent one.
- `NIRS4ALL_CONFORMANCE` locates this folder. It defaults to `core/conformance/` in this checkout. If the folder is absent, `run.sh` prints `SKIP` and
  exits with 0. A CI job must therefore check that the folder is there.
- In Node, `run` starts the native Core program. `NIRS4ALL_JS_ROUTE=browser` with the `run.sh` of Node
  gives the same scenarios to `run` with `use_wasm()`, the engine compiled to WebAssembly that a web page uses.
  Use another `<out>` folder. The host is then named `browser`.
- The scripts build the verifier with Cargo. `N4T_VERIFY` names one that is already
  built.
- `SCENARIOS='native.stack.*'` selects scenarios by file name. Several patterns are separated by spaces.
- `HOSTS="python r"` selects hosts in `run_all.sh`. With `HOSTS=""` it only
  compares the observations that are already in `<out>`.

For each scenario, `<out>/<id>/` holds the plan and one observation and verdict
per host that ran it. With at least two observations, `run_all.sh` writes
`compare.json` and fails if the hosts disagree. The comparison ignores a
`skipped` status. An unexpected refusal fails the run.

| Verdict | Meaning |
| --- | --- |
| `pass` | Every check named by the scenario ran and agrees |
| `pending` | A declared gap showed exactly its declared symptom. It is never counted as a pass |
| `fail` | A check failed, a refusal has another text, or a declared gap has closed |

## Trust rules

1. **Core never runs Python to validate R**, or any language to validate another.
   Each host is judged against the scenario by the same verifier.
2. **An expected value is recomputed, or stored with its origin.** The verifier
   recomputes everything that follows from the data: training rows, folds, labels,
   scores, averages, quantiles. The other values are *anchors*. Each anchor file
   has a `provenance` that says how it was computed.
3. **An anchor does not come from the code under test.** The tools apply the folds
   themselves, call one Methods operator per step, and check the result against
   NumPy, SciPy or scikit-learn where they have the algorithm. When no independent
   reference exists, `provenance.shares_component` says what the anchor cannot prove.
4. **Never copy a new output into an anchor.** If a value changes, prove with an
   independent computation that the old one was wrong, change the tool, run it
   again, and review the difference.
5. **A check that cannot fail proves nothing.** Every verifier check has a negative
   control. Run them on a finished output folder:

   ```sh
   python conformance/tools/negative_controls.py <out>
   ```

6. **Algorithms are proved by Methods**, not here. A scenario proves the wiring:
   the right rows, parameters, order, identities and saved state.
7. **The published result stays.** Run a new scenario on the last release too. If the
   release gives another valid answer, the release is right. Two hosts that disagree
   are a finding, not a reason to change one of them.

## Scenario format

`nirs4all.test-scenario.v0`, one YAML file per scenario, named after its `id`.
Paths are relative to `scenarios/`.
[`native.ridge.candidates.yaml`](scenarios/native.ridge.candidates.yaml) is a
complete example.

| Field | Meaning |
| --- | --- |
| `id`, `title`, `families` | Stable name, one sentence, inventory themes |
| `origin` | Where the case comes from, with any `adaptation` |
| `route` | The public operation to call, see below |
| `data`, `query` | Dataset in the format of its owner, and the rows to predict |
| `dataset_files` | A dataset configuration. The host reads its files with its own function and trains on them, not on `data`, which has the same rows for the verifier |
| `sample_rows` | The rows that the training must have, for the verifier, when the recipe or `repetitions` of the dataset changes those of `data` |
| `operands`, `folds`, `retrain_data`, `recipe_file`, `calibration`, `query_record` | Optional inputs of some routes |
| `operations` | `fit`, `export`, `load`, `predict`, `retrain`, `calibrate`, `metrics`. `workspace`: run into a workspace of the scenario folder, then read those of every language |
| `recipe` | The recipe of the owner, unchanged. Never code of a language |
| `expect.outcome` | `run`, `{refused: text}` or `{pending: {refused: text, gap: reason}}` |
| `expect.anchor` | File of stored values |
| `expect.<check>` | The checks to run and their tolerance: `dataset` (the record read from `dataset_files`, bit for bit, or from the table of a user on the route `dataset`), `columns` (the answer of the route `columns`), `selection`, `search`, `fold_searches`, `oof`, `scores`, `probabilities`, `final`, `fit_scope`, `replay`, `retrain`, `variants`, `conformal`, `conformal_rows`, `folds`, `batch`, `workspace`, `answers` |
| `expect.selection` | `{score: cv.rmse, atol}`: the score that ranks the models, computed again from their predictions |
| `expect.folds` | `{atol}`, for a list of folds of the user: each fold, `cv.rmse` and the mean prediction of each row |
| `expect.batch` | Several recipes or datasets in one call: `runs` (names or a number), `models`, `best: {score: value}`, `trials`, `refits`, `targets`, `rows` |
| `expect.answers` | The route `calls`: what each answer must hold, here or in the anchor. An answer can have more columns. `{refused: text}` is part of a refusal |
| `expect.cross_host` | Fields that must be identical on all hosts, and a numeric tolerance (0 means equal bits) |
| `hosts.<host>.difference` | A declared difference of one host whose result is also valid, with its `reason`. `anchor` names its own expected values; without it, the host must match those of the scenario. `outcome: run` is for a host that runs what the others refuse. It is not compared with the others. |
| `hosts.<host>.pending` | A gap of one host: `refused` (text of the refusal) or `failing` (the checks that fail, by prefix), and `gap`, the reason |

A refusal text is part of the message. It can be a mapping `{default: ..., r: ...}`
when hosts word it differently.

| Route | Public operation |
| --- | --- |
| `native` | Native pipeline: folds from the dataset or a splitter, candidates, refit, replay |
| `native-conformal` | Recipe fit and export, calibration, intervals and their metrics |
| `native-robustness` | Train on `data`, measure the changes of `query_record` and optionally recalibrate on `calibration`. NumPy and scikit-learn supply the expected fields in `tools/derive_robustness.py` |
| `conformal-rows` | Calibration and its application to the predictions of any model. `data` holds the rows of both, and `recipe` the options |
| `calls` | Call the methods of the results in `recipe.steps`: scores, ranking, predictions, comparison, files |
| `fold-cv` | Cross-validation on a fold list given by the user, refit, replay |
| `dataset-calls` | Call the public functions in `recipe.steps` with arguments in the order of `api.yaml`. Edits supply the next dataset. Reads put named answers in `fit`. The prediction step trains on the edited dataset and puts the validation RMSE in `replay`. |
| `importance` | Fit one PLS component on orthogonal columns and compare coefficients, VIP and selectivity ratios with their formulas. |
| `workspace-rows` | Reopen a workspace and compare each row's prediction, export, explanation, calibration, robustness and transfer to the Ridge fits in `tools/derive_workspace_rows.py`. |
| `dataset-records` | Build and edit each dataset in `recipe.cases`. Compare the complete IO records in `fit`, including matrix values. With `run`, check the test and search scores, calibration radius and robustness score in `replay` against `expect.scores`. |
| `dataset` | The reading of a file of a user, `data`, with the request in `recipe`. `fit` is `{"dataset", "warnings"}`: the record and what the reading said |
| `columns` | The number of columns after each step, without a fit. `recipe` holds the `pipeline` and the `columns` of the sources |
| `host` | Run a recipe on arrays, export the model and optionally retrain it |

## Add a scenario

1. Check that the behaviour belongs to every SDK. A scikit-learn or mlr3 model is
   tested in its own SDK.
2. Choose the smallest dataset where a mistake changes the result: sample names
   that are not sorted, test rows on another scale, a query that repeats a
   training name.
   Write every parameter that changes the result: some defaults differ between
   languages. Do not let the result depend on which of two equal scores wins.
3. Compute the expected values in a tool of `tools/`, without the code under test.
4. Write the YAML file. Prefer the checks that exist. A new check goes in
   `verifier/src/`, with a control in `tools/negative_controls.py`.
5. Run it: `SCENARIOS=<id> conformance/run_all.sh <out>`.
6. If a host cannot run it, declare the exact symptom under
   `hosts.<host>.pending`. When the gap closes, the scenario fails until the
   declaration is removed.

To compute the data and anchors again (offline, with `nirs4all-methods`,
scikit-learn and SciPy installed), run the `tools/derive_*.py`. Without a
change, `git diff` shows at most the last digits of the errors under
`cross_checks`.

After a change of a scenario or of a host file, write the
[comparison of the SDKs](../docs/SDK_COMPARISON.md) again:
`python conformance/tools/generate_sdk_comparison.py`.

## What a runner writes

A runner reads a plan, calls public functions and writes what they returned. It
does not compute, compare, sort or correct anything.

`run_host.sh <host> <out> <command...>` does the rest: it builds the verifier,
writes `<out>/<id>/plan.json` for each scenario, starts the command with `<out>`
followed by the selected scenario IDs, then judges the observations. Read only
those plans. The `run.sh` of an SDK only finds this folder and calls it.

For each `<out>/<id>/plan.json` the runner writes `<out>/<id>/<host>.observation.json`:

```json
{
  "schema": "nirs4all.test-observation.v1",
  "scenario": "native.ridge.candidates",
  "host": "python",
  "versions": {"nirs4all": "1.11.0"},
  "status": "ok",
  "message": "",
  "fit": {},
  "replay": {},
  "retrain": null
}
```

- `status` is `refused` when a public function refuses, with its text in `message`.
  A refusal is a result, not a crash.
- The plan holds absolute paths. An input that the scenario does not use is `null`.
- Pass the recipe with the number tokens and the key order of the plan.
- `fit`, `replay` and `retrain` hold answers in the forms below. What did not run is `null`.
- With `dataset_files`, `dataset` is also there: the record that the host read from them.

### The forms of an answer

**A table** is an object with a list for each column, under the names that the table
has: `{"fold": ["fold0", "fold1"], "n_train": [8, 8]}`. A missing cell is `null`. So is
a number that JSON cannot write, such as an infinite limit. Keep every column and the order
of the lines, and write each number with all its digits.

**Results** are an object with these answers, each one from one public call. `plan.columns`
is the list of columns to ask.

| Key | Call |
| --- | --- |
| `runs` | `results.runs` |
| `models` | `results.models.table(columns=plan.columns)` |
| `ranking` | `results.models.sort().table(columns=["id", "rank"])` |
| `facts` | a list with `{"id", "steps", "params", "targets", "classes"}`, the properties of each model of `results.models` |
| `scores` | `results.models.scores(each=["target", "fold"])` |
| `folds` | `results.models.folds()` |
| `predictions` | `results.models.score_on(unit="scan").predictions(partition=["cv", "validation", "test", "train"]).table()` |
| `average` | `results.models.score_on(unit="scan").predictions(partition=["cv", "validation"], predictor="average").table()` |
| `fold_samples` | `results.fold_samples` |
| `searches` | `results.searches` |
| `failures` | `results.failures` |
| `provenance` | `results.models.provenance()` |
| `transformed` | `results.transformed`, the rows after the steps of a recipe without a model: a list of tables, each one `{"sample_ids", "values", "held_out": {"sample_ids", "values"}}` |
| `warnings` | `results.warnings`, a list |

A call of this list that refuses gives `null`: a run without folds has no `average`. The
verifier says when an answer is missing that the scenario needs.

**Predictions** of new rows are `{"table": predictions.table(), "classes": predictions.classes}`.

### What each route writes

| Route | `fit` | `replay` | `retrain` |
| --- | --- | --- | --- |
| `native`, `host`, `fold-cv` | the results of `run` | the predictions of `predict` | the results of `retrain` |
| `calls` | the answer of each step, by its name | | |
| `native-conformal` | `calibration`, the record of `calibrate`; `prediction`, the table of `predict_calibrated(calibration, model.predict(query_record))`, with a column `lower.<coverage>` and `upper.<coverage>` for each interval; `metrics`, the list that `conformal_metrics` gives; `reversed_truth_refusal`, the message of `apply_calibration` with the predicted names in `sample_ids` and `given_ids` in reverse order | | |
| `conformal-rows` | the record of `calibrate_predictions` | the record of `apply_calibration`. With the operation `conformal_metrics`, the unit coverage of each result of the metrics and the number of `unbounded` intervals. Do not repeat the units or the groups | |
| `native-robustness` | the record of `robustness` | | |
| `dataset-calls` | the answer of each step, by its name | `results.best.score("cv.rmse")` of the `pipeline`, trained on the dataset after the last step | |
| `dataset-records` | the record of each dataset, by the name of its case, or `{"refusal": message}` | with the operation `run`, for each case: `results.best.score("test.rmse")`, `score` of the only trial of the search, the radius of the calibration, the RMSE of the report | |
| `dataset` | `{"dataset": record, "warnings": [...]}` | | |
| `columns` | the record of `pipeline_columns` | | |
| `importance` | the `values` of `explain` for each method | | |
| `workspace-rows` | for each dataset and alpha, the six numbers named in the scenario | | |
| `workspace-record` | the record that `load_workspace_calibrated_result` gives | | |
| `archive` | `{"open": {"status", "value"}, "predict": {...}}`, see [below](#exchange-between-installed-clients) | | |

Each key of the anchor of a `native-robustness` scenario is a JSON pointer into the
report. With `callback`, the predictor returns its call count for each row. With
`reversed`, it returns sample IDs in reverse order.

### The operations of `native`

`run` always comes first, except with `stale`. The recipe is `plan.recipe`, or the file
`plan.recipe_file` by its path. `plan.folds` and `plan.operands` belong to the dataset: give them with
`data` and with `retrain_data`, as `dataset(data, folds=..., operands=...)` does.

The files are in the folder of the scenario: `<host>.n4a` for `export`, `<host>.results` for
`save`, `<host>.workspace` for a workspace. Another client may read them.

A recipe with `pipeline` has more for the call: `pipeline` is one recipe or a list of them, `run`
holds the named options of `run`, and `datasets` is how many times the list of datasets has the
dataset.

| Operation | What to do |
| --- | --- |
| `export` | `results.export(path)`, then `load_model(path)`. The next operations use that model |
| `renamed` | The same, and rename the file `model.json` before `load_model` |
| `save` | `results.save(folder)`, then `open_results(folder)`. The next operations use these results |
| `export_results` | `results.export(path, contents="results")`, then `open_results(path)`, which is `fit` |
| `diagram` | `results.models.filter(dataset=recipe.chart_dataset).chart("pipeline_diagram")`. Its description is `replay` |
| `changed_model` | `results.save(folder)`, write the text `changed` in the files of `folder/models/`, then `open_results(folder).best.predict(data)` |
| `predict` | `predict(query)`, with its `x`, `sample_ids` and `metadata`, or with the dataset `query_record` |
| `retrain` | `retrain(retrain_data)` with the options `recipe.retrain` |
| `preview` | Before the run, `chart("folds", dataset=data, pipeline=recipe)`. Its description is `replay` |
| `second_names` | `transform(data, sample_ids=["extra"])` |
| `replacement` | `retrain(data, mode="full", new_model=recipe.dsl[0])` |
| `extra_field` | `retrain` with the unknown option `extra` |
| `workspace` | Give the run the workspace `<work>/<host>.workspace` and call `workspace.save_recipe("shared", recipe)`. `replay` has one member for each folder `<work>/<name>.workspace`, whoever wrote it: `{"results": the results of workspace.results(), "recipe": workspace.recipe("shared")}` |
| `stale` | Open a new workspace twice. Save the recipe `a` with one object, then remove it with the other |

### The steps of `calls`

The runner first makes `results` with `run(recipe.pipeline, data, **recipe.run)`. With
`recipe.datasets`, `data` is that number of copies of the dataset, as a list. Then it does
each step of `recipe.steps`. A step calls a function or follows a chain of members:

```json
{"call": "predictions", "args": {"predicted": [1.5, 2.5], "sample_ids": ["b", "a"]}, "keep": "lab"}
{"from": "results", "chain": [{"name": "add", "args": {"predictions": {"kept": "lab"}}}], "keep": "all"}
{"from": "all", "chain": [{"name": "models"}, {"name": "top", "args": {"n": 1}}, {"name": "table", "args": {}}], "answer": "first"}
```

- `from` names the object where the chain starts: `results`, or what an earlier step kept.
- A link with `args` is a method with these named arguments, in the order of `api.yaml`. A link
  without `args` is a property.
- `keep` gives a name to the object for the later steps. `answer` is the key of `fit` under
  which the runner writes it, in the forms above: a table, predictions, or the value as it is.
- An argument `{"kept": name}` is an object that a step kept. `{"file": name}` is the path
  `<work>/<host>.<name>`. `{"input": name}` is the dataset or the rows of `plan[name]`.
- `conditions` of `filter` are the named arguments of the method in a language that has them:
  `filter(params={"alpha": {"min": 1}})`.
- With `refusal: true`, one link of the chain refuses, and the answer is the message.

Each link also has the `ask` or `select` of `api.yaml`, with the arguments in their places, for a
host without these objects, and `result`, the kind of what it gives.

## Exchange between installed clients

Run `python conformance/archives/exchange.py` from `core/` before a release
([settings](../tests/parity/workflows/README.md)). Python, R, Octave and Node write the
files of some scenarios, and each one reads all of them with the route `archive`.

Its plan has `file`, the file to read, `kind`, `columns`, `query` and `operations`. The answer of each
operation is `{"status": "ok", "value": ...}` or `{"status": "refused", "message": ...}`.

| Operation | `kind` | Value |
| --- | --- | --- |
| `open` | `pipeline`, and `results`, a folder | the results of `open_results(file)` |
| | `workspace` | `{"results", "recipe"}`, as in `replay` of the operation `workspace` |
| | `host`, a file with operators of Python | `inspect_n4a(file)` |
| `predict` | all but `workspace` | the predictions of `load_model(file).predict(query)`; for a folder, those of `open_results(file).best` |

## Recipes on arrays

The route `host` gives each SDK a recipe as `{"pipeline": [...], "run": {...}, "retrain": {...}}`.
The last two members are the options of the run and of a retrain, with a list of options for
several retrains in a row. The launcher passes the declared folds unless the pipeline has a
`split` step. The data file holds `x`, `y` and `sample_ids`, and optionally `metadata`,
`aggregate` or `train_rows`, the number of rows before the Test rows.

In `host.residual.*` and `host.tune.*`, Core calls Python for the scikit-learn operators
as in `host.sklearn.*`. The topology search splits the rows by batch.
For a residual model, the base, learner and sum share a variant. The launcher reads the
validation rows of the selected model within that variant. The `native.residual.*` and
`native.tune.topology` scenarios use Methods operators on the same folds.

## Repeated cross-validation

`repeated_cv.*` gives the folds as a list, so a row can be validated several times,
once or never:

- the folds that hold out each row once are a repetition. `cv.rmse` is the mean over the
  repetitions of the score of all predictions of each one. It chooses the model;
- `cv_mean.rmse` is the mean of the scores of the folds;
- `cv_average.rmse` is the score of the mean prediction of each row. It is lower than the error of
  one model (`results.repeated_folds` has the three);
- when the folds do not make complete repetitions, all of them count as one;
- a row without a visit has no prediction, and is not in the score;
- a row that no fold names is out of the final model too, and a warning gives the number of
  such rows (`repeated_cv.row_outside_folds`). The user chose the split, so no SDK adds the
  rows back. With one fold label per row (`fold_ids`), a missing label is not a choice,
  and is refused (`native.structural.fold_gap_refused`);
- a fold that trains on one of its validation rows is refused.

`native.repeated_cv.*` runs the same folds on the five hosts, against the same anchors,
with the folds in the dataset. `native.structural.repeated_visits`
adds a scaler and a choice between two penalties. The verifier expects the warning
(`warnings`) and reads the training rows from the list (`fit_scope: {folds: listed}`).

In `native.validation_rows.holdout`, the dataset has rows of the partition `val` and folds. The
rows win: they are the only fold (`fit_scope: {folds: validation}`), the score that ranks is
`validation.rmse`, and the final model does not learn them.

A training row without a target takes no part in a run. With
`fit_scope: {folds: declared, unlabelled: left_out}`, as in
`native.classification.text_classes.test_only`, the verifier expects it in no fold and no fit.

`repeated_cv.*` gives the same Methods PLS model and the list of folds to each SDK.
The launcher reads each fold, the average and its score from the results of the run,
then predicts with the exported model.

## Seeded augmentation

Each copy has its own draw, which depends on the seed, the step, the sample ID and the number of
the copy. The same samples in another order therefore get the same copies
(`native.augmentation.row_order`). Only training rows draw noise.

## Limits

- The data are small and the hosts run on Linux. Speed, memory and other platforms
  are not tested.

## Neural models in ONNX

Run `python conformance/archives/neural.py` from the Core checkout. This
optional integration test uses the Python SDK with PyTorch, scikit-learn,
ONNX and ONNX Runtime, the installed R package and jsonlite, Octave, Node
with the built WASM binding and onnxruntime-web, and the Rust
CLI. Set `N4M_LIBRARY_PATH` for the training run,
`NIRS4ALL_CORE_CLI` to the CLI and `ORT_DYLIB_PATH` to the absolute path of
the trusted ONNX Runtime shared library. The readers need no training data.
For installed clients, set `NODE_CLIENT` to a disposable npm project containing
`nirs4all` and `onnxruntime-web`, and `NIRS4ALL_MATLAB` to the unpacked
directory containing `+nirs4all`. Leave both unset for in-tree binding tests.

One training run refits a StandardScaler and a dense ReLU regressor on 64
synthetic rows. Each host reads the same archive for batches of 1, 7 and
16 held-out rows. The test compares the container, graph and model identities,
sample and target order, output scale and both predictions with the refitted
pipeline. Absolute tolerance is 2e-6 for this float32 example.
