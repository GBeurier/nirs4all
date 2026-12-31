# Shared conformance pack

The same analysis must give the same result in Python, R, Octave, JavaScript and Rust.
This folder holds the tests that prove it, once for all five SDKs.

- **`scenarios/`**: 318 scenarios. Each one names a dataset, a recipe, the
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
- **`archives/`**: the files that a release wrote once, and what they must give in
  every later version. See [Files of earlier releases](#files-of-earlier-releases).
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
| `expect.<check>` | The checks to run and their tolerance: `dataset` (the record read from `dataset_files`, bit for bit, or from the table of a user on the route `dataset`), `columns` (the answer of the route `columns`), `selection`, `search`, `fold_searches`, `oof`, `scores`, `probabilities`, `final`, `fit_scope`, `fit_rows`, `replay`, `retrain`, `variants`, `conformal`, `conformal_rows`, `repeated_cv`, `host_run`, `workspace` |
| `expect.cross_host` | Fields that must be identical on all hosts, and a numeric tolerance (0 means equal bits) |
| `hosts.<host>.difference` | A declared difference of one host whose result is also valid, with its `reason`. `anchor` names its own expected values; without it, the host must match those of the scenario. It is not compared with the others. |
| `hosts.<host>.pending` | A gap of one host: `refused` (text of the refusal) or `failing` (the checks that fail, by prefix), and `gap`, the reason |

A refusal text is part of the message. It can be a mapping `{default: ..., r: ...}`
when hosts word it differently.

| Route | Public operation |
| --- | --- |
| `native` | Native pipeline: folds from the dataset or a splitter, candidates, refit, replay |
| `native-stack` | The same with stacked models |
| `native-multimodal` | Several sources, one outcome per target |
| `native-conformal` | Recipe fit and export, calibration, intervals and their metrics |
| `native-robustness` | Train on `data`, measure the changes of `query_record` and optionally recalibrate on `calibration`. NumPy and scikit-learn supply the expected fields in `tools/derive_robustness.py` |
| `conformal-rows` | Calibration and its application to the predictions of any model. `data` holds the rows of both, and `recipe` the options |
| `portable` | Portable pipeline document on a dense dataset or a dataset record |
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
   `verifier/src/main.rs`, with a control in `tools/negative_controls.py`.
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

## Write a launcher

A launcher reads a plan, calls public functions and writes what they returned. It
does not compute, compare, sort or correct anything.

`run_host.sh <host> <out> <command...>` does the rest: it builds the verifier,
writes `<out>/<id>/plan.json` for each scenario, starts the command with `<out>`
followed by the selected scenario IDs, then judges the observations. Read only
those plans. The folder can also hold plans that another host ran. The `run.sh` of an SDK only
finds this folder and calls it.

For each `<out>/<id>/plan.json` the launcher writes `<out>/<id>/<host>.observation.json`:

```json
{
  "schema": "nirs4all.test-observation.v0",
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
- `fit`, `replay` and `retrain` are the JSON documents of the owner, byte for byte.
  Do not decode and encode them: that loses digits and the difference between `4`
  and `4.0`.
- Pass the recipe with the number tokens and the key order of the plan.
- The plan holds absolute paths. An input that the scenario does not use is `null`.
- On the `conformal-rows` route, the operation `conformal_metrics` scores the intervals without repeating the units or groups. `replay` holds the unit coverage of each result and the number of unbounded intervals.
- `native-conformal` puts `calibration`, `prediction`, `metrics` and
  `reversed_truth_refusal` in `fit`.
- `native-robustness` puts the complete report in `fit`. Each key of its anchor is a JSON pointer into that report. With `callback`, the predictor returns its call count for each row. With `reversed`, it returns sample IDs in reverse order.
- `archive` puts one answer per operation in `fit`: see
  [Files of earlier releases](#files-of-earlier-releases).
- `fold-cv` has no owner document on every host. `fit` is `{"folds": [{"fold_id",
  "sample_ids", "values"}], "average": {"sample_ids", "values"}, "rmse"}` and
  `replay` is `{"sample_ids", "values"}`. Write `null` for what the SDK does not return.
  `host` gives the same shape.
- With `dataset_files`, `dataset` is the record that the host read from them.
- Export, then load the file again before the prediction.

The Python launcher, `tests/conformance/run_scenarios.py` in the `nirs4all`
repository, is the shortest one to copy.

## Exchange between installed clients

Run [the exchange](../tests/parity/workflows/README.md) before release. It uses
the scenario plans to write fresh files and the archive route below to read
each file with Python, R, Octave and Node.

## Files of earlier releases

Archives and workspaces written by release 1.11 must open, predict the same and
allow a retrain in every later version. `archives/<version>/` holds such files:
a recipe, native models, a role envelope, an experiment, models of the Python SDK
and a workspace. `expected.json` lists the cases and records, for each one, the
inventory, the scores, the predictions, and the predictions after a retrain on
other labels. Never rewrite a version folder. A new release may add its own.

The published packages of the release write the folder with one command, and
`run_host.sh` then runs its cases with the scenarios, as `archive.<version>.<case>`:

```sh
python conformance/archives/generate.py conformance/archives/<version>
SCENARIOS='archive.*' <run.sh of a host> <out>
```

- `NIRS4ALL_CORE_CLI`, `NIRS4ALL_DAGML_CLI` and `N4M_LIBRARY_PATH` are set as above.
  `generate.py` also needs PyTorch and the launcher of the `nirs4all` checkout.
- `archives/check.py` copies the files into `<out>`, then judges every host against
  `expected.json`. Without a version folder it prints `SKIP`.
- The launcher answers `{"open": {"status", "value"}, "predict": ..., "retrain": ...}`
  in `fit`, with `message` instead of `value` for a refusal. A case whose `needs`
  are not installed has the status `skipped`.
- All readers must inspect a Python model. With no Python host, prediction and
  retraining must explain which host the model needs.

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

- the out-of-fold value of a row is the mean over its visits;
- a row without a visit has no out-of-fold value, and is not in the score;
- the score is computed on these means, so each row counts once. It differs from the
  mean of the fold scores and from the score of all visits together;
- a row that no fold names is out of the final model too, and a warning gives the number of
  such rows (`repeated_cv.row_outside_folds`). The user chose the split, so no SDK adds the
  rows back. With one fold label per row (`fold_ids`), a missing label is not a choice,
  and is refused (`native.structural.fold_gap_refused`);
- a fold that trains on one of its validation rows is refused.

`native.repeated_cv.*` runs the same folds on the five hosts, against the same anchors,
with the member `folds` of the `run` request. `native.structural.repeated_visits`
adds a scaler and a choice between two penalties. The verifier expects the warning
(`warnings`) and reads the training rows from the list (`fit_scope: {folds: listed}`).

In `native.validation_rows.holdout`, the dataset has rows of the partition `val` and folds. The
rows win: they are the only fold (`fit_scope: {folds: validation}`), and the final model does
not learn them.

A training row without a target takes no part in a run. With
`fit_scope: {folds: declared, unlabelled: left_out}`, as in
`native.classification.text_classes.test_only`, the verifier expects it in no fold and no fit.

`repeated_cv.*` gives the same Methods PLS model and the list of folds to each SDK.
The launcher reads each fold, the average and its score from the results of the run,
then predicts with the exported model.

## Seeded augmentation follows the order of the rows

An augmenter draws its random numbers row after row, in the order in which the split
lists the training rows. The same samples in another order therefore get other noise,
and the fitted model changes, with the same seed. On
`native.registry.augment_append`, reversing the rows moves the out-of-fold RMSE from
0.1815 to 0.1997. Without augmentation the difference is 9e-16.

The three `native.registry.augment_*` anchors fix this order for folds, which keep the
dataset order. `portable.registry.train_augmentation` fixes it for Kennard-Stone, which
lists the training rows in the order of their selection. Only training rows draw noise.
To compare two runs of a seeded augmentation, keep the rows in the same order.

## Limits

- The data are small and the hosts run on Linux. Speed, memory and other platforms
  are not tested.
- `ks_regression_130x2151.json` is the only real dataset. It is the regression sample
  data of the Python SDK.

## Portable dense regression

Run `python conformance/archives/neural.py` from the Core checkout. This
optional integration test uses the Python SDK with PyTorch, scikit-learn,
ONNX and ONNX Runtime, the installed R package and jsonlite, Octave, Node
with the built WASM binding and onnxruntime-web, and the Rust CLI built
with `--features onnx-runtime`. Set `N4M_LIBRARY_PATH` for the training run,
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
