# What each language can do

The SDKs of the ecosystem share the same native libraries. They do not offer the
same functions yet. This page lists, for each task, the public function in Python,
R, MATLAB/Octave and JavaScript, and its limit.

It describes the source code of Core 0.11, the Python SDK 1.11 and the R SDK 0.12,
which are not released yet. MATLAB and Octave share the same functions. They are
tested with Octave, not with a licensed MATLAB.

<!-- Checked against: nirs4all/nirs4all/__init__.py (__all__), bindings/python/src/nirs4all_core/__init__.py,
nirs4all-r/NAMESPACE, bindings/matlab/+nirs4all/*.m, bindings/wasm/src/index.d.ts. -->

How to read a cell:

- a function name alone: **available**, within the limits given under the table;
- a name followed by a limit: **partial**;
- a dash: **missing**.

A test reads the exported names of each language and refuses a function that does not exist.

`core.` means the Python package `nirs4all_core`. R names are functions of the
package `nirs4all`. MATLAB/Octave names are in the namespace `nirs4all.`.

**Write the parameters that matter.** A default value can change between two versions, and
the direct functions of a language can have their own. To compare two languages, give every
parameter explicitly. The recipe names `n4m.Ridge`, `n4m.RidgePLS` and `n4m.SparseSIMPLS`
have the same defaults in a Core recipe, in `nirs4all.run` and in `nirs4all_run` of R.

<!-- Checked by execution on 60 rows without options: core.run_portable_pipeline with {"model": {"class": "n4m.SparseSIMPLS"}} equals models.sparse.sparse_simpls with its Methods defaults (scale_x true); nirs4all.run takes the same defaults since SDK 1.11, and R sends its recipe to Core since R 0.12. n4m.Ridge gives the same numbers on all three routes. -->

## Train, select, refit

| Task | Python | R | MATLAB/Octave | JavaScript |
| --- | --- | --- | --- | --- |
| Any pipeline with the models of the language | `nirs4all.run` | `nirs4all_run`, with a step made by `nirs4all_controller`, `nirs4all_operator` or `nirs4all_torch` | `run` with a `controller`, or with `octave:` in the model step | `run` with a `controller`, and in Node.js with `javascript:` in the model step |
| Pipeline of Methods operators, with folds, selection and refit | `core.run_pipeline` | `nirs4all_run` | `run` | `run` |
| SNV, Savitzky-Golay and PLS, with a search on components | `core.run` | `nirs4all_run`, with these three steps in the recipe | `run` | `run` |
| Portable JSON or YAML recipe, with one split or none | `core.run_portable_pipeline` | `nirs4all_run`, with the path or the text of the recipe | `command('portable-pipeline-run', ...)` | `command('portable-pipeline-run', ...)` |
| Read a table, a folder or a configuration as a dataset | `nirs4all.run` with its path | `nirs4all_dataset`, `nirs4all_run` with its path | `dataset`, `run` with its path | `dataset`, `run` with its path in Node.js |
| Follow a run, task by task | `nirs4all.run` with `progress` | `nirs4all_run` with `progress` | `run` with `progress` (not in MATLAB) | `run` with `progress` |
| Several sources (spectra, series, metadata) | `nirs4all.run` with an IO dataset, `nirs4all.run_multimodal` | `nirs4all_run_multimodal` | `runMultimodal` | `runMultimodal` in Node.js |

Limits of the shared functions:

- `run_pipeline` takes an ordered list of Methods steps and a list of candidate
  parameters for the final model. Branches, merges and `_or_` alternatives need a
  recipe with the schema `dag-ml.pipeline-dsl.v1`.
- `run` takes one complete numeric source and one regression target. It compares 2 to
  32 numbers of components on two folds (more in JavaScript), on the raw spectra or after SNV and
  Savitzky-Golay.
- `run_multimodal` takes explicit rules for missing sources and one model per
  target.
- In R, MATLAB/Octave and Node.js these functions call the Core command line
  program and the Methods library. Both must be installed.

## Read a run and its models

| Task | Python | R | MATLAB/Octave | JavaScript |
| --- | --- | --- | --- | --- |
| Run several recipes on several datasets, and list the failed ones | `core.run_pipelines` | `nirs4all_run` with lists of recipes and datasets | `run` with a cell of recipes or datasets | `run` with an array of recipes or datasets |
| Read the best rows, the report and the notices, with the parameters of each row | `core.RunResult` | `nirs4all_results` | `results` | `results` |
| Take the final model of a row | `core.RunResult.model_of` | `nirs4all_model` | `model` | `model` |
| Write the results and the model as an experiment | `core.RunResult.save` | `nirs4all_save_experiment` | `saveExperiment` | `saveExperiment` in Node.js |
| Write the `.n4a` file of a run | `core.NativePipeline.export` | `nirs4all_export` | `export` | `export` |
| Read the `.n4a` file of a run or of one fit | `core.load_model` | `nirs4all_load_model` | `loadModel` | `loadModel` |
| Know whether a run trained on a dataset | `core.NativePipeline.trained_on` | `nirs4all_trained_on` | `trainedOn` | `trainedOn` |
| Find the columns that hold the bands of the training | `core.training_columns` | `nirs4all_training_columns` | `trainingColumns` | `trainingColumns` |
| Cut new measured values into the classes of the training, for a score | `core.scoring_targets` | `nirs4all_scoring_targets` | `scoringTargets` | `scoringTargets` |
| Say what each variant of a recipe changes from the first one | `core.generator.describe_variants` | `nirs4all_expand_recipe` with `changes = TRUE` | `expandRecipe(..., 'changes', true)` | `expandRecipe(recipe, { changes: true })` |
| List the recipes that a recipe with generators stands for | `core.generator.expand_spec` | `nirs4all_expand_recipe` | `expandRecipe` | `expandRecipe` |
| Know the number of columns after each step of a recipe, before a run | `core.pipeline_columns` | `nirs4all_pipeline_columns` | `pipelineColumns` | `pipelineColumns` |
| List the words of the recipe language | `core.generator.recipe_keywords` | `nirs4all_get_keyword_registry` | `getKeywordRegistry` | `getKeywordRegistry` |

- These functions give the same numbers in each language. `conformance/functions` holds the data
  and the answers that the tests of each language read.
- The places that Core gives, such as those of a failed recipe or of the rows of an explanation,
  start at 0. The columns of the bands of a training start at 0 in Python and JavaScript, and at 1 in
  R and MATLAB/Octave, as the columns of a matrix there.
- `run` of a model has the warnings, the notices, the seeds and, in `operators`, the library and the
  version that ran each step of another language (`core.RunResult.operators` in Python).
- On a page, the functions of this table, of the intervals and of the robustness run in the
  WebAssembly engine, with the searches, the explanations and the charts as SVG. A page reads and
  writes the bytes of a `.n4a` file, and reads the calibration that a file holds. It refuses
  `workspace`, `checkpoint`, `nJobs`, `saveExperiment` and the `storage` of a search, which need
  folders or processes, and it writes no calibration into a file.

## Predict and retrain

| Task | Python | R | MATLAB/Octave | JavaScript |
| --- | --- | --- | --- | --- |
| Predict with the result of `run` | `nirs4all.predict`, `core.predict` | `nirs4all_predict` | `predict` | `predict` |
| Predict with the result of `run_pipeline` | `core.NativePipeline.predict` | `nirs4all_predict` | `predict` | `predict` |
| Retrain a complete recipe on new data | `nirs4all.retrain`, `core.retrain` | `nirs4all_retrain` | `retrain` | `retrain` |
| Keep the fitted preprocessing and fit the model on new data | `core.retrain_model`, `nirs4all.retrain` with `mode="transfer"` | `nirs4all_retrain` with `mode = "transfer"` | `retrain` with `'mode', 'transfer'` | `retrain` with `mode: 'transfer'` |

## Tune

| Task | Python | R | MATLAB/Octave | JavaScript |
| --- | --- | --- | --- | --- |
| Search the pipelines and the parameters of their models | `nirs4all.run` with `tuning`, `core.run_pipeline` with `tuning` in the recipe | `nirs4all_run` with `tuning` | `run` with `tuning` in the recipe | `run` with `tuning` |
| Search the parameters inside each training fold | `nirs4all.run` with `finetune_params`, `core.run_pipeline` with `finetune_params` in the model step | `nirs4all_run` with `finetune_params` in the model step | `run` with `finetune_params` in the model step | `run` with `finetune_params` in the model step |
| Native search | `core.tune` | `nirs4all_run` with `tuning` | `command('tuning-run', ...)` | `command('tuning-run', ...)` in Node.js |
| Resume a study | `core.resume_tuning` | `nirs4all_run` with `tuning = list(storage = , resume = TRUE)` | `command('tuning-run', ...)` with the stored study | `command('tuning-run', ...)` with the stored study in Node.js |
| Make a list of parameter combinations | `core.generate` | `nirs4all_generate_variants` | `generateVariants` | `generateVariants` |

A search takes Methods operators and the operators of the host language. See
[Search pipelines and parameters](native_pipeline_contract.md#search-pipelines-and-parameters).
The search with `engine: optuna` is in Python only.

The native search has a fixed content: a PLS model with one to three components and
its scaling, at most 256 trials. It is the same in all languages.

## Stack

| Task | Python | R | MATLAB/Octave | JavaScript |
| --- | --- | --- | --- | --- |
| Stack any models | `nirs4all.run` with `branch` and `merge` | `nirs4all_run` with a merge of predictions in the recipe | — | — |
| Stack Methods regressors | `core.run_pipeline(stack=...)` | `nirs4all_run` with a merge of predictions in the recipe | `run` with a merge of predictions, or a `stack` recipe | `run` with a merge of predictions, or a `stack` recipe |

The Methods stack has one target and a linear second-level model.

## Calibrate and test robustness

| Task | Python | R | MATLAB/Octave | JavaScript |
| --- | --- | --- | --- | --- |
| Intervals or class sets for any predictions | `core.calibrate_predictions`, `core.apply_calibration`; `nirs4all.calibrate`, `nirs4all.predict_calibrated` for intervals | `nirs4all_calibrate_predictions`, `nirs4all_apply_calibration` | `calibratePredictions`, `applyCalibration` | `calibratePredictions`, `applyCalibration` |
| Calibrate a model from `run_pipeline` on new labelled rows | `core.calibrate_pipeline` | `nirs4all_calibrate` | `calibrate` | `calibrate` |
| Intervals or class sets of its predictions | `core.predict_intervals` | `nirs4all_predict_calibrated` | `predictCalibrated` | `predictCalibrated` |
| Intervals for a model from `run` | `core.calibrate`, `core.predict_calibrated` | `nirs4all_calibrate`, `nirs4all_predict_calibrated` | `calibrate`, `predictCalibrated` | `calibrate`, `predictCalibrated` |
| Coverage and width of the intervals | `nirs4all.conformal_metrics` | `nirs4all_conformal_metrics` | `conformalMetrics` | `conformalMetrics` |
| Groups with their own intervals | `core.calibrate_predictions(group_by=...)`, `nirs4all.calibrate` with groups | `nirs4all_calibrate_predictions` with `groups` | `calibratePredictions` with `group_by` | `calibratePredictions` with `group_by` |
| Robustness of a model from `run_pipeline`: noise, offset, slope, scale, shift, other augmentations | `core.pipeline_robustness`, `nirs4all.robustness` | `nirs4all_robustness` | `robustness` | `robustness` |
| Change the spectra for a model outside a recipe | `core.change_spectra` | `nirs4all_change_spectra` | `changeSpectra` | `changeSpectra` |
| Robustness of any predictions | `core.robustness_report`, `nirs4all.robustness` | `nirs4all_robustness_report` | `robustnessReport` | `robustnessReport` |
| Robustness to noise of a model from `run` | `core.robustness` | `nirs4all_robustness` | `robustness` | `robustness` |

Calibration of the standard `.n4a` archive (`calibrate_n4a_native`) exists in Rust
only.

Robustness is measured on a fitted model that stays fixed, unless `pipeline_robustness` has the
mode `structural_refit`, which fits the recipe again on changed training spectra. In the mode
`clean_frozen` the calibration saw other spectra than the evaluated ones, and the guarantee of
its intervals is marked `invalidated`: the coverage is then a measure, not a promise.

## Explain

| Task | Python | R | MATLAB/Octave | JavaScript |
| --- | --- | --- | --- | --- |
| New rows after the fitted steps of a pipeline or an archive (command `pipeline-transform`) | `nirs4all.transform`, `core.NativePipeline.transform` | `nirs4all_transform` | `transform` | `transform` |
| SHAP values of the predictions of a pipeline or an archive (command `pipeline-explain`) | `nirs4all.explain`, `core.NativePipeline.explain` | `nirs4all_explain` | `explain` | `explain` |
| Linear SHAP values from the coefficients of a model (`diagnostics.explain.linear_shap`) | `nirs4all.explain` | `nirs4all_command("numerical-procedure-run", ...)` | `command('numerical-procedure-run', ...)` | `command('numerical-procedure-run', ...)` |

The JavaScript package `@nirs4all/methods` has explanation functions for its own
models. They are not connected to the `nirs4all` package.

## Archives

| Task | Python | R | MATLAB/Octave | JavaScript |
| --- | --- | --- | --- | --- |
| List the content of a `.n4a` file | `nirs4all.inspect_n4a` | `nirs4all_inspect_n4a` | `inspectN4a` | `inspectN4a`, `openN4aContainer` |
| Train and write a standard `.n4a` file | `core.produce_n4a_native` | `nirs4all_command("n4a-produce", ...)` | `command('n4a-produce', ...)` | `produceN4aNative` |
| Predict from it | `core.predict_n4a_native` | `nirs4all_command("n4a-predict", ...)` | `command('n4a-predict', ...)` | `predictN4aNative` |
| Retrain from it | `core.retrain_n4a_native` | `nirs4all_command("n4a-retrain", ...)` | `command('n4a-retrain', ...)` | `retrainN4aNative` |
| Export a trained pipeline with models of the language | `core.RunResult.export` | `nirs4all_export` | `export` | `export` in Node.js |
| Write a linear model in ONNX | `nirs4all.export_onnx_linear` | None: it converts the models of scikit-learn. `nirs4all_export` writes the `.n4a` file of a run | — | `writeOnnxLinear`, from an ONNX graph that you supply |
| Predict from that ONNX model | `core.predict_onnx_linear` | None: R has no ONNX Runtime of its own | — | `predictOnnxLinear` |

There are two kinds of `.n4a` files. Open each one with the functions of its row:

- `export` of the result of a run writes a file for `loadModel` and `predict`, in every language.
- The functions of the row "Train and write a standard `.n4a` file" write a file for the
  row "Predict from it". Every language opens the files of the others.
  [A first model](getting_started.md#a-first-model-in-r-javascript-octave-rust-or-the-command-line)
  shows the code in each language.

An archive with scikit-learn or PyTorch objects can be listed in every language and
executed in Python only. A model of Methods operators can be executed in every
language that supports its archive profile. The
[archive compatibility page](N4A_COMPATIBILITY.md) and the
[execution profiles](EXECUTION_PROFILES.md) give the details.

## Projects (workspaces)

| Task | Python | R | MATLAB/Octave | JavaScript |
| --- | --- | --- | --- | --- |
| Save the results of a run | `nirs4all.run(workspace_path=...)`, `core.save_workspace` | `nirs4all_run` with `save_artifacts` and `workspace_path` | `run` with `workspace`, `workspace` | `run` with `workspace`, `workspace`, in Node.js |
| Open a project and list its runs | `core.open_workspace` | `nirs4all_open_workspace`, `nirs4all_workspace` | `openWorkspace` | `openWorkspace` in Node.js |
| Keep each run, finished or failed | `core.run_pipeline(..., workspace=)` | `nirs4all_run` with `workspace_path` | `run` with `workspace` | `run` with `workspace` in Node.js |
| List runs with their status, named recipes, merge, export a model | `find_runs`, `find_recipes`, `save_recipe`, `merge`, `export_model` of an open project | `nirs4all_workspace` | `workspace` | `workspace` in Node.js |
| Read predictions and scores | `core.open_workspace(...).query_predictions` | `nirs4all_workspace`, `nirs4all_results` | `workspace`, `results` | `workspace` in Node.js, `openExperiment`, `results` |
| Predict with a stored model | `nirs4all.predict(chain_id=...)`; `session` of an open project for Methods models | `nirs4all_model`, `nirs4all_predict` | `session`, `loadSession` | `session`, `loadSession` in Node.js |
| Export and import a snapshot (`.n4w`) | `export` of an open project, `core.import_workspace` | `nirs4all_workspace(workspace, "pack", ...)`, `nirs4all_import_workspace` | `openWorkspace(...).export`, `importWorkspace` | `openWorkspace(...).export`, `importWorkspace` in Node.js |

- A run with `workspace` keeps itself in the project. Without it, saving is an explicit call with a
  Core operation such as `create`, `append` or `import_experiment`.
- Outside Python, only models made of Methods operators can predict from a project.
- A browser reads the results of an experiment from the bytes of its files. It cannot open a project.

See [workspace clients](workspace-session-bridge.md) and the
[native workspace reference](native_workspace.md) for examples.

## Other languages

Rust has the native functions behind these SDKs. Go can read projects and use the
Core command line program. The [capability matrix](CAPABILITIES.md) lists the
execution profiles by language and the tests behind them.
