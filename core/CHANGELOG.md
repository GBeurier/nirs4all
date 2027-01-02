# Changelog

## [Unreleased]

- A step of a recipe can name the file of a trained model or transformer, as `{"model": "network.onnx"}` or `{"preprocessing": "scaler.joblib"}`. The run uses it without training it, and the exported `.n4a` holds it. Core reads `.onnx` and `.n4a` for every language that uses the command line or the Python package. Python reads joblib, pickle, Keras and PyTorch files, and R reads `.rds`.
- `predict` accepts any `.onnx` file. ONNX Runtime support is now in the default build: set `ORT_DYLIB_PATH` to its shared library.
- A recipe without a model runs on spectra alone. Each step learns from the training rows and the answer has the rows after each step. Only a model, or a method that reads the targets, needs them.
- `refit` takes the criteria of its rank, `{"top_k": 2, "ranking": "mean_val", "metric": "mae"}`, or a list of them. A refit that fails leaves the cross-validation and the other refits. When it is the refit of the best pipeline, the next one that has a refit predicts, and a warning names it.
- `prediction_names` names the outputs of a model that no target scores, as the risk of PLS-Cox, in a recipe of steps. The answer has the predictions of each fold, and the run predicts, exports and trains again.
- A network of a host reads the views of `feature_augmentation` as channels. It declares `reads_views` and receives the widths of the views in `views`. `force_layout` beside it chooses another input.
- The answer of a host to a `fit` can have a `note`, which becomes a warning of the run.
- Recipes with a model and recipes without one do not run in one call. The message says what to write.
- `{"merge": "mean"}` before a model does the same as the mapping with `aggregate`.
- The steps between a branch and its merge, or the end of the recipe, run on every branch: transforms, `y_processing`, `exclude`, `sample_augmentation` and several models, with `finetune_params` or a generator. Only plain models could follow a branch.
- The list of a group of `by_metadata` holds several models, `exclude`, `sample_augmentation`, `feature_augmentation`, `concat_transform` and other branches, which learn from the rows of the group. A model after the groups, without a merge, gives one model for each group.
- `{"branch": {"_or_": [...]}}` before a model gives one branch for each choice, with the name of the choice.
- `null` is a choice of `y_processing` and of the other steps that can be absent, and `y_processing_params` holds the parameters beside the class.
- An augmenter of `transformers` can have its own scope, `{"transformer": ..., "variation_scope": "batch"}`.
- `concat_transform` takes a `name`, and another `concat_transform` in its list or in the list of `feature_augmentation`.
- `proba` beside `"predictions"` in a merge holds for every branch, `na_policy: ignore` leaves the missing values to the operator, and `auto_transfer_preproc` takes `true` or the name of a preset.
- `auto_transfer_preproc` takes `preset` and `side_by_side`.
- `auto_transfer_preproc` takes short names as candidates, such as `snv`, `msc` and `snv>d1`. An option of nirs4all 1.6 is refused with the new word.
- `exclusion_chart` takes `color_by`, `n_components`, `title`, `partition` and `show_legend`, and `augment_chart` takes `max_samples`, `alpha_original` and `alpha_augmented`. The title says how many rows of how many are drawn.
- `run` on the command line says what is missing: `--run-id`, `--methods-library`, or the prefix `python:` and the variable `NIRS4ALL_HOST_PYTHON` for an operator of Python. [Command line](docs/command_line.md) has a complete example.
- A model can follow the mean of the branches: `{"merge": {"predictions": "all", "aggregate": "mean"}}`, then the model.
- `pipeline_diagram` also draws a recipe before its run, from `pipeline` and `dataset`.
- `robustness` takes `prediction_noise` and `prediction_bias`, which change the predictions alone.
- The Python `export_model` also writes a model of n4m, and the formats of Keras, PyTorch, n4m, XGBoost and CatBoost. It says when the recipe has steps that the file does not hold.
- Every language reads datasets with IO 0.9. A fold file that names samples is joined by name, and no longer by position.
- Calibration accepts repeated scans named by their sample, and `predict_calibrated` accepts the same names. The model keeps the names of its repeated training samples, so that an overlap with the calibration is found.
- `remove_tag` removes a tag of a dataset in every language, and the signal type of spectra with missing cells is found on the other cells.
- The numeric column names of a table have no unit, as those of a file. Declare `unit`.
- The intervals stay `not checked` when the training does not know the unit of the scans.
- A workspace session finds the installed Methods library as the other functions do, and `N4M_LIB_PATH` can name a folder everywhere.
- A neural ONNX archive accepts a model trained on wavelengths.
- The Python `onnx` extra accepts ONNX Runtime 1.23.2 or later in the 1.x series.
- The Python host gives XGBoost the classes 0 to n - 1, and returns those of the dataset.
- On the command line, the `dataset` of `run`, `retrain`, `predict` and `pipeline_columns` can name a file or hold a configuration, as in the other languages.

### Removed

Each format now has one version, and this release reads its own files only. Train the models again, and keep the earlier installation for the earlier files.

- `run_multimodal` and its recipe with `source_policies`. `run` accepts several sources.
- The recipe forms with `candidates`, `bases` or `steps` beside the list of steps, and the commands `n4a-produce`, `n4a-predict`, `n4a-retrain`, `portable-pipeline-run` and `stack-export-affine`. Use `run`, `export`, `predict` and `retrain`.
- The short names `n4m.PLS`, `n4m.SNV` and the others. Write the method, such as `n4m:models.pls.pls_regression`.
- The readers of the DAG-ML Packages V2 and V3, `capability_manifest`, and the workspace operations `append` and `predict`.
- `inspect_n4a` gives the list of members in `readability.manifest` for every file.
- The functions that install Python and R environments: `resolve_python_runtime`, `resolve_r_runtime`, `prepare_python_runtime`, `prepare_r_runtime`, `bind_training_runtimes` and `restore_runtimes`, with the workspace operations `import_training`, `export_training`, `import_host_experiment`, `query_observations`, `runtime_inventory`, `plan_installations` and `verify_installations`. Install the other language yourself and name its program in `NIRS4ALL_HOST_PYTHON` or `NIRS4ALL_HOST_R`.

## [0.11.3] - 2026-12-31

- Exchange one fitted dense ReLU regressor across Python, Rust, R, JavaScript/WASM and MATLAB/Octave with the [neural prediction profile](conformance/README.md#neural-models-in-onnx). The archive binds the graph to named inputs, targets and representations. Optional fitted standardization preserves double precision up to the network input.
- For prediction in Rust, R and MATLAB/Octave, install the CLI with `cargo install nirs4all --version 0.11.3 --locked --features onnx-runtime --bin nirs4all-core-archive` and set `ORT_DYLIB_PATH` to a trusted ONNX Runtime 1.23.2 shared library. Python uses the `onnx` extra and browser clients supply ONNX Runtime Web.
- Existing linear archives keep their original profile. Neural archives support prediction only.

## [0.11.2] - 2026-12-30

- The MATLAB and Octave binding can call Core on Octave 8.4. The command launcher used a reserved name on that version.
- The five-host check installs the R package for 64-bit identity fixtures and isolates the native Optuna refusal from the external Python interpreter.

## [0.11.1] - 2026-12-30

- Scoring reads the cells of pandas 2 validity masks and prediction tables while preserving column names and missing values.
- Python pipeline operations, diagnostics and column inspection now locate the installed Methods library when no path is supplied. An explicit path takes precedence over `N4M_LIBRARY_PATH`, then `N4M_LIB_PATH`.
- The Python Methods extra requires scikit-learn 1.6 or newer for estimator tags.

## [0.11.0] - 2026-12-30

Core 0.11 refuses earlier `.n4a` training archives and workspaces, including those from Python 1.10. Keep the old installation for prediction or train again in a new folder.

### One recipe in each language

- Runs with many variants build model descriptions and link fold scores faster.
- `run(pipeline, dataset)` trains the same JSON or YAML recipe from Python, R, Octave and JavaScript. Use `nirs4all_run` in R and `nirs4all.run` in Octave.
- Rust and the command line accept the same recipe in `pipeline` and the data in `dataset`. See the [function table](conformance/api.yaml) for each language’s arguments and results.
- Use `operator` to name a step and set its parameters. `get_keyword_registry` lists the recipe vocabulary.
- `expand_recipe` shows which choices made each variant. With `changes: true` it describes the differences from the first variant.
- `generate_variants` expands a recipe from `start` up to but excluding `stop`. Use `generate` for lists of choices.
- `pipeline_columns` estimates the number of columns after each step and flags impossible fits before training.
- See the [DAG-ML changelog](https://github.com/GBeurier/dag-ml/blob/main/CHANGELOG.md) for recipe steps and the [IO changelog](https://github.com/GBeurier/nirs4all-io/blob/main/CHANGELOG.md) for files and dataset configurations.

### Datasets

- A target without a name is matched by position in every language, including when a run reads a raw dataset record.
- `dataset` accepts named tables alongside files in a configuration. Use `feature_names`, `unit` and `target_names` to label measurements.
- `rows` selects samples by partition, name or metadata and shows the origin of each copy. `x`, `y`, `metadata` and `metadata_numeric` take the same selector.
- `x_rows` reads spectra in the order of the requested sample IDs. `bands` gives the axis in the requested unit.
- In JavaScript, `dataset(...).warnings` holds what IO said about the last reading or edit.
- `dataset_summary` lists counts and declarations. `signal_type` reads or detects the kind of signal for one source.
- `add_samples`, `add_targets` and `augment_samples` append observations, measurements and copies. Added spectra follow the existing source and band order.
- Edit columns with `add_metadata`, `add_metadata_column` and `update_metadata`. Use `set_tag` and `get_tag` to mark and find selected rows.
- `declare` sets groups, repeated scans and independent units. `set_folds` assigns training and validation rows by sample.
- `independent_unit_ids` gives each specimen total weight one in a fit and one prediction in the score. Unequal scan counts require steps that accept sample weights.

### Training and search

- Give `run` lists of recipes and datasets to fit every pair. Each pair gets the full search budget.
- A recipe of transformations alone returns the processed spectra for training and held-out rows, with band positions when known.
- `selection` chooses the validation metric. Supply a separate `test_data` table to measure performance after selection.
- `target_source` in `fit_inputs` supplies paired reference spectra for instrument transfer. Prediction needs only the instrument used for the features.
- `auto_transfer_preproc` compares preprocessing chains across instruments and sends the best three to cross-validation by default.
- `prediction_names` names the unscored outputs of a fixed model, such as a single risk fitted from time and event.
- `tuning` searches named steps across a recipe. `finetune_params` searches one model within each training fold and again for the final fit.
- `score_data` reserves rows to judge trials. An interval search can use separate `calibration_data`.
- Set `n_jobs` on the run to train folds in parallel. Trials within a search run in sequence.
- `progress` reports completed work and `tuning.progress_callback` can stop the search.
- `checkpoint` keeps completed folds after an interruption. To continue a search, reuse its `storage` with `resume: true`.
- `refit` can keep several models with `top_k` or skip the final fit with `false`. An explicit setting takes precedence over the recipe.

### Results, prediction and retraining

- `results` ranks models by validation score with `top` and `best`. Use `query` to filter rows and `arrays: false` to read scores alone.
- `results` with `choices` lists what each final model chose while fitting, such as the operators and chains of an AOM model with the score of each candidate.
- `results` with `report` gives one row per model and dataset. `compare` scores two models on the samples both predicted.
- `by_repetition` joins scans before scoring or plotting. Choose `mean`, `median` or `vote` with `repetition_method` and set `repetition_exclude_outliers` to omit outliers.
- `diagnostics` scores supplied arrays or reports both the pooled validation score and the mean of the fold scores.
- `model` selects the refitted pipeline of a result row, including from a workspace or a saved run. Without a row it selects the winner.
- `predict` returns class labels in `y_pred`, model values in `raw_values` and probabilities in `y_proba` when available.
- `training_columns` locates the fitted bands in new spectra. Core skips additional named bands with a warning and refuses a missing band.
- `transform` returns the rows after a fitted step.
- `scoring_targets` applies the cut points learned during training to new measurements before scoring classes.
- `session` keeps a recipe, its options and the latest fit. `load_session` starts from a saved model.
- `retrain` with `mode: full` repeats selection and search using the folds and repeated scans of the new data. A different pipeline can win.
- `mode: transfer` keeps the fitted preprocessing and fits the last model once on the new training rows. Use `new_model` to replace that model.
- `trained_on` checks whether a dataset matches the training data.

### Calibration and robustness

- `calibrate` uses held-out rows selected by `selector`. For `calibrate_predictions`, supply measurements, predictions and sample IDs.
- `unit` counts repeated observations once and `group_by` gives each group its own intervals. Use `multi_target_policy: joint_max` for coverage of all targets together.
- `apply_calibration` returns intervals or sets of classes. `predict_calibrated` attaches intervals to a prediction and `conformal_metrics` measures their coverage and width.
- `training_overlap` reports how Core checked the calibration rows. A detected overlap with rows used to fit or choose the model invalidates the coverage guarantee.
- `change_spectra` applies one disturbance to selected sources. `robustness` compares predictions on the original and changed spectra by target and group.
- Choose `clean_frozen` to keep the calibration, `matched_recalibration` to calibrate on changed rows or `structural_refit` to train again.
- `robustness_report` compares supplied predictions. `robustness_rows` gives one row per scenario, slice, target and coverage.

### Explanations and charts

- `explain` measures the contribution of each band or group to a prediction through the fitted steps. `group_ranges` must stay within one source.
- For a fitted native regressor, `vip`, `selectivity_ratio` and `coefficients` describe the columns entering the model. The spectral chart labels these separately when preprocessing changes the bands.
- Use `include_rows` to draw `spectral`, `beeswarm` and `waterfall` charts from an explanation.
- `chart` draws spectra, targets, predictions and scores. `chart("folds")` with a dataset and a recipe previews the split before fitting.
- `compare_preprocessings` ranks treatments by the mean improvement in the distance between dataset centres or in their spread.

### Workspaces and files

- Browser archives keep profile V2 and use DAG-ML execution bundle V3. Archive V3 uses refit execution bundle V4.

- Use `get_active_workspace` and `set_active_workspace` to check or change where runs go. Set `save_artifacts: false` to keep a run in memory.
- A workspace keeps search trials and all retained refits. It records a failed run with its error message.
- `workspace` can merge projects, remove runs and back up a project with its recipes, calibrations and robustness reports. `import_workspace` restores a snapshot to a new folder.
- `export` saves a run in `.n4a` or a `run_multimodal` model in `.json`. `load_model` recognizes the contents and also opens experiment folders.
- Use `inspect_n4a` to list archive contents without loading fitted objects, even when the model needs another host to run.

### Operators from several languages and web pages

- One recipe can combine `n4m:`, `python:`, `r:`, `octave:` and `javascript:` steps. Set the [host programs](docs/host_programs.md) for the other languages before fitting or predicting.
- With `controller`, Octave and JavaScript callbacks can split samples, filter rows and make training copies as well as fit models.
- On a web page, `dataset` accepts selected files or named byte arrays. Supply `files` alongside a configuration to read its tables by name.
- `run` uses WebAssembly on a page and the Core program in Node.js. Both accept JavaScript models and ml.js estimators.
- JavaScript can package a linear ONNX graph with `write_onnx_linear` and run it with `predict_onnx_linear` and a supplied ONNX runtime.
- On a page, `export` returns bytes for download and `open_experiment` takes the files of an experiment. Use Node.js for workspaces, search checkpoints and `run_multimodal`.

### Command line

- `nirs4all-core-archive help` lists the [commands](docs/command_line.md). `recipe-check` and `recipe-variants` describe a recipe without fitting it.
- `dataset-check` lists missing files and unused settings. `dataset-diff` compares two configurations.
- `workspace-runs` lists finished and failed runs. `workspace-best` ranks models within each dataset and `workspace-searches` lists trials for a given `--run-id`.

### Removed or renamed

- Experiments require an uncompressed `predictions.parquet` so that a web page can read them. Use `save_experiment` to write the files.
- Use `run_id` in place of `native_run_id` or `sdkRunId` in workspace records. Replace `nativeWorkspaceCapabilities` with the `workspace-capabilities` command.
- For `nirs4all.experiment.v2` use `open_experiment` and `results` in place of `result_view.json`. Use Core 0.10 for version 1 folders.
- Replace `seed` with `random_state` in `generate` and in robustness scenarios. Omit the old `observed` scenario because `reference` holds the original predictions.
- Replace the PLS shortcut `run(data, components=..., preprocessing=...)` with `run(pipeline, dataset)`. Put preprocessing steps and the choices of `n_components` in the recipe.
- Replace `run_pipeline`, `runPipeline`, `run_portable_pipeline` and `runPortablePipeline` with `run`, putting the recipe first. Use `predict`, `retrain` and `export` on the result.
- Replace `load` and `loadWorkflow` with `load_model`. Replace `exportWorkflow` with `export` to a `.n4a` file.
- Read `y_pred` on the result of `predict` in place of a workflow replay record. Pass `sample_ids` for stable names because generated prediction IDs start at `predict:1`.
- Replace `tune`, `resumeTuning`, `loadTuning`, `exportTuning`, `tuneBrowser` and `loadBrowserTuning` with `run` and `tuning`. Use `storage` outside a browser to keep trials.
- Replace `export_calibrated` or `exportCalibrated` with `calibrate` and `archive` on a model file. Replace `load_calibrated` or `loadCalibrated` by passing the file to `apply_calibration`.
- For `predict_calibrated`, pass a calibration and a prediction. Give `conformal_metrics` the resulting prediction and measured values.
- Replace `robustness(model, X, y)` with `robustness(model, data, scenarios)`. Specify `spectral_noise` explicitly because the default list of disturbances is empty.
- Replace `native_workspace` or `nativeWorkspace` with `workspace`. Reopen a workspace after another writer changes its revision.
- `copy_run_to_native`, `copy_sdk_v5`, `verify_sdk_v5` and `restore_sdk_v5` are gone. Use Core 0.10 for those backups.
- In Python, install and import `nirs4all`. The compiled `nirs4all_core` wheel is internal and the `n4a` import is gone.
- Replace Python `Dataset` and `PortableDataset` construction with `dataset`. Replace `parse_execution_plan` with `expand_recipe` and `pipeline_columns`.
- Replace Python `save_workspace` with `create_workspace` and `workspace-import` for each experiment. Use the `workspace` command in place of `nirs4all_core.workspace_cli`.
- Drop `engine` from Python `Workspace.session`. Use `load_session` on the exported model for a Python session.
- Replace Python archive readers and replay helpers with `inspect_n4a`, `load_model` and `predict` for current models. Use `n4a-read` for individual members.
- Replace Python `tune`, `resume_tuning`, `load_tuning` and `load_browser_tuning` with `run` and `tuning`. For the selected model use `load_model`.
- Import upstream Python packages directly. Use `nirs4all.__all__` for exports in place of the facade and topology lists.
- In Octave and JavaScript use `snake_case` for functions, arguments and fields, including `run_multimodal`, `sample_ids` and `run_id`. Use `predict` for `predictMultimodalArchive` and `predict_multimodal_archive`.
- In Octave replace `resultView`, `resultCompare` and `resultPredictions` with `results` and `report`, `compare` or `query`.
- In Octave, pass targets as the second argument of `dataset`. Drop the program path from `dataset`, `open_workspace` and `import_workspace`.
- Replace Octave `nativeCli`, `workflowCli` and `workspaceCli` with `command`. Set `NIRS4ALL_CORE_CLI` and `N4M_LIBRARY_PATH` in the environment.
- Replace Octave `n4aInspect` with `inspect_n4a`. Use `command` for `n4a-read`, `n4a-write`, `n4a-produce`, `n4a-predict` and `n4a-retrain`.
- Replace Octave `roleOperation` with `command` and `role-fit`, `role-apply` or `role-select`. For `runNumericalProcedure` and `runProcedureCharts` use `numerical-procedure-run` and `procedure-charts-run`.
- Replace Octave `loadPipelineDefinition` and `portableClassNames` with `command` and `recipe-read` to inspect the steps. Use `get_keyword_registry` for the recipe vocabulary.
- In JavaScript replace `runBrowserPipeline`, `runBrowserPortablePipeline` and `runStagedSelectionPipeline` with `run`. Replace `loadBrowserPipeline` and `predictBrowserPipeline` with `load_model` and `predict`.
- Use `await` with JavaScript `capability_manifest`, `load_pipeline_definition` and `portable_class_names`. Read execution profiles from the manifest.
- Replace JavaScript `importUpstream` and `loadPortableStack` with direct imports or the individual WebAssembly loaders. Use `use_wasm` to supply a module.
- Replace `createN4mModelController`, `createRandomForestController` and `N4mRolePipeline` with recipe steps. Use `controller` for a custom model.
- The npm subpaths `methods/n4m-estimator-controller`, `methods/n4m-optimizer` and `methods/multimodal_dataset_replay` are gone. Use `run`, `tuning` and `predict`.
- For `runBrowserNumericalProcedure` use `numerical-procedure-run` on desktop. Replace `methods/n4m-procedure-chart` and the JavaScript chart procedure helpers with `procedure-charts-run` or the [Rust functions](bindings/rust/nirs4all/src/procedure_charts.rs).
- Replace JavaScript `writeNativePredictorPackage` and `writeNativeRefitPackage` with `export`. Use `calibrate` for `calibrateNativePackage`.
- For `ml-knn`, set `allow_training_rows_in_artifact: true` only if the model may store training rows.
- In JavaScript pass unsafe integer parameters as `BigInt`. For spectral matrices use numbers and mark missing cells with `null` or `NaN`.
- Replace the CLI commands `workflow-run`, `pipeline-run` and `tuning-run` with `run`. Use `search_checkpoint` with `storage` and `resume` to continue.
- Replace `workflow-predict` and `pipeline-predict` with `predict`, `pipeline-retrain` with `retrain` and `pipeline-export` with `export`.
- Replace `workflow-load`, `pipeline-load` and `tuning-load` with `load_model` for a saved model.
- Replace `native-multimodal-run` with `run_multimodal`. Use `dataset` and `predict` in place of `dataset-u07-sources`, `multimodal-replay-inputs` and `multimodal-predictor-check`.
- Replace `conformal-calibrate` with `calibrate`. For `conformal-load`, `conformal-predict` and `conformal-metrics` use `apply_calibration` with the archive and predictions, adding `y_true` for coverage.
- Replace `experiment-open`, `experiment-save` and `training-result-view` with `open_experiment`, `save_experiment` and `results`.
- Replace `inspect` and `n4a-inspect` with `inspect_n4a` and `read-member` with `n4a-read`. Use `predict` for current models in place of `replay-process` and `replay-methods`.
- Replace `runtime-resolve-python` and `runtime-prepare-python` with `resolve_python_runtime` and `prepare_python_runtime`. For R use `resolve_r_runtime` and `prepare_r_runtime`.
- Replace `runtime-bind-training` and `runtime-restore` with `bind_training_runtimes` and `restore_runtimes`.
- In Rust replace `run_dense_regression_workflow`, `run_pipeline`, `run_pipeline_typed` and `run_staged_selection_pipeline` with `run`. Replace `run_dense_tuning` with `tuning` in the request.
- Replace Rust `load_spectrum_dataset_package` and `load_spectrum_methods_provider` with `dataset`. Use `inspect_n4a` for `native_package_view`.
- Replace Rust `canonical_pls_training_request`, `native_pipeline_export_training_request` and the dataset package training helpers with `pipeline_workflow::native_pipeline_training_request` or `run` with a PLS recipe.
- Replace Rust `conformal_json` and `robustness_json` calls with `calibrate_predictions`, `apply_calibration` and `robustness_report`. Replace `predict_pipeline` and the old conformal and version 3 replay helpers with `predict` for current models.
- Use `register_methods` in place of `register_methods_runtime_controllers`. Replace `register_methods_with_operands` and `register_methods_runtime_with_operands` by passing operands to `run`.
- Pass `expected` to Rust `save_experiment_results` and `warnings` to `execute_admitted_methods_facet_replay`.
- Rust portable sessions write `nirs4all-core.portable-session.v2`. Use Core 0.11 to read both versions.
- Rust callers of `retrain_n4a_native` must supply `mode` and `random_state` and handle an absent `outcome` after transfer.
- Rust callers must handle `Request` errors and the `Partition` domain mode, and include `index` in experiment results.
- Rust callers building training records must supply `class_labels` and `declared_fold_ids`. Include `target_source` and `target_partition` in fit declarations.
- Rust dataset operands add `sources`, `copies`, `unread_groups`, `not_given` and `classes`. Method declarations add `state_format`, `library` and `code`.

### Results that change

- Folds and fits follow dataset order because sorting sample IDs as text put `s10` before `s2`. In a 24-row example with renamed samples, RMSE changed from 0.703 to 0.593.
- Retrain Rust models fitted from files with declared folds and unsorted observation IDs. Matching fold positions to the original rows changed PLS RMSE from 0.814 to 0.729 in one example.
- Rows sharing an origin or independent unit stay together even across groups because a scan of a training specimen can make validation scores too optimistic.
- JavaScript estimator controllers omit rows outside every fold from the final fit to match the training population used in validation.
- Classification filters, selectors and splitters get consecutive class numbers starting at zero because gaps between numeric labels could change the chosen wavelengths.
- Portable `n4m.Ridge` keeps bands on their original scale to match scikit-learn. Set `scale_x: true` for the previous fit.
- Portable `n4m.SavitzkyGolay` follows Methods, so smoothing uses `window_length: 5`, `polyorder: 2` and `mode: mirror` in place of `11`, `3` and `interp`.
- Portable `n4m.BaggingPLS` and `n4m.RandomSubspacePLS` use the recipe’s `random_state` because the previous fit ignored it. Set `seed: 0` on the model for the old draws.
- [Methods 1.11](https://github.com/GBeurier/nirs4all-methods/blob/main/CHANGELOG.md) changes several PLS defaults. For example, `random_subspace_pls` draws half the bands per model in place of ten.
- Octave preserves very small and very large values because its former JSON conversion rounded numbers below 2.2e-16 to zero and could change the sign above 9.2e18.

## 0.10.0 (2026-12-19)

- Portable regression pipelines now use the preprocessing steps before
  Kennard–Stone to compute distances. This can change the split, fitted
  model and scores of existing recipes. Put the splitter first for raw
  distances. A transform used to design the split is fitted again on
  the fold's training rows for learning. SPXY also uses aligned calibration
  targets. Keep independent test samples outside the calibration population.
- The portable result records splitter parameters and placement. The Rust
  types `PortableSplitter` and `PortablePipelineResult` have new public
  fields. Update struct literals when moving to this series.
- [Native projects](docs/native_workspace.md) can retain an opaque host
  REFIT alongside its verified experiment and controller requirement.
  Inspection and backup do not execute the host state. Trusted replay
  remains a host operation.

## 0.9.0 (2026-12-18)

- Native classification now identifies selection and training influence
  as `selection:balanced_accuracy`. The selection objective was already
  balanced accuracy. The changed ID affects newly authored requests and
  derived fingerprints. Keep existing signed records intact.
- Use [native workspaces](docs/native_workspace.md) for versioned project
  history, explicit dataset retention, linked training packages, verified
  backup and recovery. Inspect metadata without starting a controller.
  Browser clients can inspect retained members of an exported snapshot.
- Use `query_observations` on an imported training pair to inspect selected
  out-of-fold predictions and cross-validation ensembles without opening
  fitted state. The original target masks remain available. Dense results
  V2 projections now refuse unobserved targets because the row format
  cannot distinguish missing values from measured zeros.
- Record approved controller installations separately from portable model
  state. Explicit runtime preparation and restoration operate on trusted
  assets only. Hosts must authorize execution independently.
- Native CLI clients can provide a UTF-8 YAML recipe alongside a JSON
  request. See the [Go example](examples/adapters/README.md) for portable
  recipes, fresh inference and explicit retraining.
- Portable pipeline readers reject repeated keys before execution. Specify
  each split parameter once in JSON or YAML. For example, two different
  `test_size` values could previously select different training populations
  depending on the host. MATLAB and Octave now send the original YAML
  document to the native decoder for both planning and execution.
- Adopt DAG-ML 0.12, Formats 0.5 and IO 0.6. Methods stays on 1.10
  (ABI 2.31) and DAG-ML Data stays on 0.3.
- Browser pipeline retraining preserves the original campaign seed and
  automatic fold count unless explicitly overridden. Previously it reset
  both to defaults, which could change selection and refitted predictions.

## 0.8.0 (2026-12-16)

- Target Methods 1.10 (ABI 2.31). Transfer centroid and spread now use
  pooled PCA. EMSC refuses rank-deficient designs. VSN uses direct SVD
  and stable centering, which can change weak-contrast results. For
  Norris–Williams use `formulation="smooth_then_difference"` in place
  of the removed `nirs4all_0_9_1` preset.
- Since Methods 1.9, fresh fits use the corrected three-channel
  AsLS penalty, explicit unclipped absorbance and requested spline degrees.
  Refit migrated recipes and compare results before reusing prior scores.
- The final Methods 1.7 candidate changes fresh SAPS, mixed-effects, WVC
  and continuum regression fits. WVC now centers the response. Browser
  fANOVA diagnostics use `mean_tree_variance` and `remainder_fraction`.
  Mixed-effects diagnostics return a numeric `fit_state`. Use the same
  Methods revision for the runtime and its bindings when comparing fits.
- Native steps now carry named fit inputs, an augmentation policy and
  explicit permission for state retaining training rows. Update Rust
  struct literals. JSON recipes can omit unused fields. Bind row operands
  by identity and project them after fold selection and training filters.
- Run fixed operations, typed procedures and nested stacks through Core.
  The Python extension exposes `run_numerical_procedure_json`. Browser
  callers must distinguish a fitted model from a split or data result.
  Declare training augmentation as a recipe step. Browser training and
  prediction preserve binary64 input, which can change earlier rounded
  results. See the [catalog comparisons](tests/parity/catalog/README.md).

- Core now owns Methods execution, native replay, checkpoint admission,
  artifact inspection and AOM lowering. Use `nirs4all::methods`,
  `nirs4all_core.methods` or the `nirs4all/methods/` npm subpaths.
  The Core CLI provides the native workflows for R and Octave.
- Follow the [DAG-ML 0.10 wire changes](https://github.com/GBeurier/dag-ml/blob/main/CHANGELOG.md).
  Read `native_hpo_resume_state`, `native_fold_hpo_state`,
  `native_hpo_operation`, `native_hpo_resumed_from_package_fingerprint` and
  `backend_abi`. Variant choices use `native_hpo`. Parallel declarations use
  `build` and `sequential_cpu_v1`. Recreate studies with retired fields or
  pre-rename parallel checkpoints. Native HPO and terminal plan fingerprints
  change. Terminal ports use `procedure_result` and namespaced references.
- Check native bank identity before dispatch and reject mismatched estimator
  roles, formats or missing descriptors on load, export and projection.
  Verify fold studies and checkpoint provenance when reading evidence.
  Generic host search checks classifier and PCA feasibility at fit entry.
  Fixed plans retain preflight admission.

- Adopt Methods 1.10 (native ABI 2.31 and `n4m` 0.7), DAG-ML 0.10 and
  DMD 0.3. IO 0.5 and Formats 0.4 keep the IO bridge on a single DMD
  and Formats series. New fits use the updated Methods catalog and numerical
  behavior.
- Route identified fit operands through standalone Methods role pipelines in
  Rust, Python and WASM. The role capability surface exposes Methods input
  requirements and operations.
- Use DAG-ML's numeric-view provider API and admit each fold set once per
  Core boundary using the campaign and split leakage policies together.
- JavaScript/WASM: `runBrowserPipeline` forwards the IO `wavelength` axis of
  the source and an optional `onTrainingAugmentation` callback to the Core
  Methods estimator controller. A regressor's Methods `train_augmentation`
  step can then use axis-dependent augmenters, and the caller receives the
  controller's per-fold and refit augmentation receipts.
- Rust: select the Methods runtime with one of two exclusive features,
  `methods-dynamic` (default) or `methods-linked` (libn4m mapped by the loader;
  Core opens and copies no library file). `methods_runtime_attestation()` and
  `METHODS_RUNTIME_LINKAGE` report the runtime. A linked build refuses by name
  the three exported-model portable PLS routes. See `docs/METHODS_RUNTIME.md`.
  A dynamic process removes its private libn4m snapshot at exit.
- Role recipes: named Methods fit inputs in Rust (`fit_recipe_with_inputs`) and
  JS (`fitInputs`); typed spectra keep their fitted axis across replay; typed
  calibration retention (the Methods fit keep mask by sample ID); sample-ID row
  inputs (`external_parameter`) and typed `component_scores` of projections.
- Procedure charts: `nirs4all::procedure_charts` (Rust), `runProcedureCharts`
  and its companions (JS/WASM) and `nirs4all.runProcedureCharts` (Octave, via
  `procedure-charts-run`) run DAG-ML procedure-only chart recipes on raw input,
  with target, row-paired int64, fold-ID and reference-population roles and
  feature coordinates. A results-only `.n4a` stores the record and recipe under
  the content types DAG-ML declares; a chart with role inputs is not sealed.
  The effective-input digest covers the rows, the axis and every routed role
  operand.
- `procedure-results-content-types` prints the DAG-ML content types of
  results-only archives; `require_upstream(name, submodule=)` resolves an owner
  submodule.
- `run_staged_selection_pipeline` (Rust) and `runStagedSelectionPipeline`
  (JS/WASM) pass a ranked selection recipe to the DAG-ML staged coordinator.

## 0.7.0

- Admit Formats 0.3, IO 0.4 and the optional Datasets 0.4 integration. The reader treats zero-coded WinISI and ISIscan constituents as missing and correctly rounds numbers in supported JSON readers (Siware API and Allotrope ASM). The container schema and the Methods ABI retain their current versions.

## 0.6.1

- Add the lazy JavaScript `loadIoAssembledWire()` loader for IO's
  `@nirs4all/io-wasm/assembled-wire` entry. The owner performs native assembled
  schema 3 decoding; Core adds no parser or numerical code and does not initialize
  WASM for this operation. The optional npm IO peer now requires `^0.3.8`.
- Existing APIs, numerical outputs, schemas and byte contracts are unchanged.
  Rust/Python IO requirements and the qualified native owner lock remain on their
  existing 0.3 series because this additive entry is JavaScript-only.

## 0.6.0

- Adopt the Methods 1.5 package series (`>=1.5.0,<1.6`, npm `~1.5.0`)
  and its n4m 0.5 Rust binding, which requires native Methods ABI >= 2.24
  (previously >= 2.22).
- **Numeric change:** moving from the previously selected Methods 1.3.18
  cohort includes the Methods 1.4 autoscaling correction. Standard deviations
  below `10 * DBL_EPSILON` are treated as 1, and mirror-mode Savitzky-Golay
  odd derivatives have exact-zero endpoints. Core's existing standardization,
  Ridge and PLS paths can consequently produce different fitted predictions
  on rounding-noise columns. This requires a Core minor release. The additional
  Methods 1.5 Preflight PCA score correction belongs to the upstream release;
  Core's execution paths do not call that PCA operation. Core schemas
  and container byte contracts are unchanged.
- Adopt DAG-ML 0.5 (`>=0.5,<0.6` in Python, `^0.5.0` in npm) as the
  owner execution cohort, and refresh parity source refs. Topology checks
  accept a required patch floor within one tested series and refuse broad
  1.x npm carets.
- Align release documentation with the Core 0.5.0 retirement of historical
  machine-specific publication receipts; preserve those original receipts
  and their verifier as historical evidence.
- Export the native uncalibrated robustness report from the workflow fixture
  generator, as required by the existing cross-language audit tests.
- Adapt browser-to-CPU tuning transport to the selected DAG owner's V2 HPO
  checkpoint wrapper, preserving exact journal validation and Methods optimizer
  configuration/history checks. Uncommitted journals and V1 wrappers are refused.

## 0.5.2

- `createMlJsEstimator` random-forest classifiers gain `predictProba(X, classes)`:
  tree-vote shares in the order of the caller's declared class labels (rows sum
  to 1). ml.js `predictProbability()` is not used because its vote reduction
  drops the first tree. Additive; existing outputs and artifacts are unchanged.

## 0.5.1

- Compile the Rust, Python-native and WASM-native aggregate with the published
  DAG-ML 0.4.3, Data 0.2.17, Formats 0.2.17 and IO 0.3.6 crates (npm:
  `dag-ml-wasm` 0.4.3, `@nirs4all/io-wasm` 0.3.6). IO now declares Formats
  at minor granularity; Core's lock keeps Formats 0.2.17. The re-exported IO
  owner matches missing-value tokens case-insensitively,
  selects a subset of target columns, and scopes missing-value removal to the
  selected columns. Rust n4m stays 0.4.2: it negotiates Methods ABI 2.22 and
  accepts later 2.x libraries, including Methods 1.3.18 (ABI 2.23).
- Depend on every owner at minor granularity instead of exact pins: Rust
  `dag-ml*` "0.4", `dag-ml-data*` "0.2", `n4m` "0.4", `nirs4all-formats` "0.2",
  `nirs4all-io*` "0.3"; Python extras `>=0.4,<0.5`-style ranges (Methods
  `>=1.3,<2`, Datasets `>=0.3,<0.4`); npm owner peers and dev dependencies
  `^0.x.0`/`^1.3.0` (the optional Datasets WASM peer moves from `*` to
  `^0.3.0`). `Cargo.lock`, `bindings/wasm/package-lock.json` and the release
  order keep the exact cohort above (DAG-ML 0.4.3, Data 0.2.17, Formats
  0.2.17, IO 0.3.6, Methods 1.3.18, Datasets 0.3.19), so later owner patches
  need no Core release. A topology test refuses requirements more precise than
  the minor.
- Train records whose targets are observed on different rows again. IO 0.3.6
  serves such a record as one scalar target per column with explicit
  validity; the native provider reads it with
  `PackageProvider::multi_target_block`, requires that validity to match the
  record's target mask cell by cell, and stores unobserved cells only under a
  false `y_validity_masks` bit, so DAG-ML fits each target on its own observed
  training rows. Complete-target records keep their previous projection.
  This needs IO 0.3.6; multimodal classifier exports with current Methods
  need DAG-ML 0.4.3, which accepts the `standard_scale` `ddof` state.
- Pin the release parity upstream refs to the published owner tags.
- Python `load_pipeline_definition` again refuses an `n4m:<method id>` token
  that the Methods manifest does not resolve, as the Rust and JavaScript
  loaders do. Other class names remain display data admitted or refused by the
  native owner at execution.
- The `workflow-run` response reports the numeric storage IO selected for the
  trained feature source (`float64` for a float64 record) instead of a fixed
  `float32`, which had been wrong since IO 0.3.0 kept f64-backed matrices.
  `workflow-load` no longer restates a storage it cannot read from the archive.
- The `.n4a` container, owner schemas and byte contracts are unchanged.

## 0.5.0

- Retire the obsolete local-machine receipt as a mandatory prerequisite for
  all five publication channels. Historical policy, receipt, verifier and logs
  remain evidence for their original source/cohort. The release decision reuses
  the accepted Core 108 / DAG 921 suites, targeted E1/F1 and class/graph,
  augmentation/combination WORK evidence, and the bounded phase-6 installed
  training/replay results. Hosted CI retains source, package, ABI and smoke
  checks; it does not reproduce full science, Windows parity or performance.
  Tag/version, immutable repair, artifact and authentication guards remain.

- Replace Rust portable-session export v1/v2 with `nirs4all-core.portable-session.v1` and explicit preprocessing ownership; replace public `PORTABLE_SESSION_EXPORT_SCHEMA`/`PORTABLE_SESSION_EXPORT_SCHEMA_V2` with `PORTABLE_SESSION_SCHEMA`, refuse retired tags before native loading, and remove intrinsic session/model size ceilings.
- Replace the public physical Archive V1/V2/V3 builders/readers with native
  package admission and the Core V1 container. Owner predictor/refit schemas,
  Methods fitted-state formats and recipe versions remain unchanged.
- Target DAG-ML 0.4.0, IO 0.3.0 and Formats 0.2.15 in the native aggregate.
  Host Formats integrations retain their >=0.2.14 floor. Keep Data 0.2.16,
  Rust n4m 0.4.1, host Methods 1.3.13 and Methods ABI 2.20 unchanged.
- Require IO >=0.3.0 and DAG-ML >=0.4.0,<0.5 in Python extras; update
  Core-owned npm floors without making optional upstreams mandatory.
- Qualification, registry lock resolution and publication remain separate gates.

## 0.4.7

- Compile the Rust and Python-native aggregate with the published DAG-ML
  0.3.44, Data 0.2.16, Formats 0.2.14 and IO 0.2.14 crates, and WASM-native
  with DAG-ML core 0.3.44. The re-exported DAG-ML fold sets can declare
  target-missing samples, Data providers validate target values at
  construction, and IO keeps missing targets lossless and reads XLSX natively.
  Core workflows keep their existing target requirements; for example the
  JavaScript estimator adapter still requires finite targets.
- Require DAG-ML 0.3.44, Data 0.2.16, Formats 0.2.14, IO 0.2.14 and Methods
  1.3.13 in the optional Python and JavaScript host integrations, and Datasets
  0.3.17 in the optional Python `datasets` extra. The Methods ABI stays 2.20.
- Pin the release parity upstream refs to the published owner tags.

## 0.4.5

- Compile the Rust, Python-native and WASM-native aggregate with DAG-ML 0.3.41,
  including its production fix for redundant immutable metric validation.
- Require DAG-ML 0.3.41 in the optional Python and JavaScript host integrations.
- Run complete parity and end-to-end qualification locally on Linux/WSL and
  Windows; require source-bound evidence before release packaging and publication.
  GitHub remains responsible for portable builds, package smokes and provenance.

## 0.4.4

- Add generic native estimator pipelines and native multimodal campaigns with
  explicit source policies, ragged summaries and per-target observation masks.
- Train and replay the supported estimator pipelines in WASM; share exact native
  state with CPU facades, and retain native JSON fragments without integer loss.
- Replay browser tuning state on CPU and calibrate native CPU archives in the
  browser. Reject unsupported profiles before training or state import.
- Open, query, predict, export and import modern SDK workspace snapshots through
  validated Python, R and MATLAB/Octave commands with bounded process lifetime.
- Require DAG-ML 0.3.39, IO 0.2.6 and Methods 1.3.4; preserve Data 0.2.13,
  Formats 0.2.11 and the Methods ABI 2.17.

See [native pipeline](docs/native_pipeline_contract.md),
[browser pipeline](docs/browser-native-pipeline.md) and
[workspace transport](docs/WORKSPACE_BROWSER_TRANSPORT.md) for the finite
supported profiles and explicit refusals.

## 0.4.3

- Preserve the MATLAB/Octave native CLI through workflow prediction, retraining,
  tuning resume, exports and calibrated replay. Honor the configured CLI when
  constructing a dataset and inherit the dataset's runtime for new campaigns.
- Gate MATLAB/Octave releases on native workflow, tuning, conformal, robustness,
  result-view and runtime-path tests as well as strict Python-oracle parity.
- Include executable source tests and their synthetic dense fixture in the
  reproducible MATLAB/Octave ZIP distribution.
- Rebuild MATLAB/Octave ZIPs from a fresh staging archive so obsolete members
  cannot survive a rebuild into an existing output path.

## 0.4.2

- Align the aggregate with DAG-ML 0.3.37, DAG-ML Data 0.2.13, IO 0.2.5 and Formats 0.2.11 across Rust, Python and npm.
- Ship the shared archive/workflow dispatcher in the Python native extension so installed wheels can execute public workflows without an external Core CLI.
- Route native tuning winners through their RolePipeline controller for calibration, calibrated prediction and frozen robustness. Calibrated tuning predictions use the existing scalar native presentation contract, with the validated interval block.
- Stage tuning exports and clean failed calibrated copies without overwriting existing destinations; use Core's exclusive directory publisher for MATLAB exports.
- Generate Rust results/HPO qualification fixtures in the tests and validate the extended WASM public export surface.

## 0.4.1

- Store and replay the closed native RolePipeline/N4ME Archive V3 profiles alongside existing V2 routes, retaining genuine parent/refit identities.
- Require DAG 0.3.34, IO 0.2.4 and n4m 0.4.0 in Rust; align documented Python/npm extras with Methods 1.3.2 and ABI 2.17.
- Keep orchestration and numerics in their owning upstreams; Python Torch sidecars remain trusted host content rather than portable weights.


All notable changes to **nirs4all-core** are documented here. The project
follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html). The Rust
crate `[package]` version in `bindings/rust/nirs4all/Cargo.toml` is the
single source of truth; `scripts/bump_version.sh` propagates it to every other
binding manifest.

## [Unreleased]

## [0.4.0] - 2026-09-27

Requires Methods 1.2.1 (ABI 2.14, crate `n4m` 0.3.0) and DAG-ML 0.3.30. Minor
bump: the Rust `RolePredictions::Labels` now holds `ClassLabel` values
(breaking for Rust callers matching on it).

### Fixed

Core side of the 2026-09-27 n4m re-audit (R04, R05, R14, R16), following the
shared label/input contract.

- JS/WASM: nested `X` rows (`flattenMatrix`, used by `N4mRolePipeline` and the
  portable execution) and nested `y` rows of `N4mRolePipeline.fit` are
  checked before flattening: the row count must match the declared `rows` (and
  X), and every row must have the declared width (`y`: the width of row 0,
  at least one target). A ragged `y` that kept the `n*q` total, or X rows with
  extra columns, used to be accepted and silently realigned (R04). The JS
  estimator controller refuses nested X whose width contradicts a declared
  `cols`.
- `class_names` of a v8 envelope is checked on import in Python, JS/WASM and
  Rust: a non-empty list of unique labels, all strings or all finite numbers
  (no null, NaN, ±Inf, boolean or mix of both; an integral number beyond
  ±2^53 is refused rather than rounded into another label) that labels every native class id of the fitted
  classifier (`0 <= id < len`; a longer table keeps labels a filter removed),
  and only on a final classifier. `[]`, `["only"]` and duplicated names used
  to import, then fail or merge at predict (R05). Python also refuses a
  missing or non-finite label at fit. Column names holding NUL are refused on
  import, fit and predict (Python, JS/WASM) before any C string is built.
- Rust: `class_names` may hold finite numbers, as the Python writer produces;
  classifier predictions are `RolePredictions::Labels(Vec<ClassLabel>)` with
  the new `ClassLabel::{Name, Number}`.
- `n_features` must be a positive JSON integer (not a boolean, string or
  fractional number) and equal the native width exactly, in Python, JS/WASM and
  Rust; Python used to truncate `6.9` to `6` (R16). Python also requires a
  boolean `contains_training_rows`.
- Python and JS/WASM `N4mRolePipeline` snapshot a deep copy of the recipe at
  fit and import, export and retrain from it, and return a copy from `recipe`:
  editing the caller's dict (or `recipe`) after fit no longer produces an
  envelope whose recipe contradicts its states (R14).

## [0.3.37] - 2026-09-27

Requires Methods 1.2.0 (ABI 2.14, crate `n4m` 0.3.0) and DAG-ML 0.3.29, so the
Rust build links a single `n4m`.

### Changed

- `N4mRolePipeline` (Python, Rust, JS/WASM) is a thin wrapper over the native
  Methods role pipeline (`n4m.roles.RolePipeline`, `n4m::roles::RolePipeline`,
  `RolePipeline`, Methods ABI 2.14): recipe validation, fit routing, feature
  identity and recipe/state consistency are native, the three bindings keep
  only the v8 envelope JSON. This fixes, on the Core side, the 2026-09-27
  integration audit findings F03 (column identity: names are stored and a
  renamed or reordered column is refused), F05 (an envelope whose recipe
  contradicts its states, or an empty pipeline, is refused on import), F06
  (WASM passes every target column to supervised intermediate steps) and F10
  (exporting a state that embeds training rows needs an explicit opt-in:
  Python `to_json(allow_training_rows=True)`, JS
  `toJSON({ allowTrainingRows: true })`, Rust `to_json(true)`).
- The `nirs4all.n4m.trained_pipeline.v8` envelope gains two additive fields:
  top-level `feature_names` (written when the fit had column names) and
  per-state `contains_training_rows`. Envelopes without them still load.
- Rust API: `N4mRolePipeline::fit_recipe` and `predict` take optional feature
  names, `to_json` takes the training-row opt-in; `feature_names()` and
  `pipeline()` are new. JS: datasets take `featureNames`; `featureNames` and
  `pipeline` are new. Python: `feature_names` and `pipeline` are new;
  `estimators` is gone.
- Requires Methods 1.2.0 (`nirs4all-methods>=1.2.0,<2`, npm
  `@nirs4all/methods ^1.2.0`, crate `n4m =0.3.0`).

### Added

- Parity fixtures `n4m_role_pipeline_methods.json` (the Methods shared
  role-pipeline fixture) and `n4m_roles_v8_python_named.json` (a
  Python-trained envelope with `feature_names` and a kernel PLS state
  exported with the training-row opt-in), replayed with the same negative
  cases by the Python, Rust and JS/WASM suites.

## [0.3.36] - 2026-09-27

### Added

- Generic n4m role recipes. The Python, Rust and JS/WASM bindings accept the
  language-neutral step token `"n4m:<catalog method id>"` wherever the
  portable whitelist is consulted, resolving it through the Methods manifest
  (`n4m.roles.method_class`, `n4m::roles::method_info`, `methodClass`) rather
  than a hand-maintained list; `n4m_role_capabilities()` /
  `n4mRoleCapabilities()` list the usable steps from that manifest.
- `N4mRolePipeline` in the three bindings fits role recipes (sample filters,
  transformers/selectors, one regressor or classifier) through the Methods
  estimator roles and reads/writes the cross-language trained envelope
  `nirs4all.n4m.trained_pipeline.v8` (per-step N4ME states). The npm package
  replays Python- and R-trained envelopes in the browser (level L2); the gates
  replay the shared fixtures within 1e-12 and round-trip their own fits.
- JS/WASM portable recipes execute one train-only native X augmentation step
  (`train_augmentation` with class `n4m.NativeXAugmentation`, the closed
  22-kind R contract with positional values and a seed) through the Methods
  `augmentNative` kernel. It transforms only the split training rows, is
  recorded in the run result and is never replayed at prediction; it must
  precede every preprocessing step and the model.

### Changed

- Require the Methods release carrying ABI 2.13 estimator roles (Methods
  1.1.0): Rust `n4m =0.2.0`, npm peer `@nirs4all/methods ^1.1.0`, and the
  Python `methods`/`all` extras `nirs4all-methods>=1.1.0,<2`.
- Move the Rust coordinator pins to DAG-ML 0.3.28 (`dag-ml`/`dag-ml-core`
  `=0.3.28`, also in the WASM-native bridge), the release that links the same
  `n4m` 0.2.0 binding, so the Rust graph carries exactly one `n4m`/libn4m
  loader; the npm test harness resolves `dag-ml-wasm` 0.3.28. The Python
  `dag-ml` extra keeps its `>=0.3.27,<0.4` floor.
- Archive V2 replay takes its libn4m ABI verdict from DAG-ML's
  `MethodsRuntime::configure` preflight instead of a second n4m instance. A
  Rust process therefore fixes one libn4m file for role recipes and Archive V2
  replay; select it with `preflight_methods_archive_v2_library` when a process
  does both.
- `compat/upstreams.toml` pins DAG-ML v0.3.28, Methods v1.1.0 and
  nirs4all-formats v0.2.9 (the version the manifests require).

## [0.3.31] - 2026-09-24

### Changed

- Align the portable aggregate with DAG-ML 0.3.27 and DAG-ML Data 0.2.12.
  Rust pins and Python dependency floors now select the parity-qualified
  coordinator and the same unchanged data contracts across bindings.

## [0.3.30] - 2026-09-23

### Changed

- Bumped the aggregate to 0.3.30 and repaired atomic Archive V1/V2 publication
  on Windows. Core now opens the parent directory with write access and
  `FILE_FLAG_BACKUP_SEMANTICS` before flushing its metadata, instead of using
  the read-only directory handle that made `FlushFileBuffers` fail with
  `ERROR_ACCESS_DENIED` after the archive had already become visible. Cleanup
  and durability errors remain fail-closed, and CI now exercises both archive
  writers on a real Windows runner.
- Bumped the aggregate to 0.3.29 and pinned the corrected V1 release train:
  DAG-ML 0.3.25, dag-ml-data 0.2.11, nirs4all-io 0.1.18, and
  nirs4all-methods/pls4all 1.0.18. The immutable upstream revisions and every
  Python/Rust/WASM dependency floor now describe the same qualified stack.
- Bumped the aggregate to 0.3.28 and made the libn4m canonical-path check
  accept the ordinary absolute spelling returned by Windows applications when
  it differs from `std::fs::canonicalize` only by the verbatim `\\?\` or
  `\\?\UNC\` prefix. Other lexical aliases and symlink-resolved paths remain
  refused.
- Repinned the native aggregate to `nirs4all-formats` 0.2.9 and the coherent
  `nirs4all-io` / `nirs4all-io-dagml` 0.1.14 family. The Python Formats and IO
  extras now carry the same security-release floors. Upgraded the native
  Python bridge to PyO3/pythonize 0.29 to remove the two RustSec advisories in
  the prior PyO3 0.22 dependency.
- Canonicalized the private libn4m snapshot path before storing, comparing,
  and returning it. This keeps macOS `/var` and `/private/var` aliases from
  being mistaken for two different process-wide Methods library identities.
- Bumped the aggregate to 0.3.26 and repinned both `nirs4all-io` and
  `nirs4all-io-dagml` to 0.1.13 so downstream products resolve the restored
  bounded `RoleTaggedReadLimits` API from one coherent IO family. The Python
  IO extra now carries the same 0.1.13 minimum.
- Repaired the 0.3.25 post-tag qualification path: the release topology now
  includes the native predictor inspection export, CI installs wasm-pack
  0.15.0 explicitly, and Rust integration tests build libn4m from the exact
  published n4m 0.1.4 source tag. The wheel validator accepts Windows CRLF
  source files, and a PyPI repair rebuilds the immutable 0.3.25 source while
  loading its corrected validator from the descendant repair commit. Manual
  repair runs are restricted to a 0.3.25 descendant so the release tag is
  never moved.
- Advanced the native release candidate from Core 0.3.25 with exact Rust pins
  on DAG-ML 0.3.23, dag-ml-data 0.2.10, nirs4all-formats 0.2.8,
  nirs4all-io 0.1.12, and n4m 0.1.4. The release lock now resolves those
  published crates directly from crates.io, with no checkout-local patches.
  Product replay preflights the Methods ABI 2.5 contract; published Python
  extras retain their existing compatibility floors.
- Added dual-read support for capability-derived `abi_min_minor` on native
  Methods archive references. Historical references without the field retain
  their payload-family floors (ABI 2.0 for PLS N4MM and 2.2 for N4MOPT);
  current Rust and WASM replay refuse a payload whose declared minimum is newer
  than the selected runtime before native import.

### Added

- Added Rust, Python, and JavaScript/WASM access to DAG-ML's typed
  `NativePredictorDescriptorV1`. Descriptor fields come only from complete
  Methods N4MM inspection, are checked at load/predict boundaries, and remain
  optional for immutable historical Archive V2 packages.
- Added native N4MM format 2 replay for the exact embedded
  `SNV(ddof=0) -> Savitzky-Golay(mode=interp) -> PLS` pipeline. Raw PLS remains
  N4MM format 1; the format 2 descriptor and ABI 2.5 semantics fail closed
  rather than falling back to Python preprocessing.
- Added the Rust `DatasetPackage` training composition: IO owns the selected
  dense source and target buffers, DAG-ML owns folds/training/refit, Methods
  owns numerics, and Core persists the resulting portable Archive V2. A second
  Rust entry point calibrates against an explicitly disjoint package and
  persists the calibrated archive.
- Added the closed Rust `Archive V2` matrix-prediction entry point for product
  hosts. It derives the signed PREDICT replay from one X-only external data
  requirement, preserves sample/target order, and loads libn4m from a private
  content-attested snapshot whose canonical source path and SHA-256 identity
  cannot change during the process. Product hosts can run the same closed
  attestation and ABI 2.5 verification as a preflight without receiving an
  injectable runtime path or native handle.
- Added bounded Archive V2 replay to the JavaScript/WASM binding. The existing
  Core Rust reader now exposes its same byte-oriented validation path to WASM,
  closing the stored-ZIP inventory and raw digests before DAG-ML validates the
  package and Methods artifact binding. The JavaScript ownership layer invokes
  one multi-target prediction through the public Methods C ABI; there is no
  JavaScript estimator or fallback fit.
- Added the `Archive V2 → DAG-ML → Methods` replay facade for portable native
  prediction. Core validates and opens the archive, then delegates Package V2
  parsing and N4MM execution to the published DAG-ML 0.3.15 runtime; it does
  not duplicate package parsing or numerical execution.
- Added the `Archive V3 → DAG-ML → Methods` target-bound full-refit replay
  facade. Core exposes only validated archive bytes and attested current-cohort
  inputs; DAG-ML remains the owner of Package V3 validation, scheduling and
  invocation-local N4MM hydration through the published 0.3.15 runtime.
- Added closed conformal presentation replay for calibrated Archive V2
  packages. Rust and Python bindings now return DAG-ML's self-validating,
  identity-bound `ConformalPresentationV1` without recalculating intervals or
  accepting a Python model callback.
- Added the additive `ConformalPresentationV2` Rust and Python replay surface
  for named multi-target outputs. V1 remains available for scalar consumers;
  V2 transports DAG-ML-validated evidence without host-side recalibration.

- Exposed the DAG-ML process-local loss and metric registry through the Python,
  R, Rust, MATLAB/Octave, and WASM aggregate bindings, pinned to the verified
  DAG-ML `0.3.23` release contract.

## [0.3.10] - 2026-07-10

### Fixed

- Removed unpublished legacy WASM upstream aliases from the `nirs4all` npm
  package peer dependencies and runtime loader. The aggregate now exposes only
  the canonical `@nirs4all/*-wasm` upstream package names plus the published
  `dag-ml-wasm` and `dag-ml-data-wasm` packages.

## [0.3.9] - 2026-07-10

### Changed

- Bumped the portable aggregate release train to the published upstream stack:
  `dag-ml-data 0.2.9`, `nirs4all-formats 0.2.7`,
  `nirs4all-io 0.1.11`, and `nirs4all-methods 1.0.9`.
- Updated Python dependency floors, Rust `dag-ml-data` dependency metadata,
  and the machine-readable upstream checkout lock used by release parity jobs.

## [0.3.1] - 2026-07-08

### Fixed

- Removed remaining documentation wording that implied a maintained
  `nirs4all-lite` public alias. The V1 target has no legacy alias release.

## [0.3.0] - 2026-07-07

### Changed

- Made `nirs4all_core` the canonical Python implementation package for
  `nirs4all-core`.
- Kept `n4a` as the additive brand facade over `nirs4all_core`.
- Removed public legacy alias rows from the release topology and wheel package
  list.
- Standardized strict parity gates on `NIRS4ALL_CORE_*` environment variables.

## [0.2.12] - 2026-07-07

RC16 runtime-contract honesty release.

### Added

- Added `runtime_contracts` / `runtimeContracts` across Python, R, Rust,
  MATLAB/Octave, and JavaScript/WASM capability manifests.
- Declared portable pipeline execution and standalone serialized-model
  prediction as separate custom-host contracts.
- Guarded the manifest so only JavaScript/WASM currently claims
  `predictPortablePipeline()` parity for serialized selected-model replay.

## [0.2.11] - 2026-07-07

RC15 changelog catch-up release.

### Fixed

- Added the missing changelog entries for the `0.2.9` and `0.2.10` release
  candidates so source releases document the custom-host and lockfile fixes.

## [0.2.10] - 2026-07-07

RC14 lockfile consistency release.

### Fixed

- Bumped the tracked root `Cargo.lock` package entry alongside the Rust crate
  version after the `0.2.9` source tree still reported `nirs4all = 0.2.8` in
  the lockfile.
- Extended `scripts/bump_version.sh --check` so future release bumps also
  validate the root Cargo lockfile's local `nirs4all` package version.

## [0.2.9] - 2026-07-07

RC13 custom-host capability manifest release.

### Added

- Added the cross-language V1 capability manifest for custom app hosts across
  Python, WASM/JavaScript, R, Rust, and MATLAB/Octave bindings.
- Exposed stable controller capability IDs for Kennard-Stone splitting, SNV,
  Savitzky-Golay, PLS regression, and the portable methods pipeline.
- Documented runtime surfaces and the custom-host manifest contract.

### Changed

- Synchronized `nirs4all-web` with the vendored core WASM custom-host surface.

## [0.2.8] - 2026-07-07

RC12 methods package-name alignment.

### Changed

- Updated JavaScript/WASM upstream metadata from `@nirs4all/methods-wasm` to
  the V1 package `@nirs4all/methods`.
- Advertised MATLAB/Octave methods as `+n4m` with `+pls4all` compatibility.

### Fixed

- Republished the core aggregate surface after `0.2.7` was tagged against the
  older methods WASM package name.

## [0.2.7] - 2026-07-06

RC11 core aggregate release head.

### Fixed

- Normalized the Python package license expression to the canonical SPDX
  casing `CECILL-2.1 OR AGPL-3.0-or-later`.

### Added

- Custom-host composition documentation for using the `nirs4all` WASM package
  with host-provided UI/runtime layers.

### Fixed

- Stabilized the R multimodal roundtrip E2E environment checks without changing
  the runtime contract.

## [0.2.6] - 2026-07-06

RC V1 package-name and upstream compatibility hardening.

### Changed

- Locked core Rust dependencies and merged the core main gates into the RC
  release train.
- Accepted the published/scoped WASM upstream package-name variants used by the
  release train.

## [0.2.5] - 2026-07-06

RC V1 topology: this historical train combined the first `LOCK-GOV` facade
slice (additive) with the Python distribution rename from the retired
`nirs4all-lite` name to `nirs4all-core` (Phase R1 of `docs/CORE_RENAME.md`,
executed by RC-A on the RC V1 control-board decision).

### Changed (RC V1 rename)

- Python distribution renamed from the retired `nirs4all-lite` name to
  **`nirs4all-core`** (`bindings/python/pyproject.toml`). This 0.2.x train
  briefly kept transitional Python import compatibility; that compatibility
  surface is superseded by the 0.3.0 canonical `nirs4all_core` + `n4a` package.
  Rust/npm/R/MATLAB names are unaffected (already the bare `nirs4all`).
- `release_topology_manifest()` schema bumped to
  `nirs4all-core.release-topology.v2`: `aggregate.id = "nirs4all-core"`,
  `python.distribution = "nirs4all-core"`, install rows flipped, and the
  source/SBOM artifact renamed `nirs4all-core-source-sbom`.
- Release workflows build/validate/publish under the new name
  (`nirs4all_core-*` wheel, `nirs4all-core-<version>-src.*` source prefix,
  PyPI project `nirs4all-core`). The V1 RC target does not publish or maintain
  a public `nirs4all-lite` compatibility release.
- User-facing diagnostics across the five bindings now say
  "nirs4all-core portable subset".

First safe `LOCK-GOV` slice — **additive only**, no legacy import removed.

### Added

- Python `n4a` import facade — a brand-aligned root (`import n4a`) that
  re-exports the aggregate public surface and adds no behavior.
- Python `nirs4all_core` import root for the `nirs4all-core` aggregate.
  (Introduced additively; it became canonical in the 0.3.0 naming cleanup.)
- `docs/NAMING.md` documenting the per-language aggregate names, the lite→core
  direction, the facades, and the `n4a` token disambiguation (`n4a` import vs
  `.n4a` bundle extension vs `n4a-datasets` CLI) for `GOV-004`.
- `bindings/python/tests/test_facade.py` proving surface parity, object
  identity, `__getattr__` passthrough, and full-`nirs4all` coexistence.

### Fixed

- Removed the stale `License :: OSI Approved :: MIT License` trove classifier
  from the Python `pyproject.toml`; the SPDX `License-Expression`
  (`CECILL-2.1 OR AGPL-3.0-or-later`) is authoritative (PEP 639). The wheel
  metadata is no longer self-contradictory.

## [0.2.0] - 2026-06-14

**Breaking** (pre-1.0 minor bump, 0.1.0 → 0.2.0) — coordinated with the breaking
**nirs4all-methods 1.0.0** (C ABI 2.0 + the `n4m.<role>` namespace). The
then-current aggregate re-exported the methods surface, so consumers had to move
to the methods 1.0.0 / ABI-2 surface.

### Changed (breaking)

- Re-exports the ABI-2 `nirs4all-methods` surface. The Python aggregate now
  imports methods through the new `n4m.<role>` namespace
  (e.g. `n4m.transform.scatter`, `n4m.transform.smoothing`,
  `n4m.model_selection.splitters`) instead of the old flat `n4m.sklearn.*`
  layout.
- The Rust/WASM bindings load the ABI-2 C symbols: `n4m_pp_*` preprocessing
  entry points are now `n4m_transform_*`, and `n4m_split_*` selection entry
  points are now `n4m_model_selection_*`.
- Pinned `nirs4all-methods >= 1.0.0` (was `>= 0.99.0`) in the Python
  `methods`, `all`, and bundled-aggregate extras.

### Versioning

- Bumped the then-named lite project version `0.1.0` → `0.2.0` across every packaging
  manifest: the Rust crate (source of truth), the WASM `package.json` /
  `package-lock.json`, the Python `pyproject.toml`, and the R `DESCRIPTION`.
  The MATLAB/Octave archive version derives from the Rust crate version at
  build time.
