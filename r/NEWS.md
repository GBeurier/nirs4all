# nirs4all (development version)

- The results are objects, the same in every language. `result$best` and `result$models` give models, which filter, sort and compare. A model has `$score("cv.rmse")`, `$scores()`, `$folds()`, `$predictions("test")`, `$chart()`, `$predict()` and `$export()`. Predictions have `$predicted`, `$measured`, `$residuals`, `$intervals`, `$filter()` and `$score()`. See `?nirs4all_results`, `?nirs4all_models` and `?nirs4all_predictions`.
- They replace `nirs4all_results(result, what)`, `nirs4all_model()`, `nirs4all_diagnostics()`, `nirs4all_scoring_targets()` and the fields `y_pred`, `outcome` and `run` of a result. Measured values that the recipe cuts into classes are cut by `predictions$with_measured()`.
- `nirs4all_predictions()` takes the predictions of another program, and `result$add()` puts them beside the models of a run.
- A metric can be an R function of the measured and the predicted values, in `selection`, `refit`, `tuning` and `$score()`.
- `result$save()` writes a folder, a `.zip` or an `.html` page, and `nirs4all_open_results()` opens the first two. They replace `nirs4all_save_experiment()` and `nirs4all_open_experiment()`.
- `result$export(contents = )` chooses what the `.n4a` holds. By default it has the model and its scores, without the samples of the laboratory.
- `keep_models = "all"` keeps the models of the folds, `predictor` chooses the one that predicts, and `$export_model()` writes the fitted R model alone.
- `nirs4all_open_workspace()` gives an object with `$results()`, `$add()`, `$save_recipe()`, `$projects()`, `$export()` and the others. `nirs4all_create_workspace()` and `nirs4all_import_workspace()` make one.
- A recipe uses a trained model or transformation without training it: `list(model = "forest.rds")`, `list(preprocessing = "network.onnx")`, or `nirs4all_trained(object)` for an R object. The exported `.n4a` holds it.
- `nirs4all_predict()` accepts an `.onnx` file, an `.rds` file and `nirs4all_trained()`.
- A recipe without a model runs on spectra alone. Each step learns from the training rows and the answer has the rows after each step. Only a model, or a method that reads the targets, needs them.
- `refit` takes the criteria of its rank, `list(top_k = 2, ranking = "mean_val", metric = "mae")`, or a list of them. A refit that fails leaves the cross-validation and the other refits. When it is the refit of the best pipeline, the next one that has a refit predicts, and a warning names it.
- `prediction_names` names the outputs of a model that no target scores, as the risk of PLS-Cox, in a recipe of steps. The answer has the predictions of each fold, and the run predicts, exports and trains again.
- `list(merge = "mean")` before a model does the same as the mapping with `aggregate`.
- `auto_transfer_preproc` takes `preset` and `side_by_side`.
- A model can follow the mean of the branches: `list(merge = list(predictions = "all", aggregate = "mean"))`, then the model.
- `nirs4all_remove_tag()` removes a tag of a dataset. The numeric column names of a data frame have no unit, as those of a file: give `unit`.
- Core reads and writes the matrices, the targets, the metadata and the row names of a dataset in a binary file, which it makes once and each call reuses. `data$record` still gives the written form.
- `nirs4all_change_spectra()` gives datasets, as `nirs4all_dataset()` does: `nirs4all_x()` reads their spectra.
- `nirs4all_retrain(mode = "model")` trains one model again, with its steps and its parameters, on the folds of the new data.
- `model$report()` gives two tables, `scores` and `partitions`. `model$metric` is the metric of the selection.
- `nirs4all_chart("exclusion_chart", dataset = data, results = result)` shows the rows that the run left out.
- `nirs4all_robustness()` takes `prediction_noise` and `prediction_bias`, which change the predictions alone.
- The package reads the files and workspaces of its own version only. Train the models again, and keep the earlier installation for the earlier files.
- `nirs4all_run_multimodal()` is removed. `nirs4all_run()` accepts several sources.
- The short names `n4m.PLS`, `n4m.SNV` and the others are removed from recipes. Write the method, such as `n4m:models.pls.pls_regression`.
- The functions that install environments, such as `nirs4all_prepare_python_runtime()` and `nirs4all_restore_runtimes()`, are removed. Install Python yourself and name its program in `NIRS4ALL_HOST_PYTHON`.

# nirs4all 0.12.1

- `nirs4all_predict()` accepts portable neural regression archives with
  `profile = "onnx-neural-regression@1"`. Pass the matrix, ordered feature
  names, sample IDs and input representation. The result keeps sample IDs,
  target names and the declared output representation.
- Prediction uses Core 0.11.3 or a later patch in the same series, built with
  `onnx-runtime`, and an ONNX Runtime CPU
  shared library selected through `ORT_DYLIB_PATH`. The admitted profile is
  prediction-only. Core 0.11 and Methods 1.11 remain the supported series for
  the existing native workflows.
- The R package source is under `r/` in the unified nirs4all repository. Its
  release tag is `r-v0.12.1`.

# nirs4all 0.12.0

- `nirs4all_explain()` gives fitted profiles with `method = "vip"`, `"selectivity_ratio"` or `"coefficients"`.
- `nirs4all_dataset()` and `nirs4all_add_samples()` take `unit` for the column names too. By default it is the unit that the names write, or `"nm"`.
- `nirs4all_explain()` returns requested chart descriptions and accepts layout settings shared by all charts or named by chart.
- `nirs4all_chart()` keeps the training and validation samples of each declared fold and draws explanations with input rows.
- `nirs4all_compare_preprocessings()` ranks changes in the distances between datasets and gives the results to `nirs4all_chart()`.
- Calibration and robustness match columns by target or class name. A dataset configuration can hold matrices or data frames in `train_x`, `train_y` and the other partitions.
- A stack given as an R list keeps its base models.
- `nirs4all_run()` reads a single recipe file through Core just like a list of files, including YAML saved with a `.json` extension.
- `nirs4all_model()` selects a refitted pipeline by row from a workspace, an experiment or the path or raw bytes of a run’s `.n4a` file. A run ID alone still selects the winner.
- RESULT-CHANGES R keeps the names of bands and targets as written, including `V2, V1`. Scoring also matches masks by name. Columns named `V1` through `Vn` in order match training labels such as `1, 0`, `y1, y0` or `V2, V1` by number. If training columns had no names, these labels on new rows also match by number. Bare arrays and headerless files keep their positions.
- An opened workspace keeps its revision. Reopen it after a write or pass its path for the latest state. Results keep models with the same name from different runs.
- `nirs4all_load_model()` reads models by content and opens saved experiment folders. Prediction and transformation refuse a second set of sample names.
- Robustness calls a function on calibration rows before evaluation rows. A function that returns sample IDs must keep the requested order.
- Calibration refuses two class columns. `nirs4all_conformal_metrics()` uses the units and groups of the prediction when omitted.
- `nirs4all_run()` gives each recipe its own tuning budget on each dataset. Use `refit = list()` to skip the final fit.

- A factor keeps its labels beside numeric targets. Logical targets give 0 and 1. Sample IDs can mix text and integers. A single group name selects a metadata column even for one row.
- `nirs4all_add_samples()` accepts `feature_names`. Added targets follow the names of the columns in the first table.
- Calibration and robustness take a selector. Use `random_state` for draws. Datasets take feature and target names and accept metadata as a data frame or a named list.
- Dataset calls take a selector list, declarations take a settings list and diagnostics takes one request, as in the other SDKs.

Added spectra and copies follow the original source and column names. Giving a dataset a new name keeps its folds and other settings.
Wrapped models check forwarded arguments before fitting. For example, use `ncomp` for `pls::plsr` and `pls::pcr`.
Use `nirs4all_rows()` to select samples and inspect their origins. Edit targets, metadata, tags, folds and declarations before passing the dataset to `nirs4all_run()`.
Predictions include `raw_values` beside the labels. Runs accept `prediction_names` for each dataset.
Full retraining keeps folds, repetitions and scores by sample and refuses a replacement model. Workspace results keep large integers even with metadata named `result`.
`nirs4all_diagnostics()` scores arrays and validation folds through Core.

Corrected the options in the help for `nirs4all_explain()` and the retraining modes in the guide.
Use fitted `lm`, `ranger` and `plsr` models or a function in `nirs4all_calibrate()` and `nirs4all_robustness()`. Give `training_ids` to check for training samples.

A chart step or `nirs4all_chart()` can give `renderer` a function of the chart description or the name of a host operator.

An R controller can ask for the spectral axis at fit time and for sample names, groups and metadata
at fit and prediction time. A transformation that asks for a seed alone no longer receives the target.

`best_params` in a result row returns NaN and infinities as numbers.

The package is now a thin form of nirs4all Core for R: the same functions as in Python, JavaScript and Octave,
and the controllers of the R packages. The engine that was written in R is gone, with its functions and its files.

**Breaking.** A model saved by an earlier version (`nirs4all_save()`, `.rds`, the envelopes and the archives
of the DAG functions) cannot be read. Train its recipe again or predict with the version that wrote it.

The shared tests now check residual models and grouped searches with scikit-learn operators through `NIRS4ALL_HOST_PYTHON`.

The scans of one sample are one unit of a calibration: `repetition` of the data is the default `unit` of `nirs4all_calibrate()` and
of the `calibration` of `nirs4all_robustness()`.

`nirs4all_results(what = "report")` and the print of several runs say what limits the ranking, as runs that do not predict the same rows.

`nirs4all_retrain()` takes `random_state`, the seed of the new run.

`nirs4all_scoring_targets()` cuts new measured values into the classes of the training, for the score of a model that cuts its target.

The rows of a matrix have the names of the metadata column `sample_id` in `nirs4all_predict()`, as in a training. `sample_ids` comes first.
A matrix with column names and without row names gives `s0`, `s1`..., no longer `predict:1`, `predict:2`....
`nirs4all_predict_calibrated()` refuses the calibration rows also when nobody named them, from the `row_identity` of the prediction.

## The new form of each function

| Before | Now |
| --- | --- |
| `nirs4all_pipeline(step, learner = model)`, `nirs4all_fit()`, `nirs4all_run_pipeline()`, `nirs4all_run_pipelines()`, `nirs4all_run_portable_pipeline()`, `nirs4all_dag_cv_refit_predict()`, `nirs4all_native_run()` | `nirs4all_run(list(step, list(model = model)), list(X = X, y = y))` |
| `nirs4all_snv()`, `nirs4all_msc()`, `nirs4all_savgol()`, `nirs4all_detrend()`, `nirs4all_pls()`, `nirs4all_spa()`, `nirs4all_n4m_method()`, `nirs4all_n4m_selector()`, `nirs4all_native_splitter()` and the other methods of n4m | the functions of `n4m`, as `n4m::n4m_snv()`, or `nirs4all_operator("n4m:...")` |
| `nirs4all_lm()`, `nirs4all_glmnet()`, `nirs4all_ranger()`, `nirs4all_ranger_classifier()`, `nirs4all_xgboost()`, `nirs4all_xgboost_classifier()` | `nirs4all_operator("stats::lm")`, `"glmnet::glmnet"`, `"ranger::ranger"`, `"xgboost::xgb.train"`. The target says if it learns classes |
| `nirs4all_mlr3()`, `nirs4all_parsnip()` and their classifiers | the learner or the model itself as a step, or `nirs4all_operator("mlr3::lrn", .key = "regr.rpart")` |
| `nirs4all_torch_mlp()`, `nirs4all_torch_module()` and their classifiers | `nirs4all_torch()`, `nirs4all_torch(module = )` |
| `nirs4all_recipes_normalize()` | `nirs4all_recipes(function(recipe) recipes::step_normalize(recipe, recipes::all_predictors()))` |
| `nirs4all_concat()` | a step `list(concat_transform = list(...))` |
| `nirs4all_from_formats()` | `nirs4all_dataset("corn.spc", target = )`: Core reads the file |
| `nirs4all_preprocess()` | `nirs4all_transform(result, X)`: new rows after the fitted steps of a model |
| `nirs4all_pipeline_predict()`, `nirs4all_native_predict()`, `nirs4all_dag_predict()`, `nirs4all_n4a_predict()`, `nirs4all_predict_proba()` and the other `_predict` | `nirs4all_predict()`, whose `y_proba` has the probabilities |
| `nirs4all_pipeline_retrain()`, `nirs4all_transfer()`, `nirs4all_n4a_retrain()` | `nirs4all_retrain()`, with `mode = "transfer"` to keep the fitted steps |
| `nirs4all_save()`, `nirs4all_pipeline_save()`, `nirs4all_pipeline_export()`, `nirs4all_export_trained_pipeline()`, `nirs4all_dag_export()` | `nirs4all_export(result, "model.n4a")` |
| `nirs4all_load()`, `nirs4all_pipeline_load()`, `nirs4all_import_trained_pipeline()`, `nirs4all_dag_import()` | `nirs4all_load_model()` |
| `nirs4all_export_pipeline()`, `nirs4all_load_pipeline()`, `nirs4all_pipeline_from_portable()` | a recipe is a list or the path of a JSON or YAML file: `nirs4all_run("recipe.yaml", data)` |
| `nirs4all_pipeline_results()`, `nirs4all_result_view()`, `nirs4all_result_compare()`, `nirs4all_result_predictions()` | `nirs4all_results(result, "top")`, `"best"`, `"query"` or `"report"` |
| `nirs4all_pipeline_model()`, `nirs4all_workspace_session()` | `nirs4all_model()` |
| `nirs4all_pipeline_explain()`, `nirs4all_pipeline_robustness()`, `nirs4all_calibrate_pipeline()` | `nirs4all_explain()`, `nirs4all_robustness()`, `nirs4all_calibrate()` |
| `nirs4all_predict_intervals()`, `nirs4all_export_calibrated()`, `nirs4all_load_calibrated()` | `nirs4all_predict_calibrated()`, `nirs4all_export()`, `nirs4all_load_model()` |
| `nirs4all_tune()`, `nirs4all_resume_tuning()`, `nirs4all_tuning_predict()` | `nirs4all_run(tuning = list(..., storage = , resume = TRUE))` |
| `nirs4all_recipe_keywords()`, `nirs4all_generate()`, `nirs4all_expand_template()`, `nirs4all_expand_portable_pipelines()` | `nirs4all_get_keyword_registry()`, `nirs4all_generate_variants()`, `nirs4all_expand_recipe()` |
| `nirs4all_native_workspace()`, `nirs4all_workspace_runs()`, `nirs4all_workspace_records()`, `nirs4all_workspace_export()` | `nirs4all_workspace(path, "find_runs")`, `"list_records"`, `"pack"` |
| `nirs4all_native_multimodal_*()`, `nirs4all_multimodal_*()` | `nirs4all_run_multimodal()`, then the functions of every model |
| `nirs4all_run_procedure_charts()` | `nirs4all_chart()` |
| `nirs4all_n4a_inspect()` | `nirs4all_inspect_n4a()` |
| `nirs4all_core_archive()`, `nirs4all_n4a_read()`, `nirs4all_n4a_write()`, `nirs4all_n4a_produce()`, `nirs4all_run_numerical_procedure()` | `nirs4all_command("n4a-read", ...)`: every command of Core |

## Without a new form

- `nirs4all_native_export()` of a bare model of Methods: `n4m` writes these files.
- `dag_ml()`, `formats()`, `io()`, `methods()`, `nirs4all_upstreams()`, `nirs4all_execution_profiles()`: load the package that
  you need.
- The adapters of DAG-ML written in R: a recipe with `r:` operators runs from every language.

## Also new

- **A run stays in memory** when you name no workspace. `workspace_path`, or `nirs4all_set_active_workspace()`, gives the folder
  that keeps the runs. The package writes in no other folder.
- `nirs4all_dataset()` takes a file, a folder, a configuration, or arrays with `metadata`, `groups`, `folds`, `repetition`,
  `aggregate` and validation rows. Core and IO read them, so `nirs4allformats` and `nirs4allio` are not needed.
- The recipe has words for the usual folds: `kfold`, `stratified_kfold`, `group_kfold`, `leave_one_out`,
  `leave_one_group_out` and `shuffle_split`. Without `shuffle`, the folds are those of scikit-learn.
- A recipe can have `name`, `random_state`, `refit`, `selection`, `tuning` and `generation` beside its steps, in a list or in a
  file. An argument of `nirs4all_run()` replaces the one of the recipe.
- `aggregate` of `nirs4all_dataset()` takes the name of a column. Without `repetition`, the folds keep its rows together.
- `nirs4all_controller()` also makes a filter (`keep`) and folds (`split`). Your transformation runs under
  `sample_augmentation` too. `split` returns a list of folds, also for one fold: `list(list(train = , validation = ))`.
- `nirs4all_run(progress = )` calls your function after each task, and `tuning$progress_callback` after each trial of a search.
  `FALSE` from the second one stops the search.
- `nirs4all_results()` reads `compare`, `summary`, `classes` and `steps`, and the weights of the folds.
- `nirs4all_expand_recipe(changes = TRUE)` says what each variant changes.
- `nirs4all_pipeline_columns()` gives the number of columns after each step of a recipe, without a fit. A recipe that asks for
  more components than it has columns is refused before the first fit. `nirs4all_controller(columns = )` declares the number.
  A number of columns that is not whole, as 2.5, is refused.
- `nirs4all_operator()` names a function of an R package, and a search can change its parameters. `mixOmics`
  and `pls` have controllers. A model of R receives the weights of the rows, and several targets.
- A target may be a factor or text. Core orders the classes by name, whatever the order of the levels.
- Column names are the names of the bands. New rows may have them in another order. A missing band is an error.
- A `NA` in the spectra reaches the step that replaces it.
- The seed of a run is always known: `result$run$random_state`.
- **Changed results.** The folds follow the order of the rows, and not of their names as text. Example: with rows
  `s0, s1, ..., s11`, a splitter read `s0, s1, s10, s11, s2, ...`. Rows whose names are in sorted order keep their folds.
- **Changed results.** A new training uses the defaults of n4m 1.11, whose NEWS has each value.
- A comparison goes on without a variant that fails, and a warning names it.
- `yaml`, `dagml` and `dagmldata` are not needed. `n4m` is optional: it writes steps as R functions.

# nirs4all 0.11.1

- Transfer a packaged mlr3 regression refit in a Core V1 archive. Inspect
  the declaration without loading the model, then import an approved
  archive in a matching R installation. A new example tests the selected
  refit after deleting the training directory.
- Native model export now reports an explicit refusal for a fitted
  callback. Existing native N4MM exports keep their original format.
- The qualification runner now reports missing optional Methods backends
  for direct R comparisons.

# nirs4all 0.11.0

- Portable pipelines require the Core 0.10 series. Kennard-Stone now uses
  the spectra at its declared position. A preprocessing step before the
  splitter can change the selected rows, scores and winner. To keep raw
  distances, put the splitter first. Re-run affected recipes before
  comparing results.
- Use `n4m.SPXY` for one continuous target. Its holdout design uses
  calibration labels, so reserve an independent test set. Core discards
  temporary preprocessing statistics and fits the model on training rows.
  Holdout results expose the design in `splitter` alongside the ordered
  indices in `split`.
- The optional Python snapshot bridge targets SDK 1.9 with Python Core 0.10.
  The R Methods and DAG-ML series remain 1.10 and 0.12.

# nirs4all 0.10.0

- XGBoost classifiers request a sample-by-class probability matrix
  from R bindings that otherwise return a flat vector. Regression and
  classification fits now honor the training seed with XGBoost before
  2.1 while preserving the caller's R random-number state.
- The DAG regression adapter now reports full-training truth on refit.
  An explicit external view produces separate test predictions and truth.
  Update consumers that expect a single prediction block. In stacked
  workflows the adapter keeps external rows out of both source and
  meta-model fits. Prediction on a loaded model needs no targets.
- Use `nirs4all_prepare_mixed_role()` to prepare a trusted numeric R role
  for training or replay. Supply sample IDs and an explicit wavelength
  axis. Replay refuses targets. A named regression controller binds one
  matching model node to a separately approved R installation. Its name
  stays attached to artifacts, handles and lineage during replay.
- Discover the installed Core commands with
  `nirs4all_native_workspace_capabilities()`. Use
  `nirs4all_native_workspace()` for project operations, including
  revision checks. Native workspace access requires no Python installation.
  The new runtime functions support explicit resolution, preparation,
  binding and restoration of approved offline Python and R installations.
- Core checks raw multimodal predictor JSON before R loads the fitted
  state. Supply one nonblank target name in an array and a flat byte array.
  Malformed nested or scalar wire fields that R previously simplified
  can now fail at load time.
- Target the DAG-ML 0.12 and Core 0.9 series. When validation folds overlap
  and only class labels are available, DAG-ML now votes per sample for
  the pooled classification score. Re-run affected campaigns before
  comparing models. Saved scores remain unchanged. The optional Python SDK
  snapshot bridge targets SDK 1.8. The R Methods binding remains on
  `n4m` 1.10 (ABI 2.31).

# nirs4all 0.9.0 (2026-12-16)

- Target Methods 1.10 (ABI 2.31). Transfer centroid and spread now use
  pooled PCA. EMSC refuses rank-deficient designs. VSN uses direct SVD
  and stable centering, which can change weak-contrast results. For
  Norris–Williams use `formulation="smooth_then_difference"` in place
  of the removed `nirs4all_0_9_1` preset.
- Since Methods 1.9, fresh fits use the corrected three-channel
  AsLS penalty, explicit unclipped absorbance and requested spline degrees.
  Refit migrated recipes and compare results before reusing prior scores.
- The final Methods 1.7 candidate changes fresh SAPS, mixed-effects, WVC
  and continuum regression fits. WVC now centers the response. Use
  `params` for the new HDBSCAN, ECR, diPLS, icoshift and airPLS options.
- Run catalog recipes, including nested stacks, with `nirs4all_run_pipeline()`
  over Core 0.8. Supply keyed operands separately. Use the chart and numerical
  procedure APIs for analytical outputs. See the [workflow guide](docs/README.md).
- Choose an explicit SPA profile. Generic selector recipes carry component
  counts in `method_params`. Role import and fit refuse lossy class labels
  before export. Existing envelope versions retain their distinct replay rules.

- With Core 0.8 and DAG-ML 0.10, tuning results expose
  `native_hpo_resume_state` in place of `methods_hpo_resume_state`.
  Earlier native HPO archives with retired fields cannot be resumed.
  Start a new study. R continues to use the Core CLI for native tuning.

- Custom local controllers can opt in to receiving missing feature values with
  `nirs4all_controller(..., allow_missing = TRUE)` in pipelines with no
  preprocessing or augmentation. Fit, retrain and prediction preserve
  `NA` and `NaN` for the controller. The independent `allow_infinite = TRUE`
  option preserves `Inf` and `-Inf` for controllers that assign them a
  method-specific meaning. Target and prediction validation still applies.
- Custom regression controllers can opt in to joint numeric responses with
  `nirs4all_controller(..., multi_output = TRUE)`. A local legacy fit without
  augmentation then accepts a finite samples-by-responses matrix `y`, and
  prediction returns a matrix in the fitted response order with the fitted
  response names. Controllers without the option keep one target per row.
- `allow_missing`, `allow_infinite` and `multi_output` apply to local
  pipelines only; `nirs4all_dag_cv_refit_predict()` refuses controllers that
  set them.

- `nirs4all_fit_role_recipe()` and `nirs4all_preprocess()` gain
  `sample_ids` and `row_inputs = list(external_parameter = list(sample_ids,
  values))`: the measured d of EPO (n4m ABI 2.28), keyed by sample ID. The
  IDs must equal the rows' sample IDs (default: the row names of `X`) in
  order; a missing or reordered ID is refused, never reordered. The fit passes
  the fit rows' d, the transform the transformed rows' d; n4m refuses the
  input when no step declares it. Existing recipes and the derived-d EPO are
  unchanged.
- Role-recipe fit, retrain, predict and preprocess pass missing feature
  values to n4m, whose role steps decide whether they are supported. Infinite
  values remain refused.
- `nirs4all_dag_role_adapter()` accepts a `classification` declaration
  (ordered `class_labels` and the auxiliary `prediction_ports`
  `probabilities`/`decision_scores`) for a terminal n4m classifier. Targets
  are the class ids `0..k-1`; the scored `oof` port carries the n4m class ids
  and each auxiliary port one n4m column per class id. The RAW wrapper
  `dagml.methods.classification.v1` binds the ordered vocabulary, and
  hydration refuses another order. The regression path is unchanged. The
  controller now reads the planned `params` by exact name (a plan without
  `params` no longer partially matches `params_fingerprint`), and a PREDICT
  view without listed rows selects every row of its named source, as the
  DAG-ML Octave and Python controllers do. Archive V2 does not yet accept the
  classification wrapper.
- `nirs4all_native_split()` accepts a samples-by-targets numeric matrix `y`
  for the target-aware kinds, alongside the existing vector. Its row names,
  if any, must equal `sample_ids`; the matrix is passed to
  `n4m::n4m_splitter_run()` unchanged, so SPXY, SPXY fold and grouped SPXY
  fold split on several target columns. n4m decides which kinds accept
  several columns and refuses more than one for KBins, binned stratified
  group folds and systematic circular splits. Vector `y`, the one-column
  case, the returned one-based native index order and the sample IDs are
  unchanged. `nirs4all_dag_cv_refit_predict()` still takes one target.
- Add `nirs4all_preprocess(object, X)`, which returns the matrix the learner
  of a fitted pipeline receives for `X`. It delegates to the owner of the
  fitted state (n4m's role-pipeline transform, or the fitted legacy or native
  N4MP step states) and refuses the embedded SNV → Savitzky-Golay → SIMPLS
  profile, whose preprocessing output stays inside the native model. Additive:
  existing fit, predict, export and import signatures and results are
  unchanged.

# nirs4all 0.8.0

- Adopt the Methods `n4m` 1.5 series (required lower bound 1.5.0),
  optional `dagml` / DAG CLI 0.5 series, and Core CLI / Python Core 0.6
  series. Optional Python workspace access also selects the full SDK 1.6
  series (required lower bound 1.6.0), whose Core requirement admits 0.6.
  `dagmldata` 0.2 and IO 0.2 requirements are unchanged. R declares
  lower bounds in DESCRIPTION; these documented series are the release targets,
  and moving to another minor requires an explicit consumer decision.
  Current-cohort qualification is pending owner-package availability and the
  executed package/native checks. Retaining the existing optional IO lower
  bound adds no IO 0.3 qualification claim.
- **Numeric change:** adopting Methods 1.5 from the previous 1.3 cohort also
  includes the Methods 1.4 standardization correction. Near-zero standard
  deviations below `10 * DBL_EPSILON` use a scale of 1, and mirror-mode
  Savitzky-Golay odd derivatives have exact-zero endpoints. Existing native
  PLS / Ridge / standardization fits can therefore produce different numerical
  outputs on rounding-noise columns. R continues to delegate all numerical
  work to Methods. Replaying historical fitted states retains their stored
  scales; retraining or refitting applies the newly selected owner rule.
- Existing R recipe, trained-state and archive schemas are unchanged;
  historical qualification snapshots retain their
  original cohort and are not relabeled as current evidence.

# nirs4all 0.7.5

- Dependency floors follow the native-container cohort: Methods `n4m >= 1.3.15`
  (native N4MM format 3), `dagml`/DAG CLI `>= 0.4.0`, and the Core archive CLI and
  Python `nirs4all-core >= 0.5.0`. The two Core requirement statements are
  aligned; `nirs4allio >= 0.2.6` is unchanged.
- `nirs4all_execution_profiles()` documentation now describes the five native
  profiles at version 1 (`native-workflow`, `native-conformal`,
  `native-methods-package`, `native-n4a-canonical`, `n4a-container`) instead of two.
  The embedded registry data is unchanged; R remains an externally federated
  surface, and readability, execution support and scientific qualification stay
  separate.

- `nirs4all_core_archive()` now opens Core N4a V1 containers (`archive$schema_version`
  1, profile `native-methods-package`). The Package schema is reported as
  `archive$package_schema_version` (2 predictor, 3 refit), the root physical member
  as `archive$package_member`, and `archive_id`/`archive_sha256` are the container ID
  and full-file hash. It gains an optional `entrypoint` forwarded to Core; old
  pre-V1 ZIP archives are refused with no fallback.
- Add `nirs4all_n4a_inspect()`, `nirs4all_n4a_produce()`,
  `nirs4all_n4a_predict()` and `nirs4all_n4a_retrain()` for canonical V1 `.n4a`
  containers through the `n4a-*` commands of `nirs4all-core-archive`. They take
  record files by path, return rows in physical record order aligned by owner
  sample IDs, keep the owner replay and receipt unchanged, and report
  readability without claiming executability. Core, DAG and Methods decide which
  recipes and profiles run; R has no method list and no fallback route.
- `nirs4all_n4a_retrain()` calls the Core owner `retrain_n4a_native`; the source
  ID and stored recipe come from the validated package and owner errors
  propagate unchanged.
- Add `nirs4all_n4a_write()` and `nirs4all_n4a_read()` for owner-neutral
  exchange of arbitrary members (data, recipes, results, scores, opaque host
  models) through the `n4a-write` and `n4a-read` commands. They take exact
  manifest, member-list and member files by path, update an immutable base
  without overwriting, return numbered extracted files plus the unchanged owner
  report, and need no Methods runtime. Readable is not executable.
- Every `nirs4all_n4a_*` transport accepts an optional `memory_budget_bytes`,
  forwarded to the CLI as the exact decimal text of `--memory-budget-bytes`.
  `NULL` or `""` (the default) sends no flag and R adds no cap or default. A
  whole number up to 2^53 - 1 or decimal text up to 18446744073709551615 is
  accepted; anything else, including a larger double, is refused before any CLI
  call. Reports keep `bigint_as_char = TRUE` and the exact `native_json`.
- Add `tests/n4a-canonical.R`, a `standard_scale` + `ridge` two-target profile
  witness (produce, inspect, predict, retrain) that skips explicitly without the
  native executable, Methods library and fixtures.

# nirs4all 0.7.4

- Licensing metadata only: the package is dual-licensed
  `CeCILL-2.1 | AGPL (>= 3)` (SPDX `CECILL-2.1 OR AGPL-3.0-or-later`) instead of
  `AGPL (>= 3)`, like the rest of the nirs4all ecosystem. `LICENSING.md` and
  `THIRD_PARTY_NOTICES.md` document the choice and the dependency licenses;
  both license texts are installed under `inst/LICENSES/`.

# nirs4all 0.7.3

- Replay Methods N4MM format 3 PLS state, with or without native embedded
  preprocessing, while retaining format 1/2 compatibility and strict recipe,
  dimension, capability and preprocessing ownership validation.
- Verify trained and native round trips against current Methods and genuine
  legacy format 1/2 fixtures; keep rejection of incompatible recipes and state.

# nirs4all 0.7.2

- Update the optional native runtime cohort to Core 0.4.5 and DAG-ML 0.3.41.
- Preserve the R APIs and numerical delegation to n4m 1.3.4.

# nirs4all 0.7.1

- Add native estimator pipelines with CV, candidate selection, refit, export,
  reload and retraining through the Core CLI.
- Add ordered multimodal source policies, native ragged summaries and one
  observed-target campaign per partial regression or classification target.
- Open, query, predict, export and import modern SDK workspaces through the
  validated Python/Core bridge, including paths with spaces and Unicode.
- Require Core 0.4.4, DAG-ML 0.3.39, IO 0.2.6 and n4m 1.3.4 for the new cohort.

Native model arithmetic and persistence stay in Methods; dataset projection
stays in IO, and phase execution stays in DAG-ML. These APIs qualify the
published finite profiles described in Core documentation. Workspace commands
validate a fresh snapshot for each invocation and do not keep a database or
model process open between calls.

# nirs4all 0.7.0

- Integrate DAG-ML 0.3.37, DAG-ML-Data 0.2.13, Core 0.4.2 and n4m 1.3.2.
- Expose and document native workflow, result, resumable tuning, conformal,
  robustness and complete multimodal predictor APIs.
- Retain explicit runtime paths through prediction, tuning resume, calibration
  and export; resolve executable names through PATH and support paths with spaces.
- Publish native workflow and tuning exports only after all members are staged;
  failed exports leave no incomplete destination and existing files are preserved.
- Run tuning tests against the installed package instead of source-relative files.

# nirs4all 0.6.0

- Load and replay the qualified native RolePipeline/N4ME archive V3 profiles
  alongside the existing V2 routes, preserving parent profiles during retraining.
- Replay supported V2/V3 ZIP archives through the public R facade without Python.
- Preserve sample and typed label alignment, lifecycle checks and native
  numerical execution in the qualified cross-language profiles.

U07 process V3 and licensed MATLAB remain outside this release claim. The
persistent process launcher retains its documented POSIX profile.
