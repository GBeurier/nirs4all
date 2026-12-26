# nirs4all 0.12.0

- `nirs4all_run_pipelines()` runs several recipes on several datasets.
  `nirs4all_pipeline_results()` reads the rows of a run with their parameters, the ranking, the
  report, the notices and the classes, and `nirs4all_pipeline_model()` gives the final model of a row.
- `nirs4all_run_pipeline()` has `n_jobs`, `checkpoint` and `workspace`.
- `nirs4all_calibrate_pipeline()`, `nirs4all_predict_intervals()`, `nirs4all_pipeline_robustness()`,
  `nirs4all_change_spectra()`, `nirs4all_robustness_report()` and `nirs4all_pipeline_explain()`
  read the model of a run or its `.n4a` file.
- `nirs4all_load_model()` reads the `.n4a` file of a run or of one fit, `nirs4all_transfer()` keeps
  its fitted steps on new data, `nirs4all_trained_on()` and `nirs4all_training_columns()` say what
  it was trained on. `nirs4all_pipeline_export()` writes a `.n4a` file under this suffix.
- `nirs4all_expand_recipe()` gives the variants of a recipe, and `nirs4all_recipe_keywords()` the
  words of the recipe language.
- A pipeline can use the models of R packages, as `r:mixOmics::pls`, `r:pls::plsr`,
  `r:ranger::ranger`, or a function of your package that returns a `nirs4all_controller()`. Core
  keeps the folds, the selection and the scores, and calls your R for each fit. The recipe can
  also name operators of Python, with the path of the Python in `NIRS4ALL_HOST_PYTHON`. The same
  recipe runs from Python, Octave, Node.js and Rust with the path of `Rscript` in
  `NIRS4ALL_HOST_R`. See `nirs4all_host()`.
- `nirs4all_calibrate_predictions()` and `nirs4all_apply_calibration()` give conformal
  intervals, or sets of classes, from the held-out predictions of any model. Repeated scans
  of a sample give one score, `unit` names a larger independent unit such as a plot, and
  `groups` gives each group its own intervals. The calibration can be written in the
  `.n4a` of its model.
- The classes of a dataset can be names: a character vector or a factor in `y`, with
  `dtype` `"<U8"` for names of at most 8 characters. The order of the levels is not used.
  `nirs4all_pipeline_predict()` and `nirs4all_n4a_predict()` return the predicted names in
  `labels` and the name of each class number in `class_labels`.
- `nirs4all_run_pipeline()` accepts a branch `by_metadata`: the rows of each group of a text
  column of the dataset take their own steps, then one model learns from all rows.
  `nirs4all_pipeline_predict()` takes the column of the new rows in `metadata`, a data frame
  or a named list.
- `nirs4all_run_pipeline()` reads every source of a dataset when `source_id` is absent; it
  read the source `"spectra"` before. `nirs4all_pipeline_predict()` takes the new rows in
  `dataset`, for a model of several sources or of repeated scans. `aggregate` adds scores by
  sample, and `search_checkpoint` keeps the finished trials of a search and continues it.
- **Changed results.** `nirs4all_run_pipeline()` and the other functions that
  train in nirs4all Core give the rows to the default folds, to splitters and to
  fits in the order of your dataset. Core sorted the sample IDs as text first,
  so renaming the samples changed the folds and the scores. You are affected
  when your IDs are not in sorted order and you do not declare `fold_ids`.
  Example: with rows named `s0, s1, s2, ..., s11`, a splitter read
  `s0, s1, s10, s11, s2, ...`. In one test dataset of 24 rows, shuffling the
  names moved the default-fold RMSE from 0.593 to 0.703; it now stays at 0.593.
  Sorted IDs keep every result, and saved models predict as before.
- **Changed results in most locales.** Sample IDs, groups and text classes take the
  order of their bytes, as in Python: `B, D, a, c`, and not `a, B, c, D`. Until 0.11.1,
  the folds of `nirs4all_dag_cv_refit_predict()` with groups of equal sizes, its random
  forests, and the fingerprints depended on the locale of the R session. Rows and
  values were always matched by ID. Names in lower case without punctuation keep every
  result. The levels of predicted text classes follow the same order; a factor keeps yours.
- **Changed default values.** A new training uses the defaults of n4m 1.11. They changed for
  AOM and POP PLS, robust, locally weighted, sparse, interval and random-subspace PLS, REP and
  the filter `filters.y_outlier`. Example: a sparse PLS-DA now gives the class with a linear
  discriminant; `classifier = "indicator"` gives the former result. NEWS of n4m 1.11 has each
  value. Parameters that you write yourself do not change.
- A trained pipeline saved with n4m 1.10 predicts as before, and `nirs4all_retrain()`
  fits it with the values it was trained with, also when a later version wrote it again.
  This holds for the files of `nirs4all_save()` and for the exported envelopes.
  One exception: write `threshold = 1.5` for `filters.y_outlier`, whose old value no
  file holds. To use the new defaults, fit the recipe with `nirs4all_fit()`; NEWS of
  n4m 1.11 names the changed values. A file of `nirs4all_save()` with an n4m selector and
  a learner of another package, such as glmnet, does not say which version wrote it: its
  retrain takes the new defaults. A saved role recipe that names a parameter which n4m 1.11
  removed is refused.
- An archive of `nirs4all_dag_export()` is read by the version that wrote it, so this version
  refuses those of 0.11.1. Train and export again, or keep the former library for them.
- `nirs4all_dag_cv_refit_predict()` and `nirs4all_result_compare()` give the `final` row
  last, after `avg` and `w_avg`. Select the rows by `partition`, not by position.
- `nirs4all_n4m_method("random_subspace_pls")` runs on fewer than 10 columns: without
  `features_per_subspace`, each model draws half of the columns.
- **Changed results.** A portable recipe that names Savitzky-Golay by an owner ID
  (`n4m.SavitzkyGolay`, `preprocessing.savgol`) and omits a value now gets the
  default of Methods: window 5, order 2, mode `mirror`. It got 11, 3, `interp`,
  which the class paths of the Python SDK keep. Write the values in the recipe to
  keep the old numbers. Saved models and `nirs4all_savgol()` do not change.
- **Changed results.** In `nirs4all_run_portable_pipeline()`, `n4m.Ridge` no longer
  scales the features by default, as in `nirs4all_fit()` and scikit-learn. Write
  `scale_x = TRUE` to keep the old numbers.
- **Changed results.** `nirs4all_n4m_method()` and the recipe names `n4m.RidgePLS` and
  `n4m.SparseSIMPLS` divide each feature by its standard deviation, as Core does. Without
  a `ridge_lambda`, `ridge_pls` takes 0.1; it took 1. In an example of the tests, a
  prediction goes from 1.020 to 1.215 and from 0.991 to 1.214. `scale_x = FALSE`, and
  `ridge_lambda = 1` for `ridge_pls`, give the old numbers. Files saved before predict
  and train again as before.
- **Breaking:** a sample or group ID is any text of 1 to 128 characters without control
  characters, such as `Lot 1 é/1`. It comes back unchanged. DAG-ML refused spaces and
  accents. Version 0.11 cannot read an archive with such a name.
- `nirs4all_run_portable_pipeline()` accepts every recipe that Core accepts, as
  Python and JavaScript do. R had its own shorter list of models, selectors and
  parameters: it refused `n4m:models.pls.pcr`, `n4m:selection.uve` or
  `scale_x` of `n4m.Ridge`. The refusal of a recipe now has the text of Core.
  `nirs4all_parse_execution_plan(core_cli = )` follows the same rule.
- A recipe given as a list is refused when it holds an integer of 2^53 or more.
  R rounded it without a message, so a seed changed the drawn candidates. Give
  such a recipe as JSON text: `nirs4all_run_pipeline()` keeps it exact.
- A comparison goes on when the method of one variant fails in cross-validation, for
  example a PLS with more components than bands. It stopped the run. The variant is
  left out as a whole and a warning names it with its error. This holds for
  `nirs4all_run_pipeline()` and `nirs4all_dag_cv_refit_predict()`
  (`outcome$bundle$scores$failed_variants`). A comparison without any variant that
  works, a missing package and every other error still stop the run.
- The warnings of a training in nirs4all Core are shown as R warnings.
- `nirs4all_run_pipeline()` accepts `folds`, a list of folds by sample ID. A row
  may be validated several times or never, as in a repeated K-fold or a shuffle
  split.
- Experiments no longer hold a second copy of the scores and predictions, so
  they are smaller. `nirs4all_open_experiment()` reads the format
  `nirs4all.experiment.v2` and refuses the directories written with nirs4all
  Core 0.10. `nirs4all_open_workspace()` warns about the runs that another
  version of nirs4all wrote.
- **Breaking:** `nirs4all_open_workspace()` and `nirs4all_import_workspace()` read
  Core projects, which the Python SDK writes since 1.11, with the Core command.
  Their argument `python` is now `cli`, and `NIRS4ALL_WORKSPACE_PYTHON` is not
  read. They no longer open the former `store.sqlite` workspaces of the Python
  SDK. In `nirs4all_workspace_runs()`, `native_run_id` is now `run_id`.
- `nirs4all_run_pipeline()` and `nirs4all_pipeline_retrain()` say what to pass
  when `dataset` is a file path or comes from `nirs4all_from_formats()`.
- `nirs4all_n4a_produce()` accepts `prediction_names`, to archive a survival
  model such as `models.heads.pls_cox`. Its response is (time, event) and its
  prediction is one risk, so the archive holds no score.
- `nirs4all_run_portable_pipeline()` uses the `sample_ids` of a plain-list
  dataset (it ignored them and reported positional identities) and forwards
  `axis`, `metadata` and `provenance`. Names that Core does not take, such as
  `plot 1` or `été`, give a warning and positional identities. A field that has no effect is
  named in a warning. It refuses what it used to misread: a factor target of a regression recipe (its level codes were
  fitted), a target given as text or as `TRUE`/`FALSE` (use `as.numeric()`), ragged or null cells (recycled), two target columns, and names of
  `X` or `y` that contradict the declared rows.
- `nirs4all_export_pipeline()` writes every number exactly. JSON recipes were
  rounded to 4 decimals and YAML recipes to 7 digits, so a small penalty could
  be exported as 0. Export affected recipes again.
- `nirs4all_export_pipeline(format = "yaml")` writes `true` and `false`. It wrote
  `yes` and `no`, which Rust and JavaScript read as text. Export recipes with
  such values again if another language reads them.
- `nirs4all_run_portable_pipeline()` refuses a target of decimal numbers for a
  classifier, as `nirs4all_fit()` and Python do. It made one class of each value.
- `nirs4all_run_portable_pipeline()` and `nirs4all_parse_execution_plan()`
  accept the Methods sample filters (`n4m:filters.*`), which Core already ran
  for the other hosts. A local fitted pipeline still refuses them.
- Portable recipes accept the PLS parameters `scale` and `solver`, which Core
  already ran for the other hosts. Contradictory values are refused.
- Sample IDs may be strings, factors or integers on every native prediction,
  calibration and workspace route. Decimal numbers such as 1.5 are refused. An integer of 2^53 or more, which R rounds,
  is refused and must be given as a string. Names of `X`, or of the targets
  given to `nirs4all_conformal_metrics()`, `nirs4all_robustness()` and
  `nirs4all_fit_role_recipe()`, that name other rows are refused.
- `nirs4all_n4a_retrain()` has `mode = "transfer"`: the fitted transformers and selectors
  are kept and only the model is fitted on the new rows, with the numbers of
  `nirs4all.retrain(mode="transfer")` in Python. `new_model` fits another model. Example:
  keep the scaler of instrument A and fit the Ridge on 8 samples of instrument B. A
  transfer has no folds and no score.
- New `nirs4all_native_json()` returns the exact JSON that Core or DAG-ML wrote
  for a result. Integers above 2^53 in archive inventories, datasets and result
  views are kept as text instead of being rounded. This includes unsigned
  integers of 2^63 or more, such as the seeds of a DAG-ML lineage.
- Vector arguments of `nirs4all_ranger()` and `nirs4all_ranger_classifier()`,
  such as `split.select.weights`, work in DAG campaigns.
- `integer64` values (targets, features, weights, external parameters, IDs)
  are read exactly, with or without the `bit64` package. They used to become
  numbers near zero without a message: always for features, and for targets
  and weights when `bit64` was not loaded. As a number, an `integer64` of 2^53
  or more is refused. Refit affected models.
- `nirs4all_load_pipeline()` refuses a JSON or YAML recipe with an integer of
  2^53 or more. It used to round it, so a seed could change without a message.
  `nirs4all_import_trained_pipeline()` checks the recipe of an envelope in the
  same way.
- **Changed results.** Fits with `nirs4all_parsnip()`, `nirs4all_mlr3()`, their
  classifiers and `nirs4all_controller()` repeat. These functions have a new
  argument `seed = 1L`, kept in the controller and used again by
  `nirs4all_retrain()` and DAG campaigns. The learners used to draw from the
  random state of your session, so two sessions gave two models. A
  `set.seed()` before the fit no longer changes the model: use `seed`. Fits and
  predictions give your random state back.
- `nirs4all_ranger()` and `nirs4all_ranger_classifier()` with `seed = 0` give
  the same forest each time. ranger reads 0 as "no seed", so each fit gave
  another one. Results with any other seed are the same as before.
- The `random_state` of a portable recipe is the seed of `n4m.BaggingPLS` and
  `n4m.RandomSubspacePLS` when they have none of their own. It had no effect.
- `nirs4all_dataset()`, `nirs4all_core_archive()`, the multimodal functions and
  the DAG campaigns use the executable named by `NIRS4ALL_CORE_CLI` or
  `NIRS4ALL_DAGML_CLI` before the one on `PATH`, like all other functions. With
  an older Core on `PATH`, a pipeline on a `nirs4all_dataset()` used that older
  version without a message.
- The native CLI now targets Core 0.11. Use `append_prediction` and
  `read_prediction` for standalone regression predictions, including
  host-declared split-conformal intervals. Native workflow and archive
  responses preserve UTF-8 labels even in the C locale.

- `nirs4all_from_formats()` uses the optional `nirs4allio` package, when it is
  installed, to validate and assemble the rectangular data. The matrix, target,
  sample identities, axes and provenance are the same. `nirs4allformats` alone
  is still enough.
- This route targets Formats R 0.6 and IO R 0.8. Missing categorical labels,
  including an explicit missing factor level, are refused.
- The default CV planner requires DAG-ML 0.13 (R package and CLI). Its
  interleaved assignments preserve the input order. For grouped CV, R sends
  the names in byte order to resolve ties between equal sizes.
  The materialized fold IDs and memberships remain available in the recipe.
- The package requires `n4m` 1.11 (ABI 2.32) and uses Core 0.11, DAG-ML 0.13 and
  IO 0.8. The optional Python snapshot bridge targets SDK 1.11 with Python Core
  0.11.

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
