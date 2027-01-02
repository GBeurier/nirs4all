# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Added

- New results in Python, R, JavaScript and Octave, with the same names: a result has `models`, and a model has its `score`, its `folds` and its `predictions`. New: `compare` with the uncertainty of a difference, `average_scans`, `score_on`, a metric of your own in `selection`, `refit`, `finetune_params` and `score`, `nirs4all.predictions` for the values of another program, `result.save` in a folder, a `.zip` file or a page, `keep_predictions`, `keep_models="all"`, and `contents` of a `.n4a` file, which holds no data of your laboratory by default. The former names, workspaces and `.n4a` files are not read: [From 1.11 to this version](docs/source/migration/from_1_11.md) has each old call and the new one.
- A recipe takes the file of a trained model or transformer as a step, as `{"model": "ridge.joblib"}` or `{"preprocessing": "scaler.joblib"}`, and uses it without training it: joblib, pickle, Keras, PyTorch, ONNX, `.n4a`, `.rds`, and the folders of AutoGluon and of a TensorFlow `SavedModel`. `{"file": "weights.pt", "class": "my_module.MyNetwork", "params": {...}}` reads weights alone. The exported `.n4a` holds the operator.
- `nirs4all.predict`, `calibrate` and `robustness` take these files and fitted estimators alone.
- `nirs4all.trained(object)` keeps the training of an object in a recipe. `FrozenEstimator` of scikit-learn does it too.
- A recipe without a model runs on spectra alone. Each step learns from the training rows and the answer has the rows after each step. Only a model, or a method that reads the targets, needs them.
- `refit` takes the criteria of its rank, `{"top_k": 2, "ranking": "mean_val", "metric": "mae"}`, or a list of them. A refit that fails leaves the cross-validation and the other refits. When it is the refit of the best pipeline, the next one that has a refit predicts, and a warning names it.
- `{"merge": "mean"}` before a model does the same as the mapping with `aggregate`.
- The steps between a branch and its merge, or the end of the recipe, run on every branch: transforms, `y_processing`, `exclude`, `sample_augmentation` and several models, with `finetune_params` or a generator. Only plain models could follow a branch.
- The list of a group of `by_metadata` holds several models, `exclude`, `sample_augmentation`, `feature_augmentation`, `concat_transform` and other branches, which learn from the rows of the group. A model after the groups, without a merge, gives one model for each group.
- `{"branch": {"_or_": [...]}}` before a model gives one branch for each choice, with the name of the choice.
- `None` is a choice of `y_processing` and of the other steps that can be absent, and `y_processing_params` holds the parameters beside the class.
- An augmenter of `transformers` can have its own scope, `{"transformer": ..., "variation_scope": "batch"}`.
- `concat_transform` takes a `name`, and another `concat_transform` in its list or in the list of `feature_augmentation`.
- `proba` beside `"predictions"` in a merge holds for every branch, `"na_policy": "ignore"` leaves the missing values to the operator, and `auto_transfer_preproc` takes `True` or the name of a preset.
- `auto_transfer_preproc` takes `preset` and `side_by_side`.
- `auto_transfer_preproc` takes the short names of 1.6 as candidates, such as `"snv"`, `"msc"` and `"snv>d1"`. An option of 1.6 is refused with the new word.
- `exclusion_chart` takes `color_by`, `n_components`, `title`, `partition` and `show_legend`, and `augment_chart` takes `max_samples`, `alpha_original` and `alpha_augmented`. The title says how many rows of how many are drawn.
- `custom_callbacks` in `train_params`, or `callbacks` in its `fit`, takes your Keras callbacks. Each fit works on new copies.
- `force_layout` beside a network takes `2d`, `2d_interleaved`, `3d` and `3d_transpose`, as in 1.6.
- A search takes the types of Python, as `(int, 1, 4)` and `(float, 0.1, 1.0)`.
- `chart(name, dataset=...)` takes every dataset that `run` takes, such as `(X, y)`.
- `structural_mlp` is a model of a recipe, as `{"model": structural_mlp}`.
- `nirs4all[all]` also installs Optuna, ONNX and LIME.
- A [page for scripts of 1.6](docs/source/migration/python_1_6.md) lists what to write today. The [command line page](docs/source/reference/cli.md) has a complete example of `nirs4all run`, and a refusal names the exact words to write.
- A model can follow the mean of the branches: `{"merge": {"predictions": "all", "aggregate": "mean"}}`, then the model.
- `pipeline_diagram` also draws a recipe before its run, from `pipeline` and `dataset`.
- `robustness` takes `prediction_noise` and `prediction_bias`, which change the predictions alone.
- `result.export_model` also writes a model of n4m, and the formats `.keras`, `.pt`, `.n4me`, `.json` (XGBoost) and `.cbm` (CatBoost).
- `prediction_names` names the outputs of a model that no target scores, as the risk of `roles.PLSCox`, in a recipe of steps. `result.transformed` has the predictions of each fold, and the result predicts, exports its model and trains it again.
- `register_controller` adds the objects of another library, and `controller` makes a step from functions.
- The parameters of a file take `skipfooter`, `comment`, `thousands`, `names`, `on_bad_lines`, a list of lines in `skiprows`, a regular expression in `delimiter`, letters such as `"A:C"` in `usecols` of a worksheet, `filters` and a folder of partitions for Parquet, and `password` for a `.zip` file. Text in UTF-16 is read.
- `dataset.remove_tag(name)` removes a tag.
- `print(dataset)` shows the range, the mean, the standard deviation and the missing cells of the spectra and the targets.
- `loss` of a PyTorch, Keras or JAX network can be a function, a class or an object, and a search can compare several.

### Changed

- IO 0.9 reads the datasets. In a fold file, `sample_id`, `id` or `sample` names samples and `index` counts the rows of the features file. Partition indices count these rows too. Check the earlier runs that read such a file, or that lost a row with a missing value. The [IO changelog](https://github.com/GBeurier/nirs4all-io/blob/main/CHANGELOG.md) lists the other changes.
- Formats 0.8 opens the vendor files. It corrects the values, axes or units of some packed NetCDF, MATLAB, HDF5, Excel, SPC and ENVI files. Check the runs on them.

- Numeric column names of a pandas table have no unit, as those of a file. They were read in nm, also for wavenumbers. Declare `unit` or `header_unit`.

### Fixed

- The views of `feature_augmentation` are the channels of a network again, as in 1.6: three views of 10 wavelengths give `(3, 10)` to PyTorch and `(10, 3)` to Keras and JAX. They gave one line of 30 values, which mixed the end of a view with the start of the next one. Train these networks again. The [guide](docs/source/user_guide/models/deep_learning.md) has the input for each recipe.
- A recipe given as a long JSON or YAML text on one line is read. It stopped with `File name too long`.
- Recipes with a model beside recipes without one, as `[[scaler, KFold(3)], [Ridge()]]`, are refused with what to write. They stopped with `KeyError: 'results'`.
- A recipe that names a class of an earlier version names the migration page.
- `print(dataset)`, `print_summary()` and `signal_type()` work when spectra have missing cells.
- Spectra after SNV or a derivative are recognised as `preprocessed` again.
- `set_aggregate` refuses a value that is not the name of a column, such as `True`, which had no effect.
- `task_type: classification` works in a configuration as in the argument.
- `get_dataset` and a folder without known files name what they expect.
- `result.export_model` says when the recipe has steps that the file does not hold. Its predictions on raw spectra were wrong without a message.
- `retrain` shows the warnings of its run.
- A Keras classifier compiled with a loss that has `from_logits=True` keeps that option in training, and its predictions are probabilities. Keras 3.16 lost it.
- XGBoost classifiers accept classes that do not start at 0 or have gaps, such as 1 and 2. They were refused.
- A `ColumnTransformer` as first step finds its columns by name or wavelength in every named dataset, and not only in a `MultimodalDataset`.
- `export_onnx_neural` accepts models trained on wavelengths.
- The best parameters of a search give tuples back as tuples.
- Python 3.14 can install `nirs4all[onnx]`.
- The guides no longer promise the `verbose` setting of `finetune_params`, which has no effect. Read the trials in the table `result.searches`.

### Removed

Each format now has one version, and this release reads its own files only. Train the models again, and keep the earlier installation for the earlier files and workspaces.

- `run_multimodal`. `run` accepts several sources.
- The short names `n4m.PLS`, `n4m.SNV` and the others in a recipe. Write the class, such as `n4m.roles.PLSRegression`, or the method, such as `n4m:models.pls.pls_regression`.
- `inspect_n4a` gives the list of members in `["readability"]["manifest"]` for every file.
- The functions that install Python and R environments, such as `prepare_r_runtime` and `restore_runtimes`. Install the other language yourself and name its program in `NIRS4ALL_HOST_R`.

## [1.11.1] - 2026-12-31

### Added

- `export_onnx_neural` shares a fitted dense PyTorch regressor as an `onnx-neural-regression@1` archive. Export a refitted run with an optional fitted `StandardScaler`, an evaluation-mode float32 module, or an admitted ONNX graph.
- `predict` runs the neural archive on CPU with named input rows and returns predictions in target order. The archive preserves float64 input centering and scaling when the producer used a fitted `StandardScaler`.

### Installation

- The SDK requires Core 0.11.3 or later within the 0.11 series. Install `nirs4all[onnx,torch]` to export from PyTorch and `nirs4all[onnx]` to read and predict with the archive.

## [1.11.0] - 2026-12-30

Version 1.11 is a new base for the Python package. Core runs every recipe. The former Python engine and synthetic spectra are gone.

**Keep your 1.10 environment.** Version 1.11 cannot read its `.n4a` files or workspaces. Use 1.10 to predict with those models, or train again in a new folder.

### Installation

- `nirs4all` installs Core 0.11.1 or later in the 0.11 series, IO 0.8 and Methods 1.11. Import the Python functions from `nirs4all`.
- The Python host requires scikit-learn 1.6 or newer for estimator tags.
- Install `nirs4all[optuna]` to search with `engine="optuna"`. The default search uses `n4m`.
- `nirs4all[onnx]` provides `export_onnx_linear` for fitted `Ridge` and `LinearRegression` models, optionally preceded by `StandardScaler`. It writes coefficients in `float32`.
- The optional libraries require PyTorch 2.4.1, TensorFlow 2.18, Keras 3.5, JAX 0.4.26 or AutoGluon 1.3 at minimum, depending on the extra.

### Data and recipes

- `run` accepts a complete `nirs4all_io.Dataset` and keeps its folds and origins.
- `nirs4all.dataset(X, y)` makes a `SpectroDataset` from arrays or tables. DataFrame columns name the bands and `sample_ids` supplies row names in place of the index.
- `data.rows(selector)` shows the samples, partitions and copy origins used by `data.x`, `data.y` and `data.metadata`.
- `data.bands("nm")` and `data.bands("cm-1")` convert a declared axis. Use `unit` when the column names omit the unit.
- `independent_unit_ids` lets several scans count as one specimen in fitting and scoring. Unequal scan counts require steps that accept sample weights.
- `expand_recipe(recipe, changes=True)` shows how the variants differ. `pipeline_columns(recipe, data)` checks the number of bands available to each step before fitting.
- A recipe can mix Python estimators, `n4m` methods and operators from R, Octave or JavaScript. Set the corresponding `NIRS4ALL_HOST_*` variables for the other languages.
- See the [Core changelog](https://github.com/GBeurier/nirs4all-core/blob/main/CHANGELOG.md) for shared functions, [DAG-ML](https://github.com/GBeurier/dag-ml/blob/main/CHANGELOG.md) for recipe steps and [IO](https://github.com/GBeurier/nirs4all-io/blob/main/CHANGELOG.md) for file formats.

### Training and search

- `run` gives each recipe its own search budget on each dataset. Read each run in `result.runs` or group them by name with `result.per_dataset`.
- `tuning` searches named steps across a recipe. `finetune_params` searches one model within each training fold and for the final fit.
- In `finetune_params` set `"eval_mode": "best"` to keep the 1.10 rule for ranking trials by their best fold.
- `result.searches` lists the parameters, scores and trials of each search. To continue, reuse the same `storage` with `"resume": True` in the search settings.
- Set `n_jobs` on `run` to train folds in parallel. `progress` reports completed work and `checkpoint` keeps finished folds after an interruption.
- `refit={"top_k": 3}` keeps the three best pipelines. `refit=False` keeps the validation results without fitting a final model.
- `result.notices` lists choices Core made for you, including the seed and default folds. `result.warnings` includes failed variants.
- `result.operators` identifies the program and library version for each step run outside Core.

### Results and saved models

- `result.report()` gives one row per model and dataset with validation and test scores.
- `nirs4all.results(result, "choices")` lists what each final model chose while fitting, such as the operators and chains of an AOM model with the score of each candidate.
- `result.compare(first, second)` compares models on rows they both predicted. Use `by_repetition=True` to score one prediction per specimen.
- `nirs4all.model(source, row)` selects the refit of a result row from a run, a workspace or the bytes of a saved run.
- `load_model` opens a model file by its contents or reads an experiment folder. Only open trusted files because loading fitted Python objects can run code.
- `transform` returns the data after a fitted step. `training_columns` locates the bands the model needs in a new dataset.
- Classifiers return labels in `y_pred` and the model’s numeric output in `raw_values`. `scoring_targets` applies learned class boundaries to new measurements.
- `open_workspace` gives access to saved runs, predictions, recipes and searches. Failed runs keep their error messages.
- `set_active_workspace` sets `NIRS4ALL_WORKSPACE` for this process and its children. Call it without a path to return to `./workspace`.

### Intervals and robustness

- `calibrate(model, data)` uses held-out rows. For existing predictions use `calibrate_predictions`, then `apply_calibration` for regression intervals or class sets.
- `multi_target_policy="joint_max"` calibrates simultaneous coverage for several targets. `unit` counts each specimen once and `group_by` gives each group its own calibration.
- `training_overlap` says whether Core could check the calibration samples. Supply `training_ids` when the estimator has no record of them.
- `change_spectra` applies one disturbance. `robustness` can keep the original calibration, recalibrate on changed spectra or fit the recipe again.
- `robustness_report` compares supplied predictions. `robustness_rows` gives a table by scenario, slice, target and coverage.

### Explanations and charts

- `explain` can show `vip`, `selectivity_ratio` or `coefficients` for a fitted native regressor. These profiles describe the columns reaching the model.
- `explain(..., include_rows=True)` supplies the rows for `spectral`, `beeswarm` and `waterfall` charts without installing SHAP. Install `nirs4all[explain]` for the Python SHAP and LIME engines.
- `chart("folds", dataset=data, pipeline=recipe)` previews validation rows before training.
- Save a chart as SVG or PNG, or use `.figure()` with `nirs4all[viz]` to edit it in Matplotlib.
- `compare_preprocessings` ranks treatments by how much they bring the centres or spreads of different datasets closer together.

### Removed or renamed

See the [migration guide](docs/source/migration/python_1_11.md) for individual imports, arguments, dataset methods, result fields and recipe keys.

- Remove `engine` and `allow_fallback` from `run` and unset `NIRS4ALL_ENGINE`. Unsupported recipes raise `nirs4all.UnsupportedRecipe`.
- Replace `PipelineRunner`, `PipelineConfigs` and `nirs4all.pipeline` with `nirs4all.run`. Use an estimator with `fit` and `transform` or `predict` in place of `register_controller`.
- `nirs4all.synthesis`, `generate_preflight` and the `N4A_GENERATE_PLUGIN` setting have no replacement. Save generated spectra with 1.10 before upgrading.
- `generate` makes plans from lists of choices. Use `generate_variants` for recipe generators such as `_or_`.
- Use the [migration table for preprocessing, splitters and models moved to `n4m.roles`](docs/source/migration/python_1_11.md#classes-that-moved-to-n4m). Update class paths in JSON and YAML too.
- Replace `nirs4all.config` validation and schemas with `recipe-check` and `dataset-check`. Remove `CacheConfig` and `cache`.
- Replace `FileConfig`, `ColumnConfig`, `PartitionConfig` and `LoadingParams` from `nirs4all.data` with a configuration dictionary passed to `DatasetConfigs`.
- Replace `DatasetConfigs.from_io_infer(path)` with `DatasetConfigs.from_io(nirs4all_io.infer(path))`. Import `TaskType` from `nirs4all.core` and omit `threshold` from `detect_task_type`.
- Replace `header_unit_recorded()` with `header_unit() is not None`. Pass `layout` to `x` and `columns` to `metadata` by keyword.
- `set_source_path` and `set_content_hash` have no replacements. Keep your own file references alongside the dataset.
- Rebuild an edited dataset with `dataset` in place of `update_features`. For processed columns use `transform` in place of `get_merged_features`.
- Replace `nirs4all.core.metrics` scoring calls with `diagnostics`. Read scores by partition, for example `row["scores"]["val"]["rmse"]`.
- Replace `get_oof_predictions` with `result.predictions.filter_predictions(partition="val")` and select the individual folds. Use `branch_name` for `filter_by_branch`.
- Import `Predictions` from `nirs4all` and replace `iter_entries` with `to_dicts()`. Use `pandas.read_parquet` for a standalone table in place of `from_parquet`.
- `relation_replay_manifest`, `relation_replay_manifests` and `relation_materialization_manifest` have no direct replacement. Keep the source configuration with the recipe.
- Replace `WorkspaceStore` with `open_workspace`. Version 1.11 has no equivalent of `workspace convert`, `workspace copy-v5` or `upgrade_workspace_copy`.
- For a pickled 1.10 `SpectroDataset`, save its arrays in 1.10 and rebuild it with `dataset`.
- Replace `BundleLoader` and prediction by `chain_id` with `predict(model, data)` or `predict(row, data)`. Save new predictions with `to_dataframe()` and keep `workspace_result_metadata` separately.
- Replace `calibrate(..., coverage=...)` with `calibrate(..., coverages=...)`. Pass the calibration and the output of `predict` to `predict_calibrated`.
- Drop `as_predict_result` from `calibrate` and `predict_calibrated`. The first returns a dictionary and the second a prediction with intervals.
- Replace `PredictionAnalyzer` plots with `chart` and `PreprocPCAEvaluator` with `compare_preprocessings`.
- Replace `explainer_type` with `method` and `n_samples` with `n_background`. Use `random_state` in place of `seed`.
- Replace `Run` and `RunStatus` with the records and `status` from `open_workspace(path).find_runs()`. The Studio job functions, schema constants and size limits have no public replacements.
- Import `push_results`, `push_archive`, `fetch_archive`, `pull_scores` and `pull_public_scores` from `nirs4all_providers.server`.
- Replace `is_torch_available`, `is_jax_available` and `is_keras_available` with `nirs4all.utils.is_available` and the library name.
- Drop the `native`, `migration`, `transition` and `reports` installation extras. Use the base package for Core and `result.report()` for report tables.
- The `nirs4all` command uses Core’s named options. Replace `workflow run`, `workflow predict` and `workflow load` with `run`, `predict` and `load_model`.
- Replace `tuning run` and `tuning resume` with `run` and a `tuning` block. Use `search_checkpoint` with `storage` and `resume` to continue from the command line.
- Replace `workspace list-library` with `workspace-recipes` and `workspace tuning export` with `workspace-searches --run-id ID`.
- Replace `robustness-report` and `workspace robustness export` with `robustness_rows --input FILE` or `robustness_rows --workspace DIR --record-id ID`.
- Use `--test-install` and `--test-integration` in place of the single-dash and underscore spellings.

### Results that change

Each example compares the same analysis in 1.10 and 1.11. See the [migration examples](docs/source/migration/python_1_11.md#results-that-move-without-a-message) and [method defaults](docs/source/migration/python_1_11.md#new-default-settings) for other cases.

- **Retrain regressions on whole numbers.** The model learns measured values instead of ranks, so RMSE changed from 0.496 to 2.481 for grades and from 12.3 to 74.8 for beef marbling.
- Spectra and targets retain double precision because conversion to `float32` rounded the inputs. A random forest’s RMSE on berries changed from 4.285 to 4.316.
- Named bands and targets follow training order because a test file can reorder its columns. In one example, matching bands by name reduced RMSE from 60.5 to 0.0001.
- NumPy masks hide missing targets from scoring because the stored value under a mask is unobserved. In one example validation RMSE fell from 28.94 to 0.25.
- SNV processes each instrument separately to avoid mixing signals, changing validation RMSE from 7.72 to 9.82. Put `{"merge_sources": "concat"}` first to process them together.
- With no splitter, validation partition or supplied folds, Core makes two training folds because choosing the winner on test rows inflated its test score.
- `result.top()` ranks by validation score because sorting on the test score could put the worst model first. The first row’s validation RMSE changed from 6.68 to 1.81 in one comparison.
- Test predictions follow input order because sorting row numbers as text put row 100 before row 99. Accuracy recomputed against the original labels changed from 0.45 to 0.90 while the reported score stayed correct.
- Without `random_state`, Core uses seed 91 to make training repeatable. A forest that gave RMSEs of 3.796 and 3.893 gave 3.985 on both runs.
- `finetune_params` uses the mean fold score so one favourable fold no longer decides the search. Test RMSE changed from 0.619 to 0.574 on beer and from 4.15 to 5.26 on berries.
- Declared repetitions stay together during tuning to keep training specimens out of validation. A nearest-neighbour search chose 30 neighbours instead of one and test RMSE fell from 1.53 to 0.87.
- Tuning after SNV uses the transformed spectra because those are the inputs the model receives. In one `Ridge` search RMSE fell from 8.78 to 4.26.
- `repetition_method="vote"` counts class decisions because averaging probabilities can reverse a majority. Use `"mean"` to average probabilities.
- With `independent_unit_ids`, `val_score` and `test_score` count specimens because several scans of one specimen should carry one vote. Validation RMSE changed from 0.17700 to 0.14648.
- **Repeat runs with `balance` followed by a transform and another `sample_augmentation`.** Some copies had another row’s target, and restoring the correct pairs changed RMSE from 5.67 to 3.72.
- `params` beside a Python estimator sets its parameters because the previous run ignored that mapping. For `Ridge` with `alpha=500`, RMSE changed from 0.283 to 3.186.
- `feature_augmentation` with `"action": "replace"` drops the original spectra because only the new views were requested. Validation RMSE changed from 12.51 to 12.63.
- `exclude` after SNV judges the transformed spectra because the filter follows that step. RMSE changed from 4.51 to 4.81.
- A scaler in `by_metadata` learns separately at each site because the branches represent different populations. RMSE changed from 2.149 to 0.437.
- A multiclass stack receives every class probability because the first column alone loses information. Balanced accuracy changed from 0.533 to 0.783.
- Without test rows, a stack’s `result.best` gives training predictions because it describes the final fit. In one example this gave RMSE 0.681, while `result.cv_best_score` gave 1.177 for validation.
- A PyTorch classifier without `loss` uses a classification loss because class numbers are labels. Balanced accuracy changed from 0.52 to 0.86.
- Calibration on training rows can underestimate errors on new samples, so the former `active` guarantee becomes `invalidated` when Core detects overlap. In one example a nominal 90% interval covered only 36% of new samples.
- `retrain(..., mode="full")` can select a new winner because it repeats the search on the new dataset. Use `mode="transfer"` to keep fitted preprocessing and fit only the last model.
- `auto_transfer_preproc` compares up to three chains by default because the best spectral match can lose the target signal. Each of them must bring the instruments closer than the raw spectra do. Use `top_k: 1` to keep the former choice.
- `explain` attributes class probabilities because the numerical codes of classes have no quantitative meaning.
- `roles.AOMPLS` tries up to 15 components instead of three to follow the published settings. Error fell from 0.149 to 0.133 standard deviations of the target.
- `roles.SparsePLSDA` uses linear discriminant analysis to assign classes in place of the largest indicator. The misclassification rate changed from 27% to 14%.

## [1.10.0] — 2026-12-19

### Prediction identities and calibration

- Results report the name you give to a meta-model, with
  `MetaModel(name=...)` or the `name` key of the step. Earlier versions showed
  `MetaModel_<class>`.
- **Recheck earlier conformal results** if replayed predictions could be
  out of order or a specimen could occur in both calibration and prediction.
  Earlier SDKs could discard labels when collecting predictions or use
  different labels to check for overlap. Compare the original specimen
  IDs with the observations and repeat calibration if they disagree.
- Calibration checks physical labels on replayed predictions against the
  selected rows when the replay carries labels. It refuses conflicting IDs
  and accepts a single native regression column for a one-dimensional
  calibration target. Pass the observation IDs as `sample_ids` to
  `conformal_metrics` to check row order. Unlabelled truth and unlabelled
  replayed predictions remain positional.
- The dataset sample ID column is now always reconciled with explicit
  `sample_ids`, and the `sample_ids`, `physical_sample_ids` and
  `physical_sample_id` metadata keys must agree. Non-string or conflicting
  labels are refused instead of being ignored.
- Workspace prediction rows retain physical labels separately from numeric
  positions. Robustness reports now use the labels and no longer present
  positions as specimen IDs. This changes report metadata and fingerprints.
  Old rows lacking labels cannot recover them from positions. Audits of
  saved point predictions can run without a feature matrix. Spectral
  perturbations still require the matrix and a frozen predictor.

## [1.9.0] — 2026-12-19

### Split placement and mixed execution

- Choose raw or preprocessed calibration distances by placing Kennard–Stone
  or regression SPXY before, between or after supported transforms. The model
  fits its preprocessing on each training fold. Both procedural Methods
  holdouts and the iterable roles work with this ordering.
- The Python SDK uses Core 0.10 and requires DAG-ML 0.12.1 or later in the
  0.12 series for ordered selection of all nested outputs.
- Expanded model and preprocessing sweeps use DAG-ML validation selection.
  Independent final fits run only for the winner. Explicit fold-weight transfer
  keeps each requested fit in its originating run. Repetition reshapes now
  support CV-only evaluation and expose identity-aligned predictions.
- Partial shuffle splits bind the final training population to the rows
  represented in the folds. Flattened processing blocks carry the physical
  coordinates of each block.

### Check the independence of earlier test results

- Re-run evaluations that used an implicit test set after a boolean mask,
  an open-ended slice or negative row indices. The SDK now resolves the
  original row positions before building datasets. It rejects duplicate
  positions within or across partitions. Earlier runs could assign new
  identities to copies of the same row and report optimistic scores.
- Keep each specimen in a single partition. The SDK now refuses shared
  repetition identities across training and external testing, including
  single-fold file holdouts. Reshaping scans also checks this boundary.
  The repeated-scan examples now use independent specimens.
- Re-run pipelines that reshaped repetitions after excluding observations.
  Both reshapes now retain the original features, targets and metadata
  of each surviving scan. Reshaping after augmentation is unsupported.
- The positional YAML and dictionary loader now refuses unhandled top-level
  `partition` and `partitions` rules. Earlier versions could treat all
  rows as training data.
  Supply separate train and test files or use the IO materialization API.

### Re-evaluate separation pipelines

- Re-run preprocessing branches merged by row before a downstream model.
  Earlier Python filters could route validation and test rows using their own
  targets. Distinct filter and tag chains now require target-free routing.
  The fitted predicate and transforms travel with the exported predictor
  when their owners support serialization.
- Metadata routing now uses DAG-ML for training, validation and explicit
  refit. Overlapping validation splits count each identity once in the
  aggregate score. Provide the routing column when predicting new rows.
  SPXY can run before the branch or after the X-only feature merge.

### Re-evaluate prediction-feature stacks

- Re-run regression pipelines using duplication `merge="all"` or a branch-local
  `MetaModel` followed by a best-by-RMSE feature merge. Earlier validation
  predictions could depend on held-out labels through another fold.
  DAG-ML now trains upstream models and selects branch outputs inside each
  outer training fold. Predictions, scores and row counts can change.
- The downstream estimator is the default output of these two profiles.
  Export a specific fitted producer through `result.runs`. Prediction uses
  its captured transforms, estimators and column order.

### Python execution API

- Loading calibration, robustness or tuning results now opens the workspace
  read-only. Missing records still raise `KeyError`. A lookup no longer
  creates a missing store or starts array maintenance.
- Prediction history, detached statistics and merge sources now use
  read-only SDK v5 snapshots. `Predictions.from_workspace` raises
  `FileNotFoundError` for a missing store. Check `MergeReport.errors`
  for unavailable sources. To read SQLite schemas 2–4, first use
  `nirs4all.workspace.upgrade.upgrade_workspace_copy` on a closed store.
  (SDK 1.11.0 removes this function.)

- Use `nirs4all.run` for DAG execution and `nirs4all.predict` for a saved
  checkpoint or a named archive output. For trusted fitted Python chains,
  use `WorkspaceStore.replay_chain`. The Python runner, orchestrator,
  `PipelineExecutor`, `ExecutorBuilder`, `MinimalPredictor` and the former
  Python refit modules have been removed from the distribution.
- Trace extraction and `MinimalArtifactProvider` remain available for lookup.
  Arbitrary trace prefixes cannot be executed as fitted checkpoints. Save the
  intended output explicitly before deployment. Existing serialized step values
  retain their original import path.
- Run splitters, fold files, model fitting and tuning through
  `nirs4all.run`. Direct `StepRunner` calls to these built-in controllers
  now fail before fitting. The removed controller loop could choose
  hyperparameters using the same validation rows it later scored.
  Re-evaluate results from that low-level interface.

### Fitted transform and classifier replay

- Check predictions from chains with multiple target transformations.
  Python bundle readers and newly generated scripts now undo every stage
  in reverse order. Older exports could return values in an intermediate
  scale. Regenerate affected standalone scripts from the saved chain.
- Saved feature steps must provide `transform`, and target steps must provide
  `inverse_transform`. Previously an unsupported feature step could be
  skipped by the reader or fitted on incoming data by a standalone script.
  Replace transductive transforms such as MDS before training a deployable
  pipeline. Discard predictions affected by either behavior.

- Check earlier predictions from classifier fold ensembles in Python workspaces,
  host bundles and standalone scripts. Earlier readers could average numeric
  label IDs, producing values outside the fitted classes. Replay the saved folds
  with the updated reader and regenerate affected `.n4a.py` scripts. Scripts embed
  their prediction code and do not change when the SDK is upgraded.
- Hard voting preserves the label dtype and each target for fitted estimators
  that expose `classes_` and return labels from `predict`. The smallest label
  wins a tie. Voting weights must be finite and nonnegative with positive sum.
  Regression still accepts signed weights with a finite, nonzero total.
- Standalone scripts can now replay a single `fold_all` training artifact.

## [1.8.0] — 2026-12-18

### Multimodal execution and result fidelity

- Use Core 0.9 and DAG-ML 0.12 with IO 0.6, Formats 0.5 and Methods 1.10.
  The SDK exports `run_multimodal` and `NativeMultimodal` from Core.
- For overlapping validation folds without class probabilities, DAG-ML
  combines class predictions by vote for each sample. This can change
  validation scores and the selected classifier.
- Multimodal projections preserve masked targets as NaN. Use the recorded
  masks when computing statistics. Class labels and probabilities have
  separate roles. Historical exports with zero-filled missing targets
  cannot be repaired without the original validity information.
- Group identities travel with held-out and fresh prediction samples.
  Reordered direct targets are rejected. Regenerate signed requests when
  changing cohorts.
- The experimental Linux CPU mixed host trains a fixed Python and R
  regression DAG, optionally with grouped nested stacking or an installed
  model controller. Use `additional_r_alphas` for independent R Ridge
  nodes with separate runtime locks, including different R versions.
  Prediction uses retained state in fresh workers.
  Retraining requires an explicit request and matching inputs.

### Workspaces and upgrades

- Use `nirs4all workspace inspect` to identify a native project and
  `nirs4all workspace copy-v5` for an offline comparison copy of a closed
  SQLite and Parquet store. Retain the original for rollback. The SDK
  reports historical projections missing target masks.
- Inspect Python archive dependencies with `nirs4all artifacts requirements`
  before loading a trusted model. Keep the matching original runtime for
  older archives whose dependency versions differ. See the
  [workspace guide](docs/source/reference/workspace.md) for the supported
  profiles and limitations.

## [1.7.0] — 2026-12-16

### Methods 1.10 (ABI 2.31)

- Replace `TransferMetricsComputer` with `roles.TransferMetrics`
  (`utilities.transfer_metrics`). Use `seed` for `random_state` and pass
  `target=` to `nirs4all.api.catalog.procedure_outputs`. Set `paired=True`
  only with matching sample identities. Centroid and spread use pooled PCA.
  On a 60 × 4 standard normal matrix (NumPy generator seed 12) shifted by
  five, the centroid distance stays 10 in the SDK and changes from nearly
  zero to 10 for direct Methods calls. Above 100 rows spread uses native
  seeded subsampling.
- The selector keeps independent domains. Its `cka` weight (30%) now uses
  `covariance_similarity` from separate PCA scores. On the same matrix
  plus the next normal draw, this changes 0.902387 to 0.993416. RV changes
  from 0.964418 to 0.997775 and Procrustes from 0.509740 to 0.654016.
  Linear CKA is unavailable without pairs (0.452777 with declared pairs).
  Rankings may change. Neighborhood comparisons use the smaller retained
  PCA rank of the two domains. The raw statistic is unavailable when
  twice the requested neighbor count reaches the smaller sample count.
  Supervised proxy scores now fit preprocessing, scaling and PCA within
  each validation fold. Recompute prior recommendations.
- Replace `ExtendedMultiplicativeScatterCorrection` with `roles.EMSC(degree=2)`
  or `preprocessing.scatter.emsc`. Keep the degree and drop `scale` and
  `copy`. Use `fit` on training spectra and `transform` on held-out rows.
  The native QR solve replaces NumPy least squares. Roundoff can differ.
  The largest absolute difference was 2.40e-14 for degrees 0–2 on
  four held-out spectra after fitting 15 (40 channels, seed 118).
  Rank-deficient designs and zero slopes raise `N4MError`.
- VSN uses direct SVD and stable centering. Recheck weak-contrast results.
  Use `formulation="smooth_then_difference"` instead of the removed
  Norris–Williams preset `nirs4all_0_9_1`.

### Methods 1.9

- Since Methods 1.9, fresh fits use the corrected three-channel
  AsLS penalty, explicit unclipped absorbance and requested spline degrees.
  Refit migrated recipes and compare results before reusing prior scores.

### Breaking changes to augmentation and splitting

The following Python classes and their re-exports have been removed.
Replace each import with `from n4m import roles` and construct
`roles.method_class(method_id)(**params)`. Serialized class references use
`n4m:<method_id>`. Catalog steps use the bare ID and role.

| Removed SDK class | Methods ID | Parameter migration |
| --- | --- | --- |
| `MixupAugmenter` | `augmentation.mixup.mixup` | Keep `alpha`. Use a training-only sample step with targets. |
| `LocalMixupAugmenter` | `augmentation.mixup.local_mixup` | Keep `alpha` and `k_neighbors`. Supply targets as for global mixup. |
| `SmoothMagnitudeWarp` | `augmentation.spectral.magnitude_warp` | Split `gain_range` into `gain_lo` and `gain_hi`. Keep `n_control_points`. |
| `LocalWavelengthWarp` | `augmentation.wavelength.local_warp` | Keep `max_shift` and `n_control_points`. |
| `Spline_X_Simplification` | `augmentation.splines.spline_x_simplification` | Keep `uniform`. Omit `spline_points` for automatic selection. |
| `Spline_Curve_Simplification` | `augmentation.splines.spline_curve_simplification` | Keep `uniform`. Omit `spline_points` for automatic selection. |
| `BandMasking` | `augmentation.spectral.band_mask` | Use `n_bands_lo`, `n_bands_hi`, `bw_lo`, `bw_hi`. Set `mode="interp"` and `bw_hi=20` for the previous settings. |
| `LocalClipping` | `augmentation.spectral.local_clip` | Keep `n_regions`. Replace `width_range` with `width_lo` and `width_hi`. Set `width_hi=20` for the previous range. |
| `SystematicCircularSplitter` | `splitters.systematic_circular` | Keep the fractional `test_size` and supply the numeric target. |
| `SPlitSplitter` | `splitters.split_splitter` | Keep the fractional `test_size`. The catalog PLAN route requires a dataset with a numeric target. |

Use `seed` in place of the operator's `random_state`. Recheck seeded runs
and saved split assignments. Methods owns the draws, interpolation and
twinning rules. Warps use linear interpolation between control points.
The wavelength-aware sample adapter orders columns by physical wavelength
and restores the input order. This also corrects the native wavelength shift
and stretch on descending axes. For raw catalog recipes supply an increasing axis.
Band masking now defaults to zero fill. Masking and clipping use an upper
width bound of 15 by default.

Mixup appends rows with jointly mixed spectra and targets and records both
parents. Local mixup excludes the query by identity even for identical spectra.
Use the [catalog example](docs/source/user_guide/augmentation/augmentations.md#28-mixing-training-samples)
for these operations. The target-preserving transformer path refuses them.

### Breaking changes to augmentation

Use `from n4m import roles` and pass the generated roles to `sample_augmentation`. Map random_state to seed and retain other parameters unless listed below. Repeated calls use successive seeds. Choose detector_model by name instead of importing DETECTOR_MODELS.

| Removed SDK class | Methods ID | Parameter migration |
| --- | --- | --- |
| `WavelengthShift` | `augmentation.wavelength.wavelength_shift` | Use shift_lo and shift_hi instead of shift_range. Default ±1 replaces ±2. |
| `WavelengthStretch` | `augmentation.wavelength.wavelength_stretch` | Split stretch_range into stretch_lo and stretch_hi. |
| `GaussianSmoothingJitter` | `augmentation.spectral.gauss_jitter` | Split sigma_range into sigma_lo and sigma_hi. Keep kernel_width. Defaults are 0.5–1.5 and 9. |
| `UnsharpSpectralMask` | `augmentation.spectral.unsharp_mask` | Split amount_range into amount_lo and amount_hi. Keep sigma and kernel_width. |
| `ChannelDropout` | `augmentation.spectral.channel_dropout` | Keep dropout_prob and mode. Defaults are 0.05 and zero. |
| `Spline_Smoothing` | `augmentation.splines.spline_smoothing` | Only the seed is available. |
| `Spline_Y_Perturbations` | `augmentation.splines.spline_y_perturbations` | Keep perturbation_intensity. Omit spline_points for automatic selection. |
| `Rotate_Translate` | `augmentation.random.rotate_translate` | Keep the named parameters. |
| `MoistureAugmenter` | `augmentation.environmental.moisture` | Replace water_activity_range with use_aw_range=True and aw_low, aw_high. Default delta is zero. |
| `ParticleSizeAugmenter` | `augmentation.scattering.particle_size` | Replace size_range_um with use_size_range=True and size_range_low_um, size_range_high_um. |
| `EMSCDistortionAugmenter` | `augmentation.scattering.emsc_distort` | Split multiplicative_range and additive_range into mult_low, mult_high and add_low, add_high. |
| `InstrumentalBroadeningAugmenter` | `augmentation.scattering.instrument_broaden` | Use use_fwhm_range=True and fwhm_low, fwhm_high for fwhm_range. Default fixed fwhm is 5. |
| `DeadBandAugmenter` | `augmentation.scattering.dead_band` | Replace width_range with width_low and width_high. Defaults are 5–10 and probability 0. |
| `DetectorRollOffAugmenter` | `augmentation.edge_artifacts.detector_rolloff` | Keep the named parameters. |
| `StrayLightAugmenter` | `augmentation.edge_artifacts.stray_light` | Keep the named parameters. |
| `EdgeCurvatureAugmenter` | `augmentation.edge_artifacts.edge_curvature` | Keep the named parameters. |
| `TruncatedPeakAugmenter` | `augmentation.edge_artifacts.truncated_peak` | Split amplitude_range and width_range into amplitude_min, amplitude_max and width_min, width_max. Default peak_probability is 0.5. |
| `EdgeArtifactsAugmenter` | `augmentation.edge_artifacts.edge_artifacts` | Keep the named parameters. |

### Breaking changes to scaling

Drop copy for all Methods roles. Use fit_transform on the matching role in place of baseline, spl_norml, norml or log_transform. For matrix-wide norml bounds other than (-1, 1), reshape the matrix into one column before scaling and restore its shape afterwards. Native roles expose forward processing only. Inverse transforms and partial_fit are unavailable. Fit on training data before applying to held-out rows.

| Removed SDK class | Methods ID | Parameter migration |
| --- | --- | --- |
| `LocalStandardNormalVariate` | `preprocessing.scatter.local_snv` | Rename constant_values to constant_value. Keep window and pad_mode. |
| `AreaNormalization` | `preprocessing.scatter.area_normalization` | Keep method. |
| `Baseline` | `preprocessing.scaling.baseline` | No parameters. |
| `Normalize` | `preprocessing.scaling.normalize` | Split feature_range into feature_min and feature_max. The default pair selects column L2. |
| `SimpleScale` | `preprocessing.scaling.simple_scale` | No parameters. |
| `LogTransform` | `preprocessing.scaling.log_transform` | Use numeric base (0 for natural log), offset, auto_offset and min_value. |

### Breaking changes to baselines

These settings select the previous pybaselines profiles. Drop copy and rename poly_order to polyorder. For RollingBall, replace a missing smooth_half_window with the chosen half_window. Small solver differences can affect convergence, especially at high penalties.

| Removed SDK class | Methods ID | Parameter migration |
| --- | --- | --- |
| `AirPLS` | `preprocessing.baselines.airpls` | Keep the remaining parameters and set `edge_fraction=0.0`, `edge_weight=0.0`. |
| `ArPLS` | `preprocessing.baselines.arpls` | Keep the remaining parameters and set `lam=1000000.0`. |
| `ASLSBaseline` | `preprocessing.baselines.asls` | Keep the named parameters. |
| `BEADS` | `preprocessing.baselines.beads` | Keep the remaining parameters and set `lam_0=1.0`, `lam_1=1.0`, `lam_2=1.0`, `tol=0.01`. |
| `IASLS` | `preprocessing.baselines.iasls` | Keep the named parameters. |
| `IModPoly` | `preprocessing.baselines.imodpoly` | Keep the remaining parameters and set `polyorder=5`, `deviation_points='all'`, `tol=0.001`. |
| `ModPoly` | `preprocessing.baselines.modpoly` | Keep the remaining parameters and set `polyorder=5`, `reference_spectrum='previous'`, `stop_rule='baseline_change'`. |
| `RollingBall` | `preprocessing.baselines.rolling_ball` | Keep the remaining parameters and set `half_window=50`, `smooth_half_window=50`, `edge_mode='linear_extrapolate'`. |

### Breaking changes to models

Fit the generated `roles.PCR` regressor inside the pipeline. PCA and regression share the same training scope.

| Removed SDK class | Methods ID | Parameter migration |
| --- | --- | --- |
| `PCR` | `models.pls.pcr` | Keep n_components. The default becomes 2 with scale_x=True. Use n_components=10 and scale_x=False for the former centered-only profile. |

### Breaking changes to derivatives

A mixed Core pipeline materializes the spectra in float64 before the first host transform. For Detrend followed by FirstDerivative, this changes the precision of detrending on float32 inputs. On the seeded regression example with gradient boosting, a maximum derivative change of 1.41e-7 changed tree splits and held-out RMSE from 22.155 to 21.888. For SNV followed by FirstDerivative and ten-component PLS on the same spectra, keeping float64 between steps changed individual predictions by up to 0.003508 with the same selected recipe. Refit downstream estimators.

The generated derivative also routes affected variant searches through Core. With overlapping validation folds, DAG averages repeated predictions for each sample before scoring. On the seeded six-pair preprocessing search this selects MSC → Detrend → MSC → FirstDerivative with validation RMSE 14.449551. The historical oracle counted 39 validation occurrences for 38 samples and selected SNV → Detrend → MSC → FirstDerivative. This comparison uses validation only.

Use generated roles without copy. Replace first_derivative, second_derivative, gaussian and norris_williams with fit_transform on the corresponding role.

| Removed SDK class | Methods ID | Parameter migration |
| --- | --- | --- |
| `FirstDerivative` | `preprocessing.derivatives.first_derivative` | Keep delta and edge_order. |
| `SecondDerivative` | `preprocessing.derivatives.second_derivative` | Keep delta and edge_order. |
| `NorrisWilliams` | `preprocessing.derivatives.norris_williams` | Keep gap, segment and delta. Rename deriv to derivative_order. The default centered_gap stencil changes endpoint behavior. Specify formulation="smooth_then_difference" for the previous operation. |
| `Gaussian` | `preprocessing.smoothing.gaussian` | Keep sigma and order. The default order changes from 2 to 0 (smoothing). |

### Breaking changes to features

The generated role uses the native discrete wavelet layout. Refit downstream models and discard wavelength labels on coefficient axes.

| Removed SDK class | Methods ID | Parameter migration |
| --- | --- | --- |
| `Haar` | `preprocessing.wavelets.haar` | Drop copy. Methods returns approximation followed by detail coefficients. The former resampled detail-only output is gone. |

### Breaking changes to sampling

Use the generated ResampleTransformer in n4m.roles for interpolation on a normalized grid.

| Removed SDK class | Methods ID | Parameter migration |
| --- | --- | --- |
| `ResampleTransformer` | `preprocessing.resampling.resample_transformer` | Pass num_samples explicitly. Use -1 for the former None (identity). |

### Breaking changes to signal

Import generated classes from n4m.roles. Replace inverse_transform with the reverse role.

| Removed SDK class | Methods ID | Parameter migration |
| --- | --- | --- |
| `ReflectanceToAbsorbance` | `preprocessing.signal_conversion.to_absorbance` | Replace percent with is_percent and min_value with epsilon (default now 1e-10 instead of 1e-8). Drop copy and use fit_transform instead of reflectance_to_absorbance. |
| `FromAbsorbance` | `preprocessing.signal_conversion.from_absorbance` | Set is_percent for percentage targets in place of target_type. Both R and T use the same exponential. |
| `PercentToFraction` | `preprocessing.signal_conversion.percent_to_fraction` | Keep the named parameters. |
| `FractionToPercent` | `preprocessing.signal_conversion.fraction_to_percent` | Keep the named parameters. |
| `KubelkaMunk` | `preprocessing.signal_conversion.kubelka_munk` | Set is_percent for percentage reflectance instead of source_type. Keep epsilon. Use the native clipping convention near pure white. Use preprocessing.signal_conversion.from_kubelka_munk for the inverse. |
| `SignalTypeConverter` | `preprocessing.signal_conversion.{to_absorbance,from_absorbance,kubelka_munk,percent_to_fraction,fraction_to_percent}` | Choose the corresponding role from source_type and target_type, omit identical units. Pass epsilon for log or Kubelka–Munk and is_percent for percent R/T. |

### Breaking changes to AOM preprocessing

AOM fits each branch on its own training rows with Core `N4mRolePipeline`. The former FastAOM bases are also removed from the public aom_fast module. Use build_base_bank to configure these branches. Refit all saved AOM branches.

| Removed AOM class | Methods ID | Parameter migration |
| --- | --- | --- |
| `StandardNormalVariate`, `SNVBase` | `preprocessing.scatter.snv` | No arguments. |
| `MultiplicativeScatterCorrection`, `MSCBase` | `preprocessing.scatter.msc` | No arguments. |
| `OrthogonalSignalCorrection`, `OSCBase` | `preprocessing.orthogonalization.osc` | Keep n_components (2 by default in AOM). Methods scales inputs and restores the fitted mean after sequential orthogonal deflation. |
| `SNVOSCBase` | `preprocessing.scatter.snv` then `preprocessing.orthogonalization.osc` | Pass n_components to OSC. |
| `ASLSBaseline`, `ASLSBase` | `preprocessing.baselines.asls` | Keep lam, p, max_iter and tol. FastAOM retains its grid and 20 iterations. |
| `LocalSNV` | `preprocessing.scatter.piecewise_snv` | Rename window to window_size (51). This branch uses disjoint windows. |

### Methods 1.9 migration for augmentation

Use generated roles in sample_augmentation. Map random_state to seed and retain variation_scope where declared. Supply physical wavelengths as axis.

| Removed SDK class | Methods ID | Parameter migration |
| --- | --- | --- |
| `GaussianAdditiveNoise` | `augmentation.noise.gaussian_noise` | Keep sigma. Map old smoothing_kernel_width ≤1 to zero. For larger widths pass the old value divided by six as Gaussian sigma in channels. |
| `MultiplicativeNoise` | `augmentation.noise.multiplicative_noise` | Set sigma_gain=0.05 for the previous default. Keep per_wavelength. |
| `SpikeNoise` | `augmentation.noise.spike_noise` | Split n_spikes_range and amplitude_range into min/max pairs. Batch scope now shares draws. |
| `HeteroscedasticNoiseAugmenter` | `augmentation.noise.hetero_noise` | Keep noise_base. Set noise_signal_dep=0.005 for the previous default. |
| `PathLengthAugmenter` | `augmentation.drift.path_length` | Keep path_length_std. Set min_path_length=0.5 for the previous floor. |
| `LinearBaselineDrift` | `augmentation.drift.linear_drift` | Split offset_range and slope_range into offset_min/max and slope_min/max. Use the physical axis in nm. |
| `PolynomialBaselineDrift` | `augmentation.drift.poly_drift` | Pass degree + 1 pairs as coeff_min and coeff_max. Pass wavelengths as axis. |
| `BatchEffectAugmenter` | `augmentation.scattering.batch_effect` | Set offset_std, slope_std, gain_std explicitly (formerly 0.02, 0.01, 0.03). Supply axis. |
| `Spline_X_Perturbations` | `augmentation.splines.spline_x_perturbations` | Keep spline_degree and perturbation_density. Split perturbation_range into min/max, formerly ±10. |
| `TemperatureAugmenter` | `augmentation.environmental.temperature` | Use temperature_delta (formerly 5) or use_temp_range with temp_low/high. Compute deltas relative to the reference in the host. |
| `ScatterSimulationMSC` | `augmentation.scattering.scatter_sim_msc` | Split a_range and b_range into a_low/high and b_low/high. For global_mean use GroupMeans on training rows only and pass the means row as reference. Omit for self. |
| `BandPerturbation` | `augmentation.spectral.band_perturb` | Keep n_bands and split the ranges into bw_lo/hi, gain_lo/hi, offset_lo/hi. Batch scope now shares draws. |
| `Random_X_Operation` | `augmentation.random.random_x_op` | Set op_kind to multiply, add or subtract and pass operator_range_min/max. Custom callables belong to the host. |

### Methods 1.9 migration for splitters

Use generated roles. Keep test_size for holdouts. Pass pca_components=0 for raw spectra or an integer for exact centered PCA. Replace random_state with seed on stochastic roles only. Use metric=euclidean, manhattan or cosine. SPXY and Kennard–Stone use deterministic projections. The abstract CustomSplitter and its internal AOM copy _CustomSplitter had no numerical method. Implement a host splitter with sklearn.model_selection.BaseCrossValidator when no native split applies.

| Removed SDK class | Methods ID | Parameter migration |
| --- | --- | --- |
| `KMeansSplitter` | `splitters.kmeans` | Use seed, metric and pca_components. Native Lloyd initialization and representative selection can change membership. Only occupied clusters yield representatives (one for a constant matrix). |
| `BinnedStratifiedGroupKFold` | `splitters.binned_strat_group_kfold` | Pass groups, n_bins, strategy, shuffle and seed. Use n_bins=10, strategy="quantile", shuffle=False for the former defaults. Methods stratifies by the first target of each group and assigns groups round-robin across strata. Membership differs from sklearn. |
| `KBinsStratifiedSplitter` | `splitters.kbins_stratified` | Use seed, n_bins, strategy. Stratification uses ordinal IDs for every encoding. |
| `KennardStoneSplitter` | `splitters.kennard_stone` | Keep the named parameters. |
| `SPXYSplitter` | `splitters.spxy` | Keep the named parameters. |
| `SPXYFold` | `splitters.spxy_fold` | Keep n_splits, metric and y_metric. For X-only distances use x_only. |
| `SPXYGFold` | `splitters.spxy_g_fold` | Supply groups. Set test_size for a single holdout. Use SPXYFold without groups. |

### Methods 1.9 migration for spectral transforms

Use generated roles. Drop copy, the functional shortcuts msc, derivate and detrend, and the MSC, EMSC and RNV aliases. Keep PyBaselineCorrection for open-ended third-party profiles. The internal _BaselineMethodAlias class is removed along with the closed preset wrappers.

| Removed SDK class | Methods ID | Parameter migration |
| --- | --- | --- |
| `MultiplicativeScatterCorrection` | `preprocessing.scatter.msc` | Drop inert scale and scaled, including msc. A zero regression slope now raises a numerical error. R03 standardizes each training fold to avoid producing an all-zero spectrum during min-max scaling. |
| `RobustStandardNormalVariate` | `preprocessing.scatter.robust_snv` | Use k. Transpose for explicit batch statistics on axis 0. |
| `Derivate` | `preprocessing.derivatives.derivate` | Keep order and delta. Forward differences reduce width by order, replacing repeated gradient. For axis 0 transpose and realign IDs. |
| `Detrend` | `preprocessing.baselines.detrend` | Pass bp as an array of interior indices. |
| `OSC` | `preprocessing.orthogonalization.osc` | Keep n_components and scale. Remove the misleading dosc label. Later deflations may differ. |
| `EPO` | `preprocessing.orthogonalization.epo` | Set differences=design and supply external parameters as y. Zero rank is refused. |
| `SNIP` | `preprocessing.baselines.snip` | Use max_half_window, decreasing and smooth_half_window. Smoothed affine ties use the moving mean. |
| `ToAbsorbance` | `preprocessing.signal_conversion.to_absorbance` | Pass is_percent for percentage data, epsilon and clip_negative. Use FromAbsorbance for inverse conversion. |

### Methods 1.9 migration for wavelets and projections

Use generated roles without copy or functional wavelet shortcuts. Available families are haar, db2, db4, sym4 and coif1. Presets explicitly select coif1 and sym4 in place of coif3 and sym5. The denoising example uses db4 in place of db8. Other families require an explicit external profile.

| Removed SDK class | Methods ID | Parameter migration |
| --- | --- | --- |
| `Wavelet`, `wavelet_transform` | `preprocessing.wavelets.wavelet` | wavelet → family. Concatenated approximation and detail replace Fourier-resampled detail. |
| `WaveletFeatures` | `preprocessing.wavelets.wavelet_features` | Use family=db4, mode=symmetric, entropy=histogram, max_level=5 and n_coeffs_per_level=10. |
| `WaveletPCA` | `preprocessing.wavelets.wavelet_pca` | Set per_level=true, family=db4, mode=symmetric, max_level=4, whiten=true and n_components=n_components_per_level. Center bands without feature-wise standardization. |
| `WaveletSVD` | `preprocessing.wavelets.wavelet_svd` | Use the PCA mapping without whiten. Use full available rank and deterministic SVD. |
| `WaveletDenoise` | `preprocessing.wavelets.wavelet_denoise` | Use family and level=5. Keep mode, threshold_mode and noise_estimator. |
| `FlexiblePCA` | `preprocessing.feature_selection.flexible_pca` | Set n_components=.95 for the former default, whiten and svd_solver=full. Component signs can differ. |
| `FlexibleSVD` | `preprocessing.feature_selection.flexible_svd` | Pass n_components=.95 and algorithm=full. Use randomized with integer rank, n_iter and random_state. |
| `FCKStaticTransformer` | `preprocessing.specialized.fck_static` | scales → sigmas, kernel_sizes → kernel_size and additional_kernel_sizes. Keep mode and sigma. Widths are centered independently. Reshape flattened alpha, scale, width blocks in the host. |

### Methods 1.9 migration for targets

Class predictions remain ordinal. The fitted native state records exact fold-local cuts. No invented representatives for unbounded outer bins or single-bin inverses.

| Removed SDK class | Methods ID | Parameter migration |
| --- | --- | --- |
| `IntegerKBinsDiscretizer` | `preprocessing.resampling.kbins_discretizer` | Pass n_bins, strategy=quantile, encode=ordinal and return_centers=True. Use valid class indices into bin_centers sliced by bin_offsets. Store sparse encodings on the host. |
| `RangeDiscretizer` | `preprocessing.resampling.range_discretizer` | For fixed cuts use edges=bins. For an integer count ≥2 use preprocessing.resampling.kbins_discretizer with strategy=uniform, n_bins=bins and return_centers=True. Constant columns collapse. |

### Methods 1.9 migration for signal detection



| Removed SDK class | Methods ID | Parameter migration |
| --- | --- | --- |
| `SignalTypeDetector` | `utilities.signal_type_detector` | Use confidence_threshold, wavelength_unit and include_reason=True. Pass wavelengths as axis. The host detect_signal_type converts the returned enum and reason. Centered data is UNKNOWN with an explanatory reason. The explicit PREPROCESSED declaration remains available. |

### Methods 1.9 migration for ragged series

| Removed SDK class | Methods ID | Parameter migration |
| --- | --- | --- |
| `SequenceSummary` | `utilities.ragged_summary` | Supply roles.RaggedSummary(include_duration=False, include_presence=False) to RaggedSeriesEncoder for IO batches. Use statistic IDs mean=0, std=1, min=2, max=3. Empty selects all. Keep include_length and min_observations, flatten channel_bounds. The host names columns and binds offsets and presence for each selected batch. Native scaled statistics can stay finite when intermediate squaring used to overflow. |

### Methods 1.9 migration for wavelength grids



| Removed SDK class | Methods ID | Parameter migration |
| --- | --- | --- |
| `CropTransformer` | `preprocessing.resampling.crop` | Pass start and end explicitly. Use end=-1 for the open end. Normalize negative indices against the known feature width before dispatch. |
| `Resampler` | `preprocessing.resampling.resampler` | Use axis at fit and target_wavelengths or tgt_min, tgt_step, tgt_n. Pass ascending targets (reverse descending ranges and their output columns in the host). Map crop_range to use_crop, crop_min and crop_max, slinear to linear. Declare axis_unit in the input grid unit. Request bounds_error for strict bounds. Read axis from fit_result_. Preserve full precision in chained grids instead of rounding intermediate headers to two decimals. |

### Methods 1.9 migration for selectors

Use the native single-chain CARS and Monte Carlo UVE algorithms. Sampling and ranking can change the support. Use get_support(indices=True) for transformed column order.

| Removed SDK class | Methods ID | Parameter migration |
| --- | --- | --- |
| `CARS` | `selection.cars` | n_sampling_runs→n_runs, cv_folds→n_folds, subset_ratio→fit_samples_ratio, random_state→seed. Set end ratio 0.1 and fit fraction 0.8 explicitly. |
| `MCUVE` | `selection.uve` | Use resampling="monte_carlo", n_iterations→n_runs, subset_ratio→ratio, random_state→noise_seed. Drop n_noise_variables. Monte Carlo UVE generates one artificial variable per input column and compares coefficient stability with this noise distribution. Use threshold_percentile or stability_threshold and set min_features for the next operation. |

### Methods 1.9 migration for filters

Pass a role directly or use NativeRoleFilter for host reason and tag metadata. Exact PCA and native isolation forest, robust covariance and LOF can change flagged samples. XOutlierFilter does not export N4ME. Use it for training masks, not for branch rules that must classify new rows after reload.

| Removed SDK class | Methods ID | Parameter migration |
| --- | --- | --- |
| `HighLeverageFilter` | `filters.high_leverage` | Preserve hat/PCA parameters. Exact PCA removes random_state. Read leverages and threshold from fit_result_. |
| `XOutlierFilter` | `filters.x_outlier` | random_state→seed, support_fraction→mcd_support_fraction. Use diagnostics=True for scores, threshold and robust support. |

### Methods 1.9 migration for models

Use generated n4m.roles classes with keyword parameters. These are native CPU profiles. Backend requests for accelerated third-party implementations belong to external reference runs. OKLMPLS and FCKPLS retain their independent research definitions.

| Removed SDK class | Methods ID | Parameter migration |
| --- | --- | --- |
| `SIMPLS` | `models.pls.pls_regression` | solver=simpls. Pass center_x, center_y, scale_x and scale_y explicitly. |
| `OPLS` | `models.pls.opls` | n_components is total rank, including pls_components. Use scale_x and scale_y. Scale once before deflation. The former sklearn second stage scaled the corrected matrix again. Multiresponse uses the leading covariance direction. |
| `KernelPLS` | `models.pls.kernel` | Set scale_y=True, gram_centering=double for centering and gamma=0 for auto. |
| `MBPLS` | `models.multiblock.mb_pls` | Pass blocks as widths in input order, standardize=True for training X and Y. Use NIPALS tol and max_iter. Drop max_tol and the first-target block averaging rule. |
| `LWPLS` | `models.local.lw_pls` | mode=weighted, explicit n_neighbors and lambda_in_similarity. Zero uses half the neighborhood size with a floor of one. For the former scale=True, prepend StandardScaler fitted only on training X. |
| `RobustPLS` | `models.regularized.robust_pls` | Set weighting=huber or tukey, c→huber_k for Huber, max_iter→max_irls_iter, tol and scale_x/scale_y. Native default weighting is PRM. |
| `SparsePLS` | `models.pls.pls_regression` | solver=nipals, alpha→sparse_alpha, scale→scale_x/scale_y, squared tolerance→tol. Sample SD, soft-threshold both updates, no diagonal perturbation. |
| `IKPLS` | `models.pls.pls_regression` | solver=kernel_algorithm and kernel_variant=ikpls1 or ikpls2. For the separate accelerated reference, use ikpls.jax.PLS(algorithm=1 or 2) with explicit center_X, center_Y, scale_X and scale_Y. |
| `DiPLS` | `models.pls.dynamic_pls` | Use lags, tol and max_iter. Supply chronological X_target to the procedure. Align by row_indices, dropping the lag prefix. No future-derived backfill or fitted state. |
| `RecursivePLS` | `models.specialized.exponential_pls` | Set forgetting_factor (previously 0.99), scale_x and scale_y. Exponential row weights and population variances, fresh fit only. |
| `PLSDA` | `models.classification.pls_da` | Pass n_components by name and class labels. Indicator argmax, no clipped probabilities. |
| `OPLSDA` | `models.classification.opls_da` | Total n_components includes pls_components. Indicator argmax, no clipped probabilities. |
| `KOPLS` | `models.pls.kopls` | n_ortho_components→n_orthogonal, scale→scale_y. Centered dual deflation changes predictions when orthogonal directions are removed. Export requires training-row consent. |
| `KPLS` | `models.pls.kernel` | Use KernelPLS parameters, including scale_y=True. |
| `NLPLS` | `models.pls.kernel` | Use KernelPLS parameters, including scale_y=True. |
| `IntervalPLS` | `selection.interval_select` | Use forward_stepwise, interval_width, interval_step, max_steps=1 for single and an inner fold_ids operand. For backward use selection.bipls with procedure=simpls_stepwise. Refit centered unscaled SIMPLS on the selected union. Custom scorers are outside this profile. |

The optional JAX regression references live in tests/unit/operators/models/test_pls_accelerated_reference.py. Methods does not select a JAX backend. For calibrated probabilities, fit a distinct classifier or calibrator on training-only out-of-fold predictions.

### Methods 1.9 migration for AOM bases

The research branch bank binds fixed recipes to Core separately in each fold.

| Removed SDK class | Methods ID | Parameter migration |
| --- | --- | --- |
| `AbsorbanceBase` | `preprocessing.signal_conversion.to_absorbance` | eps→epsilon. An enabled base converts reflectance fractions without the old extrema-based identity switch. Disable it for other inputs. |
| `WhittakerBaseLine` | `preprocessing.baselines.asls` | Keep lam and set max_iter=0 for one symmetric second-difference solve. |
| `ExtendedMSC` | `preprocessing.scatter.emsc` for full-rank inputs | Keep degree (1 or 2 in the ridge branches). Drop scale and copy. Ridge branches use Core with the same degree and a fold-local training reference. |
| `EMSCBase` | `preprocessing.scatter.emsc` | Use degree=2 and the training reference. No replacement of tiny slopes by one. |

### Methods 1.9 migration for sample masks

A target-dependent filter or tag cannot route held-out rows between different preprocessing chains. The former SNV/MSC branch requires the unknown target during inference and is refused. Use a common chain or a routing key available at prediction. When a training-only exclusion has no exportable Methods state, its audit record contains the recipe, training IDs and decisions.

Use NativeRoleFilter(role, tag_name=..., reason=...) to name metadata. The default name is the role class name. Ordered filter lists keep the host composition and chart policy. For raw missing-value checks, use a retention recipe or an ordered list such as `{"exclude": [roles.YOutlierFilter()]}`. A graph with masked targets still excludes unobserved values from downstream fitting without judging them as outliers.

| Removed SDK class | Methods ID | Parameter migration |
| --- | --- | --- |
| `YOutlierFilter` | `filters.y_outlier` | Keep method, threshold and percentiles. Use diagnostics=True for lower_bound, upper_bound, center and scale. The retention recipe excludes missing targets. |
| `SpectralQualityFilter` | `filters.spectral_quality` | Keep named thresholds and check_inf. Enable diagnostics for checks and conditions. The retention recipe sees NaN and infinite input directly. |

### Changed

- Fresh SAPS, mixed-effects, WVC and continuum regression results may
  change with the final Methods 1.7 candidate. WVC centers the response.
  Supply the new HDBSCAN, ECR, diPLS, icoshift and airPLS options through
  the catalog step's `params` or the procedure's `params`.
- Public operations and sessions reject `legacy`, `dual` and fallback requests,
  including ambient engine settings. Remove those settings and use a supported
  native or DAG profile. Mixed pipelines share one DAG schedule. Their Python
  controllers and fitted host objects still require Python.
- Pass IO packages and catalog recipes to `run` or `session`. Use a `stack`
  recipe for nested OOF stacking and `nirs4all.api.catalog.analyze_numerical`
  for structured procedures. Trained V3 and V5 SPA recipes accept the active
  Methods preset. V4 selectors can carry `n_components` in `method_params`.
  Replay uses the fitted column indices. Retraining fits a new selector.

- In `nirs4all.fit_native_pipeline`, replace the removed keyword
  `methods_hpo_operation=` with `native_hpo_operation=`.
- Load native training, multimodal controllers and replay through
  `nirs4all_core.methods`. The public `native_methods_hpo_resume_state`
  property reads `native_hpo_resume_state`. Fold evidence uses
  `native_fold_hpo_state`, campaigns use `native_hpo_operation`, and study
  metadata uses `backend_abi`. Parallel profiles declare `build` and
  `sequential_cpu_v1`. Recreate studies that use retired keys or earlier
  parallel checkpoints.

- Adopt Methods 1.7 (ABI 2.29), DAG-ML 0.10, DAG-ML Data 0.3, Core 0.8,
  IO 0.5 and Formats 0.4.
- Portable GroupSparsePLS, ContinuumRegression and SPA recipes use the
  Methods 1.7 parameter contracts. The Python controllers resolve declared
  Methods fit inputs from the dataset and active fit rows.

## [1.6.1] — 2026-11-20

### Fixed

- Apply generated automatic-transfer preprocessing recommendations from their
  canonical transformer recipes, preserving constructor parameters and order
  instead of treating display names as aliases. Keep parameter-distinct
  candidates separate in saved fitted states and replay without selection or fit.
- Preserve the controller-owned `preprocessing_spec` search through outer
  pipeline generation and DAG host lowering. Candidate exceptions and non-finite
  scores still fail closed; incomplete searches cannot produce a predictor.
- Keep the existing display recommendation for analysis-only runs. Executable
  single recipes use the existing list form so older readers refuse unsupported
  recipes instead of silently skipping preprocessing.
- Apply selected augmented preprocessing candidates as replacing feature unions;
  this closes previously unresolvable stage-3 recommendations, without adding
  raw-input features to the selected candidate's declared representation.
  Preserve independent branch inputs even for in-place transformers; keep their
  original parameters, branch names and feature names through JSON and replay.

## [1.6.0] — 2026-11-19

### Changed

- Adopt the Methods 1.5 series (ABI 2.24) and matching `pls4all` distribution
  across base/native requirements, installed-package checks and Docker inputs.
  This explicit native-cohort transition carries the owner's corrected weak
  Preflight PCA scores, its previously released autoscaling correction and
  exact zero endpoints for odd Savitzky-Golay derivatives in mirror mode.
  Existing Methods-backed numerical outputs can consequently change; wide
  Preflight PCA requests also account for projection work at admission.
- Qualify the native aggregate with DAG-ML 0.5.0 and Core 0.6.0. The supported
  dependency ranges remain limited to one tested minor series.
- Automatic transfer preprocessing selection fails on every unexpected candidate
  exception or non-finite score, including supervised validation. Results retain
  every candidate outcome; declared pre-computation applicability exclusions are
  explicit. Recommendations and archived run metadata preserve these records,
  and incomplete searches cannot produce automatic pipelines.
- Require Methods/pls4all 1.5.1, whose Python binding fixes concurrent first
  imports of transform modules without changing numerical kernels or ABI.
  Preserve serialized preprocessing constructor parameters before selection;
  unresolved generator combinations and recommendation application failures
  refuse explicitly, including with generic continuation or refit policies.

### Fixed

- Fit and evaluate concatenated transforms with at least float64 working
  precision before the existing feature-storage conversion. This prevents
  float32 PCA/SVD batch-size and serialized-array-layout rounding from changing
  saved PLS/META predictions when held-out samples are replayed separately;
  constructor parameters and data partitions retain their declared contracts.
- Capture complete sequential MetaModel CV and standalone FINAL raw-input
  dependencies with exact fitted fold identities, declared TEST aggregation,
  probabilities and sample IDs. Probability TEST reconstruction now uses the
  declared probability features instead of a precomputed hard-label average.
  Incomplete branch/merge CV bundles continue to refuse explicitly.
- Refuse incomplete cross-validation meta-model bundles before export or prediction.
  Supported final stacking refits now capture their complete Python-host raw-input
  dependency graph: fitted feature paths and inverse target scaling, original
  columns, named branches, ordered models and validation-selected models/weights.
  Persist and reload this closure without fitting or accessing the source workspace;
  associate every prediction with its exact fitted model chain. These trusted
  Python-host bundles do not imply native or Web portability; captured closures
  export as `.n4a`, with unsupported standalone Python-script export refused.
- Keep binary positive-class and multiclass probability columns through declared
  global/per-branch merges and MetaModel final refits. Capture the final
  classifier's probabilities, numeric classes and original target vocabulary;
  detect its task from training predictions during final refit, preserving the
  existing validation-only detection during cross-validation.

## [1.5.0] — 2026-11-19

### Changed

- Automatic captured-predictor SHAP uses exact raw-input affine attributions for
  certified linear chains and seeded permutation SHAP for other predictors.
  Preprocessing and inverse target scaling remain inside the explained predictor.
- Playground previews exclude incomplete or nonfinite spectra before operators
  and PCA, preserving sample, target, metadata and partition alignment. The source
  dataset is unchanged and exclusions are reported.

### Fixed

- Explicit tree SHAP can reuse unchanged scalar tree predictors; incompatible
  preprocessing or explainer requests fail with actionable errors.
- Pin Methods and PLS dependencies to the tested 1.3 series (minimum 1.3.19),
  preventing a clean install from selecting an incompatible 1.4 ABI.
- LogTransform accepts natural-log and numeric string bases consistently.
- Native Methods operators are resolved by their manifest token rather than their
  display label, retaining strict identity checks for ordinary Python operators.

## [1.4.21] — 2026-11-19

### Changed

- The Studio Playground callable (`studio_playground_job_v1`) keeps the last
  loaded dataset in its warm host process. An identical dataset request (same
  config, load limits and input byte budget) whose input files still have the
  same path, size, modification time and inode reuses it instead of re-reading
  the files; any change reloads. Scientific steps work on copies extracted from
  the dataset, so results equal those of a fresh load.

### Added

- Playground `execute` accepts `options.omit_unchanged_processed_spectra`. When
  it is `true` and the processed spectra are bitwise identical to the original
  spectra (no step changed them), the result omits `processed.spectra` and
  carries `processed_is_original: true`, so the matrix is encoded and sent once.
  Without the option the response is unchanged.

## [1.4.20] — 2026-11-18

### Fixed

- Studio scientific jobs refuse a workspace this Python process cannot write to
  before any fit starts, with a typed `workspace_not_writable` error naming the
  interpreter to allow. On Windows, Controlled Folder Access or endpoint security
  could let the host create the results directory yet deny `score_set.json`, so
  the run failed only after every cross-validation fit and refit had completed.
- `explain_general(..., explainer_type="linear")` (the Studio SHAP tab's
  "Linear (PLS, Ridge)" explainer) computes exact interventional linear SHAP for
  a captured linear chain (preprocessing + model + target inverse) instead of
  silently falling back to the sampled, very slow `KernelExplainer`. The chain's
  raw-input affine form is identified from batched predictions, verified against
  the predictor on the background and explained rows (relative tolerance 1e-6),
  and the background subsample is drawn with seed 0 without replacement, so
  values, base value and reference are reproducible (`background_selection:
  seeded_without_replacement`). A nonlinear chain (for example SNV, a nonlinear
  model or class probabilities) is refused with an explicit error pointing to
  `auto` or `kernel`.

### Changed

- The exact install cohorts (`docker/native-constraints.txt`, the release image
  check, the installed-example runtime and the installed-package smokes) use
  `nirs4all-methods`/`pls4all` 1.3.19 and DAG-ML 0.4.4, which no longer speak of
  "preflight" in user-facing messages. Declared ranges are unchanged.

## [1.4.19] — 2026-11-18

### Changed

- The SDK depends on the other nirs4all repositories at minor granularity
  (`dag-ml>=0.4,<0.5`, `dag-ml-data>=0.2,<0.3`, `nirs4all-io>=0.3,<0.4`,
  `nirs4all-core>=0.5,<0.6`, `nirs4all-methods`/`pls4all>=1.3,<2`), following the
  ecosystem version-constraint contract. Exact versions stay in the install
  cohorts: `docker/native-constraints.txt`, the release image check, the
  installed-example runtime and the installed-package smokes now use `dag-ml`
  0.4.3, `nirs4all-io` 0.3.6 and `nirs4all-core` 0.5.1.
  DAG-ML 0.4.3, and Core 0.5.1 whose native package writer is built on it, accept
  the `ddof` parameter that Methods >= 1.3.15 records in `standard_scale`
  classifier states. With DAG-ML <= 0.4.2 or Core <= 0.5.0 the portable export
  of a multimodal classifier that scales a source is refused, so install
  DAG-ML 0.4.3 and Core 0.5.1 or later.
- The Studio Playground callable (`nirs4all.api.library_playground.studio_playground_job_v1`)
  no longer imposes content-size ceilings. `MAX_PLAYGROUND_REQUEST_BYTES` (8 MiB)
  and `MAX_PLAYGROUND_RESPONSE_BYTES` (32 MiB) and their `request_too_large` and
  `response_too_large` refusals are removed: request and response byte budgets
  belong to the host transport. The closed request contract, nesting depth, finite
  JSON values, identifier bounds and operator authorization are still checked.
  The fixed limit of 50 Playground steps is removed as well; a host may still bound
  the step count with `options.max_steps`.
- `read_model_catalogue(workspace_path, max_models=None)` reads every chain by
  default. `max_models` is an optional host bound (any positive integer) and a
  catalogue larger than the bound is still refused, never truncated; the fixed
  10,000-model ceiling is removed.
- Hosted CI runs `pytest` again: the `tests` job of `CI.yaml` runs every suite
  except `tests/integration/{parity,api,pipeline}` and `tests/e2e` on each push
  and pull request, and `tests-full.yml` runs the whole of `tests/` nightly, on
  demand and when it changes, in three shards with the `dag-ml-cli` of the
  installed DAG-ML release and an installed-wheel interpreter.

### Fixed

- `ResidualModel` on the legacy engine no longer fails at random with
  `Processing 'residual__<base>_<hex>' already exists` when it runs more than once
  on a dataset (branches, variants). The residual target was named after 16 bits
  of an object address, which CPython reuses; it is now numbered per dataset.
- `SpectroDataset.content_hash()` and `nirs4all.utils.hashing.compute_data_hash`
  always return the SHA-256 digest (64 hex characters) of the feature bytes. They
  used the 128-bit `xxhash` digest (32 hex characters) whenever the undeclared
  optional `xxhash` package happened to be importable, so the dataset identity
  persisted in workspace runs, bundle fingerprints and Studio provenance depended
  on the environment, and `validate_studio_provenance` refused every Studio run
  in such an environment. Identities recorded by an environment that had `xxhash`
  (32 characters) are not converted or matched: the same data now has its SHA-256
  identity there, as it always had in a plain installation.

- Component serialization no longer reads user-chosen mapping keys as fields of
  a step envelope. Branch names in a named `branch` mapping, the per-branch
  `steps` and `values` keys of a separation branch (source names, partition
  values, group names) and tag names in a named `tag` mapping are names, whatever
  they spell. A source, branch, partition or tag named `name`, `description`,
  `metadata`, `_metadata_`, `_tags_`, `class`, `function` or `instance`
  previously had its steps restored as inert strings and dictionaries instead of
  components, so a serialized pipeline using it was refused by `engine="dag-ml"`
  (`run/unsupported_shape`, for example a `by_source` stack over a source named
  `metadata`) while the same live objects trained. Under names spelling an
  argument field (`params`, `args`, `*_params`) the descriptive fields of the
  nested steps were resolved as references. Only pipelines using such a name
  change: their bodies now deserialize like under any other name, and string
  references under them are canonicalized on serialization, which changes the
  identity hash of those pipelines when they are declared as non-canonical
  strings. Descriptive fields of step and component envelopes, `_`-prefixed keys
  of a duplication mapping and generator annotations remain literal.

- Repair the test suite, which no hosted workflow had run since 2026-10-08: tests
  read host bundles and native packages through the Core V1 container, the
  `RunResult` store double honours `fold_id`, the Methods binding identity table
  records 1.3.18, the SNV/Savitzky-Golay oracles evaluate in float64 like Methods,
  non-finite training controls are expected to round-trip, and the frozen
  `retrain`/`load_calibrated_result` signatures follow the current API. Schema
  validation of runtime envelopes skips with a stated reason when the sibling
  `dag-ml` ScoreSet/SelectionDecision schemas are not checked out, instead of
  failing on an unresolvable reference.

## [1.4.16] – [1.4.18] — 2026-11-09 to 2026-11-16

### Changed

- SDK 1.4.18 requires `nirs4all-methods` and `pls4all` 1.3.18 (explainability ABI
  2.23.0) so the optional `explainer_backend="methods"` works from a plain install.
  Its installed-package smokes assert that ABI. The 1.4.17 tag was not published to
  PyPI because its release smoke still asserted ABI 2.22.

### Added

- `nirs4all.explain(..., explainer_backend="methods")` computes attributions with
  the nirs4all-methods `n4m.explain` kernels on the general lane: grouped
  permutation, exact, kernel (experimental), LIME (experimental) and occlusion
  over the complete captured predictor, plus exact linear SHAP and
  path-dependent TreeSHAP (scikit-learn trees/forests/gradient boosting,
  XGBoost and LightGBM regressors, scikit-learn forest class probabilities)
  through verified model exports. New options: `baseline`, `group_width`,
  `group_ranges`, `n_permutations`, `n_coalitions`, `seed` and
  `attribution_space` (`raw_input` or `transformed_features`). It requires a
  nirs4all-methods release with the explain ABI 2.23 and refuses otherwise; the
  default `shap` backend is unchanged and the legacy lane refuses the new backend.
- `ExplainResult.explanation` and `ExplainResult.to_explanation_v1()` expose the
  `nirs4all.explanation.v1` envelope for both general-lane backends (engine,
  exactness, attribution space, output space, recorded axis, groups and
  explained-row source indices); it is also written as `explanation_v1.json`.
  General explain now validates `sample_indices` as in-range row indices.
- `SpectroDataset.header_unit_recorded(src)` distinguishes a declared header unit
  from the implicit `cm-1` default (`header_unit()` is unchanged); explanation
  axes use a physical unit only when it was declared.
- `ShapAnalyzer.plot_spectral_importance` accepts optional `axis_values` and
  `axis_label`, and the binned waterfall/beeswarm plots accept `feature_labels`;
  the general explain lane passes its recorded axis to them.
- `nirs4all.retrain(...)` retrains a canonical Core `.n4a` container (path or
  `CanonicalN4aRunResult`) on a new IO record with `engine="native"`. Core's
  `retrain_n4a_native` reads the stored recipe and source and runs fresh
  cross-validation, selection and refit; the result is a new
  `CanonicalN4aRunResult` carrying the owner's selected OOF score and the new sealed
  bytes. Only `methods_library_path` is accepted as an option; sessions, transfer,
  fine-tune, `new_model` and `epochs` are refused. The shared real-Core gate passed for the tested native profile.

### Changed

- Retire historical local-machine proof as a mandatory PyPI/GHCR/recovery
  prerequisite, including the report-overlay input. Preserve historical policy,
  receipts, verifier and the frozen 1.4.15 evidence. Current release decisions
  cite separately scoped accepted science; hosted builds/smokes do not reprove
  Windows science or performance. Immutable tag/source, installed-package,
  reproducible-wheel, artifact and authentication guards remain. Final source
  and public owner pins must precede actual wheel qualification; only measured
  artifact metadata may follow in a manifest-only commit outside the wheel.

- Store SDK Python-host bundles in the Core V1 `.n4a` container, preserving
  complete recipes, model artifacts, sidecars and conformal results. Readers
  share the verified open source through prediction and loaded Sessions. There
  is no intrinsic content-size cap; Core accepts an optional host memory budget.

### Removed

- Remove the old SDK ZIP-bundle reader and the bundle export `compress` option.
  Old SDK ZIP bundles must be re-exported using the current container format;
  runtime loading does not invoke a compatibility shim or conversion.
- Remove `NAFillMethod.MEAN` and `NAFillMethod.MEDIAN`. `na_fill_config` methods
  `"mean"`/`"median"` are now refused with a `ValueError` (also by `NAFillConfig(...)`
  and for NA-free data or an inactive `na_policy`): loading computed them over the
  whole file before train/test partitions and CV folds existed, leaking statistics
  across scopes. Use `"value"`, `"forward_fill"`, `"backward_fill"`, `na_policy="remove_sample"`,
  or keep NaN (`"ignore"`) for a fit-scoped pipeline step.

### Fixed

- General-lane SHAP waterfalls use disjoint, summed bins so they end exactly at
  the explained prediction (overlapping default bins counted contributions
  twice); explicit overlapping or averaged waterfall bins are refused.

- Restore automatic DAG-host prediction dispatch, supported non-container
  Python retrain sources, and training-spec retrain from a loaded Session while
  preserving explicit native refusals and reusing the held Core source.
- Rank the deployment example's exports using validation CV rather than held-out
  test scores.

- Preserve descriptive pipeline strings during component serialization and
  deserialization instead of importing dotted labels or constructing their
  referenced classes. Nested constructor arguments retain executable reference
  handling, including argument dictionaries named `name`. Literal containers
  remain copied and normalized; live objects still serialize their constructor
  arguments normally. Public component helpers treat bare mappings as pipeline
  input. The hash algorithm and inclusion policy are unchanged, but corrected
  labels that previously canonicalized to another reference, and parameter-keyed
  choice dictionaries containing those labels, can change identity; previously
  failing labels can acquire identities. No historical hashes, templates or
  lineage records are rewritten. This does not add root-wrapper support, relax
  Repository guards, or complete SDK optional-dependency preflight alignment or
  Studio/frontend migration. Dotted-label authorization false refusals remain
  unresolved.

## [1.4.15] — 2026-11-03

### Changed

- Keep samples whose selected target is missing. Loading keeps them under every
  target NA policy except `abort` (refuse) and `remove_sample` (drop the row),
  matching nirs4all-io 0.2.14. A DAG-ML training run excludes them from fitting
  and scoring only: the splitter partitions the target-observed samples, every
  fold set declares the others in DAG-ML's `target_missing_sample_ids`, and no
  CV relation, held-out test cohort or provider target table contains them. A
  sample is target-missing when any of the selected targets is missing, so
  training one target of a sparse multi-target dataset excludes only the
  samples missing that target. The refit model then predicts them through a
  native `inference` cohort, published as a `prediction` row (no targets, no
  scores), one per output for independent per-source models;
  `result.per_dataset[name]["target_missing"]` records the exclusion. Without a
  refit model (`refit=False`) the samples are excluded but not predicted. The
  portable native profile, `run(tuning=...)` and `rep_to_sources`/`rep_to_pp`
  refuse missing targets with an explicit error.
- Require dag-ml 0.3.44, dag-ml-data 0.2.16, nirs4all-io 0.2.14, nirs4all-core
  0.4.7 and nirs4all-methods/pls4all 1.3.13; the qualified native cohort adds
  nirs4all-formats 0.2.14.

### Fixed

- An estimator parameter that the constructor does not accept is now an error
  naming the rejected and the valid parameters. The serializer used to drop it
  and build the estimator with defaults (for example `AOMPLSRegressor` given
  `n_components` trained with `max_components=3`); neural model factories
  likewise dropped unknown builder parameters. Runtime hints the factory injects
  (`input_dim`, `input_shape`, `num_classes`) stay optional. Two example
  pipeline configurations that relied on the fallback are corrected.
- `AOMPLSClassifier`/`POPPLSClassifier` accept a splitter as `cv`, so the
  pipeline folds nirs4all injects drive their inner cross-validation instead of
  failing at fit on an integer-only fold count.
- `PLSDA`/`OPLSDA` `predict_proba` returns valid probabilities (finite,
  non-negative, rows summing to one) whose most probable class is the `predict`
  class, so DAG-ML accepts their classification outputs.
- Non-finite constructor values (e.g. XGBoost `missing=nan`, `SimpleImputer`
  `missing_values=nan`) round-trip through the native pipeline DSL instead of
  producing invalid JSON.

## [1.4.14] — 2026-11-02

### Fixed

- Preserve row-identifier metadata in dataset previews and inspections, and
  expand repetition sweeps over every declared repetition.
- Normalize repetition fusion sweeps before execution so generated variants run
  with valid fusion settings.
- Keep the native NA policy out of registered format loaders, so Excel and other
  registered readers no longer fail on a forwarded nested ``na`` option.
- Report actual DAG operator and cross-validation progress to Studio, with
  progress counters isolated per run.
- Count progress across every model dispatch of a multi-model pipeline so the
  percentage stays monotonic and known, and never let progress bookkeeping or
  telemetry failures interrupt a run.

## [1.4.13] — 2026-10-30

### Fixed

- Import native N4MM v3 PLS models, including embedded preprocessing, while
  preserving legacy v1/v2 support and recipe, dimensions and ownership checks.

## [1.4.10] — 2026-10-16

### Fixed

- Materialize Studio file-backed training datasets through the IO owner, so
  canonical NA policies work during both preview and pipeline execution.
- Require IO 0.2.10 to preserve sample alignment when removing missing rows
  across spectra, targets, metadata and preprocessing variations.


## [1.4.8] — 2026-10-09

### Fixed

- Repair Studio campaign execution, persisted result inspection, dataset
  provenance and editable workspace chain snapshots.
- Preserve string classification targets, categorical headers and valid
  generator parameter sweeps in native execution.
- Correct Studio API types and require the pipeline ID for topology inspection.
- Align release contract tests with the current package and local qualification
  gates, and exclude local code intelligence artifacts from wheel source copies.


## [1.4.6] — 2026-10-07

### Fixed

- Resolve aligned base target rows through one sample filter in DAG execution.
- Refuse inconsistent target row counts before reshaping, preventing excluded,
  augmented or unlabeled rows from silently changing the target width.


## [1.4.5] — 2026-10-07

### Fixed

- Reuse the already materialized dataset for in-process DAG execution, avoiding
  an unused second file load or dataset pickle.
- Preserve identity-checked path reloads and serialized datasets for subprocess
  execution and generated providers.
- Refuse a late switch to CLI execution after native-only dataset preparation,
  before creating inputs or launching a worker.


## [1.4.4] — 2026-10-06

### Fixed

- Reconcile the same refit prediction exposed by global and per-dataset result
  views, so a unique unscored final model remains accessible through `final`
  and `best`.
- Preserve loaded evidence when reopening metadata-only workspace projections,
  while refusing contradictory provenance, sample order or matrix sample axes.
- Keep distinct unscored final predictions ambiguous and preserve scored model
  selection and CV metric accessors.


## [1.4.3] — 2026-10-06

### Fixed

- Hash dataset index state with the row-hash API supported by Polars 1 and 2.
- Reject preprocessing cache operations when index hashing fails, preventing
  reuse after partition, group, branch, tag, row-order or exclusion changes.


## [1.4.2] — 2026-10-06

### Fixed

- Fit legacy tagging filters on base training rows while tagging the selected
  train/test and optional augmented rows with matched target arrays.
- Use stored absolute sample IDs directly in target fold histograms.
- Keep legacy resampler diagnostics to feature dimensions, without exporting
  full training or test matrices as CSV files.
- Reject generator configurations with no variants, including constraint-pruned
  expansions, while retaining non-generator and branch bypass contracts.

### Changed

- Carry forward the 1.4.1 audit repairs and verified public dependency cohort.
- Align release metadata and secondary CI dependency pins with that cohort.


## [1.4.1] — 2026-10-06

### Added

- Expose the local public experiment, native tuning and portable predictor
  helpers through the Python API and results/tuning/workflow CLI commands.
- Record the reviewed October bug audit and reproducible regression witnesses.

### Changed

- Require DAG-ML 0.3.37, DAG-ML Data 0.2.13, IO 0.2.5 and Core 0.4.2;
  retain Methods/pls4all 1.3.2 and ABI 2.17. Declare feature-block and target
  ports explicitly for the stricter DAG planner.
- Reject dataset declarations whose folds, selectors or variation modes would
  otherwise be silently ignored. Preserve explicitly supported parser modes.

### Fixed

- Preserve model selection identity, finite optimization scores, scoring
  direction, refit scopes and stable sample identities across data filtering.
- Fit supervised legacy preprocessing within each CV and tuning split and
  retain fitted preprocessing for workspace and bundle replay.
- Repair dataset/schema alignment, target and metadata selections, source
  dimensions, parsing controls and cache configuration propagation.
- Make workspace transactions, artifact publication and conformal bundle
  replacement preserve existing data when an operation fails.
- Correct scientific preprocessing and PLS/AOM projections, numerical
  references, sklearn estimator contracts and optional neural builders.
- Replay DAG preprocessing in sklearn inference adapters; preserve generator
  syntax and cardinality, logging rotation and read-only workspace inspection.
- Keep visualization populations, stored metric directions, branch statistics
  and transfer diagnostics consistent with their documented contracts.
- Isolate parallel branch artifact and trace coordinators, then collect their
  results deterministically for CV, refit and fitted prediction replay.
- Marshal mixed metadata losslessly at the public Methods boundary while
  preserving captured source schemas and fixed-width mismatch refusals.
- Prepare declared Torch runtimes before framework seeding and preserve
  constructor seed order for cold training and fitted archive replay.
- Refuse unsupported legacy multi-target prediction joins before mutation,
  retaining scalar regression and classification probability contracts.
- Retain final fitted meta-model artifacts through workspace cleanup and
  refuse incomplete stacking exports before replacing existing files.

## [1.4.0] — 2026-10-04

### Added

- Preserve source identities, axes, units and missing-source contracts through
  typed multimodal training, prediction and archives. Partial late fusion
  supports two to four named branches with `zero_with_indicator` and native
  OOF scopes for branch and meta-model fits.
- Train fixed-size named Torch inputs jointly through the Python API, with the
  documented CPU regression, CV/REFIT and trusted Python sidecar replay profile.
  Ragged joint training and portable Torch weights remain outside this profile.
- Search ordered source subsets, preprocessing chains, models and early/late
  fusion alternatives through native structural HPO. Typed regression supports
  isolated parallel random-search workers; classification and Torch retain
  their documented sequential limits.
- Compose global and model-local tuning with distinct train/refit controls and
  persisted native PLS study resumption. Explicit SGD CV-to-refit warm start
  remains limited to its documented dense profile.
- Export fitted RolePipeline/N4ME states through Core archives and replay in a
  fresh process without fitting or recovering the training workspace. Examples
  through U24 exercise the public profiles; synthetic multimodal arrays remain
  test fixtures, not a new public dataset generator.

### Changed

- Require DAG-ML 0.3.34, IO 0.2.4, Core 0.4.1 and Methods/pls4all 1.3.2 for the
  qualified multimodal cohort and Methods ABI 2.17.

### Fixed

- Serialize subprocess protocol frames before writing and flush their capture
  before exposing a response, preventing truncated captures during concurrent
  requests or worker shutdown.

## [1.3.3] — 2026-09-30

### Added

- Preserve fixed model `train_params` and `refit_params` in global multimodal
  N4M tuning, including late-fusion branches and meta-models, isolated parallel
  candidates, checkpoint identity and selected predictor export/replay. Invalid
  controls fail before fitting or opening a study; nested model-local HPO
  remains explicitly unsupported in this profile.

### Fixed

- Check the required DAG-ML generated-view interface and reject older or
  incompatible minor versions in the parity environment gate, replacing
  its obsolete 0.3.30 requirement while preserving requirements-file alignment.

## [1.3.2] — 2026-09-30

### Fixed

- Validate the transition extra's DuckDB/Parquet readers and minimum compatible
  Tools version independently of the current patch release, fixing the stale
  0.0.5 assertion that blocked the unpublished 1.3.1 candidate's CI.
- Correct native model-local HPO documentation for n4m/Optuna pruning, training
  controls, refit, phases and checkpoint recovery, and remove links to retired
  feature branches.

## [1.3.1] — 2026-09-30

### Added

- Bounded complete and partial providers selected by the native scheduler per
  run/fold, with generated-view evidence, isolated parallel HPO workers,
  cancellation, checkpoint continuation and archive replay without regenerating
  data or fitting.
- Public multimodal provider/tuning examples and installed qualifications for
  45 native sampler/pruner compositions, four-source UI and portable replay.
- Typed variable-length temporal sources in multimodal Python training and replay,
  with deterministic synthetic U12 qualification and schema validation.
- A portable-output selection bridge for DAG-ML packages, including multi-output
  role pipelines.

### Changed

- Require DAG-ML 0.3.31 and IO 0.2.1 for the qualified generated-view APIs; the
  optional transition extra requires Tools 0.0.8.

### Fixed

- Refuse new predictions from converted workspaces without a fitted model with
  `converted_workspace_has_no_fitted_model` for either engine.
- Reject unsupported legacy prediction inputs with a clear error instead of
  silently coercing multimodal or ragged source blocks.

---

## [1.3.0] — 2026-09-27

### Added

- `engine="dag-ml"` (and the default engine when it selects the general DAG
  profile) runs pipelines of n4m role steps on DAG-ML's callback-free Methods
  lane: n4m transformers/selectors followed by one n4m regressor or classifier
  model, with any host-resolved splitter or `exclude`, including model
  `_range_`/`_log_range_` parameter sweeps and `refit` top-k. Every node fits
  and predicts inside libn4m through DAG-ML's native estimator controllers;
  scores, OOF/refit predictions, the selected variant and the exported model
  are identical to the host-callback lane. The rule is documented in
  `nirs4all.pipeline.dagml.methods_lane.native_methods_refusal`; every other
  shape keeps the host-callback lane. `N4A_DAGML_NATIVE_METHODS=0` forces the
  callback lane.
- `RunResult.execution_lane` (`"native_methods"`, `"host_callback"` or
  `"mixed"`), with `per_dataset[...]["execution_lane"]`, the refusal reason in
  `per_dataset[...]["execution_lane_reason"]`, and `execution_lane` in the
  workspace run summary.

### Changed

- `nirs4all.pipeline.portable_n4m_roles.PortableN4MRolePipeline` is now
  `nirs4all_core.N4mRolePipeline`, the envelope wrapper over the native Methods
  role pipeline (ABI 2.14); nirs4all no longer carries its own copy of the v8
  logic. A DataFrame fit stores its column names and a prediction with renamed
  or reordered columns is refused (audit F03); an envelope whose recipe
  contradicts its states, or an empty pipeline, is refused on import (F05);
  every target column reaches supervised intermediate steps (F06); exporting a
  state that embeds training rows needs `to_json(..., allow_training_rows=True)`
  (F10). The envelope gains the additive `feature_names` and per-state
  `contains_training_rows`; older envelopes still load. The `estimators`
  attribute is replaced by `pipeline` (the native `n4m.roles.RolePipeline`).
- Requires `nirs4all-core>=0.4.0`, `dag-ml>=0.3.30`, `nirs4all-methods>=1.2.1`
  and `pls4all>=1.2.1` (Methods ABI 2.14).

### Fixed

- `sample_augmentation` keeps an explicit n4m role seed: the step
  `random_state` derives a seed (base + transformer index) only for roles
  without one, and a role without any seed runs the native default 0 (with
  ABI 2.14 an unset seed used to fail). Each call still draws with base + call
  index. The effective base seed of every augmenter is recorded in the
  execution trace (`augmentation_seeds` step metadata) (audit F09).
- `exclude(..., keep_in_oof=True)` on `engine="dag-ml"` fits its filters on each
  fold's train rows only, so validation targets no longer decide which rows a
  fold trains on (re-audit R01). The full-train fit still marks the envelope
  and drives the refit, and the fold set declares
  `train_exclusion: "fold_local"` so DAG-ML trains each fold on its host train
  list. The default mode is unchanged: dataset cleaning before CV, which
  removes the flagged samples from training and validation alike.
- `exclude` and `tag` pass multi-target Y to their filters as `(n, q)` instead
  of flattening it to `n * q` values, and on `engine="dag-ml"` a filter that
  cannot be applied fails the step, as on the legacy engine, instead of
  silently keeping or tagging nothing (re-audit R02). `YOutlierFilter` refuses
  several target columns.

---

## [1.2.1] — 2026-09-27

### Fixed

- Declared `pls4all>=1.1.0,<2` as a dependency: the portable trained n4m
  envelopes import it, and the 1.2.0 release gate failed without it.

### Release note

- Supersedes the 1.2.0 tag, which was not published to PyPI.

---

## [1.2.0] — 2026-09-27 (unpublished tag)

### Added

- Generic n4m roles (`n4m.roles`, Methods ABI 2.13) run in nirs4all
  pipelines: transformers, selectors, regressors, classifiers and splitters as
  they are; sample filters in `exclude` / `tag` / `branch` by filter, and
  augmenters in `sample_augmentation` (one seed per call, dataset wavelengths
  as axis when the method uses one). Default and legacy engines.
- Role tokens `"n4m:<catalog method id>"` / `{"class": "n4m:<id>", "params":
  {...}}` in JSON/YAML pipelines, shared with R and Core/WASM (portability L1).
- `nirs4all.pipeline.portable_n4m_roles.PortableN4MRolePipeline`: trained
  envelope `nirs4all.n4m.trained_pipeline.v8` carrying each fitted step as its
  native N4ME state; Python, R and JS/WASM predict identically from it and
  retrain the same recipe (portability L2).
- Train-only native n4m augmentation replayed in the v7 trained envelope.

### Changed

- Requires `nirs4all-methods>=1.1.0` (ABI 2.13). Portable bagging /
  random-subspace PLS recipes draw with the portable Methods RNG, so their
  fits change once.

---

## [1.1.5] — 2026-09-24

### Fixed

- Made the release gate use the pinned DAG-ML CLI for subprocess parity tests
  and removed orphaned Triton from the CPU-only test environment.
- Kept numerical parity assertions sensitive to real regression while allowing
  the measured float32 Ridge reduction-order variation in wide spectra.

### Release note

- Supersedes the 1.1.4 tag, which was not published to PyPI.

---

## [1.1.4] — 2026-09-24 (unpublished tag)

### Fixed

- Restored legacy pipeline behavior under DAG-ML for augmentation, model
  checkpoints, stacking, residual models, ordered merges, multi-output scores,
  retraining and archive replay, while retaining fold-safe OOF validation.
- Preserved the public `retrain()` signature and current IKPLS, IO, AutoGluon
  and AOM interoperability.

### Changed

- Raised the native dependency floors to DAG-ML 0.3.27, DAG-ML Data 0.2.12
  and nirs4all-core 0.3.31. The complete DAG-ML backend suite and separate
  CUDA, TabPFN and native opt-in gates qualify this release.
- Documented the unsafe legacy MetaModel deep-CV target leakage as an explicit
  exception: DAG-ML refuses that case instead of reproducing its score.

---

## [1.1.3] — 2026-09-22

### Fixed

- Serialized orphaned Parquet cleanup with active workspace mutations so a
  newly opened store cannot delete another process's in-progress write.

---

## [1.1.2] — 2026-09-22

### Fixed

- Preserved fitted native models, partial scientific results, multi-output
  arrays, sparse transformer outputs, and serialized callable/array parameters
  throughout legacy Python execution and replay.
- Routed target arrays to supervised transformers and feature selectors inside
  nested and Cartesian pipelines.
- Applied optimized model parameters to final training and replay artifacts.

---

## [1.1.1] — 2026-09-21

### Fixed

- Routed fitted PyTorch, TensorFlow, JAX, and other registered model artifacts
  through their framework controllers when replaying deprecated legacy Python
  `.n4a` bundles, including refit, CV, single-model, and stacking paths. DAG-ML
  and Core archive replay are unaffected because they do not use `BundleLoader`.
- Rejected zero and negative spectral coordinates before wavelength/wavenumber
  conversion instead of allowing silent divide-by-zero values into pipelines.
- Made DAG-ML archive replay checks tolerate only bounded cross-platform BLAS
  noise, and kept the missing-source multimodal example explicitly DAG-ML-only.

---

## [1.1.0] — 2026-09-21

### Added

- Added first-class multimodal datasets, source masks, partial targets, late
  fusion, late tuning, and resumable host-search checkpoints for DAG execution.
- Added explicit CPU-thread and GPU-device resource contracts across the
  Python API, CLI, DAG envelopes, native tasks, and model backends.
- Added workspace schema upgrades, concurrent import safety, read-only
  inspection, and richer score and replay evidence.

### Changed

- Raised the release floors to `dag-ml>=0.3.26,<0.4`,
  `nirs4all-io>=0.2.0,<0.3`, and `nirs4all-methods>=1.0.20,<2`.
- Routed public AOM-PLS and POP-PLS regressors directly to their maintained
  `nirs4all-methods` implementations and removed the duplicate regressors from
  `nirs4all`.
- Kept DAG-ML as the default execution backend while preserving the explicit
  `legacy` Python backend as the parity and rollback lane.

### Fixed

- Preserved component identities, folds, targets, source masks, resources, and
  tuning evidence across DAG lowering, execution, archive, and replay.
- Made package import, workspace access, artifact identity, and result
  projection deterministic under concurrent and installed-package use.
- Restored GPU selection and device scoping for JAX, PyTorch, and TensorFlow
  without silently falling back to a different execution engine.

---

## [1.0.1] — 2026-09-05

### Added

- Added an audit-only, process-local live Methods execution observation on
  `NativeMethodsRunResult`. Close/detach invalidates that observation; the
  signed outcome and portable package remain the durable evidence, and Core
  Archive V2 export remains available after the live façade is released.
- Added the strict callback-free terminal prediction form with explicit
  prediction arrays and stable sample identities. Its receipt is process-local
  and is never serialized into an Archive V2 package.

### Fixed

- Restored V1 transfer and retraining workflows, including correct public label
  decoding for classifiers without coercing numeric regression predictions.
- Restored leakage-safe per-source stacking replay and flat public inference
  for source-concatenated models.
- Restored the bounded Playground analysis and synthetic-dataset façades used
  by Studio, and aligned the release dependency floor with the corrected
  native V1 stack.
- Closed the installed Playground dataset path on `nirs4all-io>=0.1.18`, and
  qualified the final stack against `dag-ml==0.3.25`,
  `dag-ml-data==0.2.11`, `nirs4all-core==0.3.30`, and
  `nirs4all-methods==1.0.18`.
- Restored validated step-level `train_params` and `refit_params`, including
  Optuna training controls; unknown or specialized controls still fail closed.
- Made final-model and stacking-meta selection depend on aggregate out-of-fold
  CV evidence instead of held-out test targets, so changing `y_test` cannot
  change the selected winner.
- The one remaining explicitly ledgered native coverage refusal is concatenated
  PCA/SVD stacking: it fails closed with a typed migration refusal until those
  transforms can be compiled fold-locally without validation leakage.
- Routed general DAG host archives before strict Core Archive V2 replay without
  weakening Core's portable archive contract.
- Preserved callback-free native Methods inputs through compilation while
  retaining callable validation for host callback execution.

---

## [1.0.0] — 2026-09-04

### Changed

- Promote the package metadata from RC2 to the stable 1.0.0 candidate without
  functional changes.

### Release status

- Metadata preparation only: tagging and artifact, package, container, and
  documentation publication remain on hold pending the required receipts,
  soak, and recorded go/no-go decision.

---

## [1.0.0-rc.2] — 2026-09-03

### Changed

- Advance the product release-candidate metadata without functional changes from RC1.

---

## [1.0.0-rc.1] — 2026-09-03

### ⚙️ Changed

- **`dag-ml` is now the default execution backend.** An unqualified `nirs4all.run()` dispatches
  to the dag-ml backend — the pipeline runs natively (Rust) and returns a `RunResult` of dag-ml's
  native scores. The default public execution profile remains `rollback-capable`: callers can
  still select the temporary Python rollback lane explicitly with `engine="legacy"` or
  `$N4A_ENGINE=legacy`, and fallback remains opt-in through `allow_fallback=True`, until the R4
  legacy-removal decision. Product-owned strict execution rejects legacy, the dual oracle, and
  fallback. This supersedes the interim legacy-default posture recorded at the original ADR-17
  handoff. `predict()` / `explain()` /
  `retrain()` / `Session.run()` use `PipelineRunner` directly and never route through the engine
  selector.
- **In-process dag-ml execution is the default mechanism for `engine="dag-ml"`.** The native PyO3
  path runs without the per-call subprocess import tax. An unset `N4A_DAGML_INPROCESS` means
  in-process; set it to one of `0`/`false`/`off` (case-insensitive) to force the subprocess
  (`dag-ml-cli`) path for debugging/isolation.
- **`dag-ml` and `dag-ml-data` are now hard (core) dependencies**, no longer the optional
  `[dagml]` extra (which has been removed). The native backend ships with every install, so the
  dag-ml engine is selectable out of the box.

### ✨ Added

- **Canonical spectral preprocessing in native Archive V2 training.**
  `engine="native"` now accepts either raw PLS or the exact
  `StandardNormalVariate(ddof=0) -> SavitzkyGolay(deriv=0, mode="interp") ->
  PLSRegression(scale=True)` order after KFold. Raw PLS remains N4MM format 1;
  the embedded preprocessing pipeline is N4MM format 2. Unsupported ordering,
  parameters, or operators fail closed before the legacy runner and never
  trigger a Python preprocessing fallback. Multi-target regression retains
  explicit target names.
- **Public replayed-array conformal calibration surface.**
  `nirs4all.calibrate()` now supports the narrow V1 split-conformal path for
  already replayed calibration predictions and prediction outputs with explicit
  physical sample ids. Dataset loading and automatic predictor replay for
  calibration fitting remain fail-closed with structured missing-gate errors.
- **Grouped replayed-array conformal calibration.**
  `nirs4all.calibrate(..., group_by=...)` now executes grouped split conformal
  when calibration and prediction rows provide matching group evidence.
  `prediction_groups` and `prediction_metadata` route prediction rows to
  retained group quantiles; missing or unseen groups fail closed without global
  fallback. Filesystem stores, workspace `conformal_results` rows,
  conformal-only `.n4a` bundles and model `.n4a` sidecars preserve
  `group_keys`, `group_calibrators`, row-aligned grouped `qhat` vectors and
  strict non-boolean integer grouped `n_samples` summaries, then revalidate them
  on reload.
- **Joint-max multi-target conformal calibration.**
  `nirs4all.calibrate(..., multi_target="joint_max")` now supports
  two-dimensional replayed-array regression outputs. nirs4all retains one
  score per physical sample, `max(abs(y_true - y_pred))` across target columns,
  materializes intervals with the same shape as `y_pred`, and publishes a
  simultaneous target-vector guarantee.
- **Prediction-entry calibration input.**
  `nirs4all.calibrate(calibration_data=result.best, ...)` now accepts nirs4all
  prediction dictionaries that already contain `y_true`, `y_pred`, and explicit
  physical sample ids. Extra result metadata is ignored; missing IDs remain
  fail-closed.
- **Raw replayed-array calibration aliases.**
  `nirs4all.calibrate(calibration_data={...})` now accepts
  `y_pred_calibration` / `calibration_predictions`, `calibration_sample_ids` /
  `physical_sample_ids`, `calibration_groups`, and `calibration_metadata` in the
  replayed-array mapping form. The runtime canonicalizes exactly one alias per
  field and rejects ambiguous alias collisions before calibration.
- **Conformal calibration alias registry entries.**
  The keyword/effect registry now publishes `calibrate.calibration_data.groups`
  and `calibrate.calibration_data.metadata` with their read-only aliases for
  bindings, docs static exports and future Studio forms. It also publishes
  `calibration_sample_ids` as a read-only alias for
  `calibrate.calibration_data.sample_ids`, matching the runtime and docs.
- **Dataset-backed calibration sample-id aliases.**
  Raw dataset-backed `calibration_data={...}` mappings now accept
  `calibration_sample_ids` alongside `sample_ids`, `physical_sample_ids`, and
  `sample_id_column` for explicit calibration cohort identities. Multiple
  explicit sample-id aliases in one dataset-backed mapping are rejected as
  ambiguous before cohort extraction.
- **Dataset-backed calibration group/metadata aliases.**
  Raw dataset-backed `calibration_data={...}` mappings now accept
  `calibration_groups` and `calibration_metadata` alongside canonical `groups`
  and `metadata`, with ambiguous alias pairs rejected before cohort extraction.
- **Uniform robustness noise scenarios.**
  `prediction_noise` and `spectral_noise` robustness scenarios now accept
  `distribution="uniform"` in addition to `normal`. Uniform noise is centered and
  samples from `[-severity, +severity]`; registry/static exports and typed
  `RobustnessScenarioSpec` validation expose the same vocabulary.
- **Explicit `SpectroDataset` calibration cohorts.**
  `nirs4all.calibrate(calibration_data={"dataset": spectro_dataset,
  "selector": {...}, "y_pred": ...}, ...)` now extracts calibration targets,
  physical sample ids, optional groups and metadata from a selected
  `SpectroDataset` cohort while keeping replayed calibration predictions
  explicit. The replayed calibration predictions may also be supplied through
  the top-level `y_pred_calibration=` argument.
- **DatasetConfigs/path calibration cohorts.**
  The same `calibration_data.dataset` lane now accepts a `DatasetConfigs`
  object, dataset config mapping, or config/path string resolved by existing
  nirs4all dataset loaders. The resolved source must contain exactly one
  dataset and still requires an explicit selector.
- **In-memory predictor replay for calibration cohorts.**
  `calibration_data.predictor` can now replay a sklearn-like in-memory
  predictor on the selected dataset-backed calibration cohort when
  `calibration_data.y_pred` is not supplied. nirs4all forwards selected
  sample ids, groups and metadata to `predict()` when accepted.
- **Saved predictor path replay for calibration cohorts.**
  `calibration_data.predictor_bundle` now routes through public
  `nirs4all.predict()` on the selected dataset-backed calibration `X`, allowing
  explicit saved bundle/config paths to produce calibration predictions.
- **RunResult and workspace-chain replay for calibration cohorts.**
  `calibration_data.predictor_result` now accepts `RunResult.best`-like
  prediction entries, and `calibration_data.predictor_chain_id` replays a stored
  workspace chain when paired with nested `calibration_data.workspace_path`.
  Both routes use public `nirs4all.predict()` on the selected calibration `X`
  and preserve selected sample ids, groups and metadata. `predictor_chain_id`
  and its typed-helper read alias `workspace_chain_id` must now be canonical
  non-empty workspace chain ids without surrounding whitespace or NULs; invalid
  values fail before replay or provenance publication.
- **Physical sample ids are fail-closed before conformal publication.**
  `calibrate(..., calibration_sample_ids=..., prediction_sample_ids=...)` and
  `predict_calibrated(..., prediction_sample_ids=...)` now require canonical
  non-empty strings without surrounding whitespace or NULs. Invalid IDs are
  rejected before conformal prediction rows, intervals or replay provenance are
  published, instead of being cleaned with `strip()`.
  Conformal artifact identity/provenance strings and guarantee-status strings
  now apply the same NUL-byte rejection on direct construction and reload.
- **Grouped conformal labels no longer use implicit stripping.**
  `calibration_groups`, `prediction_groups` and persisted prediction
  `group_keys` now reject whitespace-padded, NUL-containing or non-string labels
  before group quantiles are fitted or selected.
- **Lifecycle registry entries for explicit calibration cohorts.**
  The keyword/effect registry now documents the public
  `calibration_data.dataset`, `selector`, `y_pred`, `sample_ids`,
  `sample_id_column`, `group_column`, and `metadata_columns` keys so generated
  docs and downstream UI forms can distinguish calibration evidence, replayed
  predictions, identities, groups, and audit metadata.
- **Dataset-backed calibration helper payloads are stricter.**
  `ConformalCalibrationData(dataset=..., selector=...)` now rejects selector
  keys that are not canonical non-empty strings, rejects non-JSON-native
  selector values, and requires `include_augmented` to be a boolean before
  publishing the runtime mapping. Raw `calibration_data={...}` mappings now use
  the same selector and `include_augmented` boundary before cohort extraction.
  Dataset-backed calibration column selectors are strict on both the typed
  helper and raw mapping paths: `sample_id_column` and `group_column` must be
  canonical non-empty strings, and `metadata_columns` must be one canonical
  string or a duplicate-free sequence instead of being coerced with `str(...)`.
- **Native tuning contracts are fail-closed on direct construction.**
  `SearchSpaceParameter`, `ParameterPatch`, `OrderedSearchSpaceSpec`,
  `DagMLTuningSpec`, `TrialResult` and `TuningResult` now canonicalize tuning
  paths, reject non-TCV1 values, non-finite scores, boolean integer contract
  fields, duplicate trial ids and params outside `tuning.space` before
  fingerprinting, JSON persistence or summary publication.
  `TuningResult.from_dict()` and `load_json()` now apply the same strict
  `best_value` check, rejecting booleans and numeric strings instead of
  coercing them with `float()`.
  Direct `OrderedSearchSpaceSpec.parameter_patches(...)` calls now reject
  non-string patch keys instead of converting them with `str(...)`; string keys
  still use the documented dotted/double-underscore canonicalization.
  `TuningResult.summary_artifact()` now also rejects non-scalar payloads under
  its whitelisted compact diagnostic keys instead of publishing stringified
  lists or mappings in CI/UI summary cards.
- **Structured passthrough markers are literal.**
  The native linear `run(tuning=...)` subset still accepts `None`, the plain
  `"passthrough"` string and `{"kind": "passthrough"}` for non-final
  preprocessing no-ops, but the structured marker now requires `kind` to be the
  literal string `"passthrough"` instead of accepting host objects via
  `str(...)` coercion.
- **Native optimizer adapter seams are fail-closed on direct construction.**
  `ObjectiveTuningRunResult` now requires a real `TuningResult` and canonical
  optional `tuning_id`; the internal categorical codec now rejects empty or
  duplicate choices, non-native choices without a decoder, mismatched decoder
  keys, duplicate decoded public values and non-TCV1 decoded payloads before
  Optuna/n4m can enqueue or decode categorical trials.
- **Public tuning helper payloads are stricter.**
  `TuningScoreData(dataset=..., selector=...)` and
  `TuningWinner(dataset=..., selector=...)` now reject non-string or
  whitespace-padded selector keys plus non-JSON-native selector values and
  require boolean `include_augmented`;
  `TuningWinner.score` rejects booleans and numeric strings;
  `TuningCalibration.as_predict_result` must be boolean; tuning
  metadata/extra mappings require canonical string keys and strict JSON-native
  finite values before runtime publication. Non-finite numbers, bytes, tuples,
  sets and arbitrary Python objects are rejected instead of being silently
  published. Raw `NativeTuning(score_data={...})`, `winner={...}` and
  `calibration={...}` mappings now enforce the same boundary before `to_dict()`
  can publish them, including rejection of nested `calibration_data`. Raw
  `calibration.coverage`, `method`, `unit`, `workspace_metadata` and
  `workspace_conformal_id` now use the same strict validation and
  canonicalization as the typed `TuningCalibration(...)` helper. Coverage
  values, including every element in multi-coverage lists, must be real numeric
  scalars; numeric strings are rejected instead of being coerced with
  `float(...)`. Top-level
  `NativeTuning` core fields are now validated through the `DagMLTuningSpec`
  contract before publication, so engine/metric/direction strings are
  canonicalized, integer/bool fields reject coercive strings and booleans, and
  optimizer persistence fields must be canonical strings.
  `TuningScoreData.metric`/`score_metric`, raw
  `NativeTuning.score_data.metric`/`score_metric`, `TuningWinner.metric`,
  `dataset_name`, `model_name`, `task_type` and the corresponding raw winner
  aliases now reject non-string, blank and NUL-containing values before
  publication instead of stringifying them; score/winner metrics and task types
  publish lowercase canonical values, while winner dataset/model labels publish
  trimmed strings.
  Dataset-backed tuning `sample_id_column` and `group_column` now require
  canonical non-empty strings, and `metadata_columns` must be one canonical
  string or a duplicate-free sequence of canonical strings; raw
  `NativeTuning.score_data` and `NativeTuning.winner` mappings enforce the same
  rule before publication.
  Tuple/list `NativeTuning.score_data` now validates its 2–5 field arity and
  strict metadata keys and JSON-native metadata values before publication, and
  valid tuple inputs publish as JSON-native lists instead of raw Python tuples.
  Scalar strings, bytes, numbers and arbitrary objects are rejected because
  public `score_data` must be a mapping or tuple/list cohort.
  The keyword registry now publishes the same strict JSON-native finite-value
  schema for tuning metadata, workspace metadata and calibration extras, so
  Studio, forms and bindings can reject non-canonical metadata before calling
  Python helpers.
  Workspace tuning/conformal persistence now applies the same rule when writing
  `tuning_results` and `conformal_results` rows; invalid metadata fails closed
  instead of being serialized through `default=str`. Workspace conformal-row
  metadata is validated before insertion, so invalid application metadata cannot
  bypass reload-time conformal artifact checks via the database row.
  Public conformal result metadata now uses the same strict JSON-native boundary
  in `calibrate(..., result_metadata=...)` and
  `predict_calibrated(..., result_metadata=...)` before generated guarantee
  metadata is merged. The keyword registry publishes both entries with the same
  strict schema, including their effect on calibrated result metadata and
  fingerprints.
  Robustness workspace metadata uses the same strict JSON-native row boundary
  when writing
  `robustness_results`; `save_workspace_robustness_report(...)` and
  `robustness(..., workspace_path=..., workspace_metadata=...)` fail closed on
  non-canonical keys, Python objects, tuples and non-finite numbers before
  persistence.
  `RobustnessReport.metadata`, which enters the report fingerprint and JSON
  artifacts, now applies the same no-stringify key boundary on direct
  construction and reload: non-string or NUL-containing keys and non-TCV1 values
  fail closed instead of being coerced by `to_dict()`.
  `RobustnessScenarioResult.scenario` and `RobustnessSliceResult.slice_key`,
  which feed report JSON, fingerprints, summary rows and tabular exports, now
  use the same strict mapping boundary on direct construction and reload:
  non-string or NUL-containing keys, non-TCV1 values and boolean result
  severities fail closed instead of being stringified into published evidence.
  Prediction workspace publication now applies the same strict JSON-native
  boundary to `workspace_metadata`/`workspace_result_metadata` and
  `save_workspace_predict_result(..., metadata=..., result_metadata=...)`;
  invalid keys, Python objects, tuples and non-finite numbers fail before the
  prediction sidecar is written.
- **Robustness scenario helpers are fail-closed on direct construction.**
  `RobustnessScenarioSpec` now rejects non-string `kind`/`distribution` values,
  boolean or numeric-string severities and non-canonical or NUL-containing
  `extra` keys before `to_dict()` can publish a scenario payload, instead of
  accepting host objects through `str(...)`, coercing `true` to `1.0` or
  converting non-string keys to strings.
- **Raw robustness scenario mappings reject coercive payloads.**
  `robustness.scenarios=[{...}]` now rejects non-string `kind`/`distribution`
  values, non-canonical or NUL-containing mapping keys and boolean or
  numeric-string severities before execution, matching the typed
  `RobustnessScenarioSpec` boundary.
- **Lifecycle registry correction for `predict.coverage`.**
  `predict.coverage` is now marked as partial support, matching the implemented
  calibrated replayed-array result/store/bundle lane and `.n4a` bundles with an
  attached conformal sidecar. If a bundle advertises an invalid `conformal/`
  sidecar, `predict(..., coverage=...)` now fails sidecar validation instead of
  falling back to uncalibrated prediction. A structurally complete sidecar whose
  `calibrated_result.json` has non-empty predictions but no canonical physical
  `sample_ids` is rejected before raw model prediction runs, so invalid
  conformal identity cannot be hidden by a successful uncalibrated replay. Full
  native predictor replay remains planned.
- **Conformal reload identity is fail-closed.**
  Filesystem conformal stores, workspace `conformal_results` rows and `.n4a`
  conformal sidecars now share the same reload contract: a stored
  `calibrated_result.json` whose non-empty prediction cohort lacks canonical
  physical `sample_ids` fails reload. Corrupted workspace conformal rows with
  the same missing prediction identity are rejected by both
  `load_workspace_calibrated_result(...)` and
  `load_workspace_calibrated_predict_result(...)` before a partial
  `CalibratedRunResult` or conformal `PredictResult` can be exposed. Result
  metadata must also be strict JSON-compatible at construction and reload time:
  non-finite floats, Python objects, non-string keys or whitespace-padded keys
  fail closed before fingerprinting or persistence. Nested mapping keys are
  checked the same way, and tuple values are rejected instead of being silently
  coerced into JSON arrays. Conformal calibration cohort rows built directly or
  reloaded from JSON now require a strict non-boolean integer `row_index`,
  canonical non-whitespace `sample_id`, `role` and optional `group`, plus strict
  JSON-native metadata with string keys, before the cohort manifest can be
  fingerprinted. The optional serialized `n_samples` summary must also be a
  strict non-boolean integer matching the row count. Row-aligned calibration
  metadata supplied as either column mappings or per-row mappings uses the same
  strict key rule: non-string or whitespace-padded metadata keys fail before
  manifest JSON coercion. `ConformalCalibrationSpec`
  validates direct construction the same way as
  `parse_conformal_calibration_spec()`: coverage values must be real numeric
  scalars, not booleans or numeric strings, and method, unit, group keys and
  multi-target mode are canonicalized before fingerprinting. Reloaded cohort
  manifest `unit` and calibrated prediction `method`/`unit` payloads must
  already be strings. Serialized method/unit contract fields reject arbitrary
  Python objects instead of accepting their `__str__` output as evidence.
  Conformal numeric arrays (`y_true`, `y_pred`,
  interval bounds and `qhat`) reject boolean payloads instead of coercing them
  to `0.0`/`1.0`, and reject numeric strings such as `"1.0"` instead of parsing
  them as floats. Python-side `from_dict(...)` payloads carrying NumPy boolean
  scalars in serialized scores or quantiles now fail closed the same way.
  Serialized numeric fields also reject NumPy ndarray scalars instead of
  coercing them to JSON numbers.
  Empirical `ConformalMetricSet` diagnostics now fail closed
  before fingerprinting or publication when observed coverage, coverage gap,
  width, interval score or count consistency is non-finite, out of range,
  negative or arithmetically inconsistent; positive infinity remains valid for
  unbounded interval metrics. Direct `ConformalIntervalBlock` and
  `CalibratedPredictionBlock` construction now fails closed for coverage-key
  mismatches, interval shape mismatches, inverted bounds, unsupported
  method/unit values, invalid group-key lengths, and negative or non-row-aligned
  `qhat` values. Direct `SplitConformalCalibrator` construction now validates
  retained residual scores, coverage keys, recomputed quantiles, method and unit
  before `apply()`, so negative scores, edited `qhat` values or unsupported
  vocabulary fail closed instead of materializing invalid intervals. Version
  fields on conformal cohort manifests, calibration artifacts and calibrated
  results are strict integer contract tags: boolean
  `true`/`false` and numeric strings fail closed instead of being coerced to
  schema version `1`. Optional conformal artifact identity strings
  (`target_name`, `predictor_fingerprint`, `calibration_data_fingerprint`) must
  be null or non-empty strings without surrounding whitespace; invalid
  direct-construction and reload payloads fail closed before provenance
  publication. Guarantee metadata string fields (`effective_engine`,
  `requested_engine`, `source_calibrated_result_fingerprint`,
  `invalidation_reasons`) are also strict provenance fields; booleans, objects,
  empty or whitespace-padded values fail closed instead of being stringified, and
  persisted `conformal_guarantee_status.version` must be the strict integer `1`.
  Status `predictor_fingerprint`, `calibration_data_fingerprint`, `guarantee`,
  and `scope` must also match the embedded artifact on construction and reload.
  A persisted status must include the complete generated field set, and `status`
  must be `active` exactly when `invalidation_reasons` is empty, otherwise
  `invalidated`. The generated `limitations` list must also match the embedded
  artifact's guarantee mode exactly; edited, shortened, empty or non-string
  limitation payloads fail closed.
- **Conformal reload intervals are artifact-derived.**
  Stored conformal quantiles must recompute from retained non-negative residual
  scores, and each materialized interval must equal `y_pred ± qhat` for the
  embedded artifact. Filesystem stores, workspace rows and `.n4a` sidecars reject
  edited intervals or quantiles even when the stored JSON has been made
  self-consistent.
- **DAG-ML D10 cache namespace boundary published.**
  Native training/replay objects carrying `cache_namespace_fingerprints` are
  treated as signed DAG-ML control-plane proofs. nirs4all forwards them
  unchanged through the native client; DAG-ML owns validation, namespace-aware
  handle derivation, file-store payload naming and columnar manifest exposure.
  There is no nirs4all keyword for post-signature mutation of these proofs.
- **Native HPO warm-start contract published.**
  `run(tuning=...)` and `NativeTuning` now expose `force_params` as a strict
  HPO contract key for the shared Optuna/n4m `PipelineObjective` lane. It
  enqueues a caller-provided first trial, requires keys to be a subset of
  `tuning.space`, preserves public decoded categorical values in results, and
  fails closed when n4m bindings do not expose native `optimizer.enqueue(...)`.
- **n4m failed-trial reporting is fail-closed.**
  The n4m `PipelineObjective` adapter now requires native bindings to expose
  either `optimizer.tell_result(...)` with a failed trial status or
  `optimizer.tell(...)` before it can preserve `TrialResult(state="FAIL")`
  entries after candidate fit/score errors. Older bindings that cannot report
  failed candidates fail closed instead of silently losing HPO tape evidence.
- **Optuna pruned trials remain distinct in the HPO tape.**
  The shared `PipelineObjective` adapter now preserves
  `optuna.exceptions.TrialPruned` as `TrialResult(state="PRUNED", value=None)`
  with compact diagnostics `score_extractor="pruned"`, and
  `TuningResult.summary_artifact()` counts `PRUNED` separately from `FAIL`.
- **n4m pruned trials use native `TrialStatus.PRUNED` or fail closed.**
  The n4m `PipelineObjective` adapter now preserves shared-objective prune
  exceptions as `TrialResult(state="PRUNED", value=None)` when the installed
  binding exposes `optimizer.tell_result(..., TrialStatus.PRUNED)`. Older
  bindings that cannot record a pruned terminal state fail closed instead of
  rewriting the candidate as `FAIL` or as a worst completed score.
- **Native keyword/effect quick map published.**
  The native tuning/conformal guide now includes a compact integration map that
  links each supported syntax (`run.tuning.space`, `run.tuning.force_params`,
  `run.tuning.score_data`, temporary conformal scoring, final calibration,
  `predict(coverage)`, `robustness`, spectral/OOD replay and the workspace
  `Predictions` bridge) to its runtime effect, published evidence and
  fail-closed boundary. The release audit and extended Python API index point to
  the same map, and document that integrations should use
  `PredictResult.calibration_replay_source`,
  `PredictResult.tuning_calibration_source` and
  `PredictResult.spectral_replay_evidence_status` instead of scraping sidecar
  rows or synthesizing missing spectral replay inputs.
- **Fail-loud conformal guarantee display in `PredictResult`.**
  Conformal `PredictResult` objects now expose materialized interval coverages
  and `conformal_guarantee_status` in the public prediction reference, and their
  string representation reports the guarantee status, effective engine and
  selected coverages instead of making interactive users infer a statistical
  guarantee from interval arrays alone.
- **Top-level keyword/effect registry exports.**
  `nirs4all.get_keyword_registry()` and `nirs4all.keyword_registry_json()` now
  expose the machine-readable keyword/effect registry from the primary Python
  API, so generated docs, Studio/forms and bindings can discover paths,
  schemas, effects, invalidation rules and UI hints without importing private
  pipeline modules. The same document is exportable from CI/build systems with
  `nirs4all keyword-registry --output keyword-registry.json`, and successful
  HTML documentation builds publish `_static/keyword-registry.json` for
  Studio/Web/static consumers. `get_keyword_registry_schema()`,
  `keyword_registry_schema_json()`, `nirs4all keyword-registry --schema`, and
  `_static/keyword-registry.schema.json` provide a JSON Schema for validating
  the published registry. The published JSON payload now has an explicit
  SHA-256 contract test so schema/content drift is visible before release.
- **Audit-only robustness/generalization reports.**
  `nirs4all.robustness()` now exposes the first public robustness surface for
  already replayed `PredictResult` or `CalibratedRunResult` objects. The initial
  `clean_frozen` lane computes point metrics, conformal diagnostics when
  intervals are materialized, and diagnostic metadata slices without perturbing
  spectra, replaying predictors, recalibrating, or refitting. It also supports
  deterministic `prediction_bias`, seeded `prediction_noise`, and explicit
  `X` + `predictor` or `predictor_bundle` spectral stress cells over already
  materialized predictions and intervals. The saved-bundle route replays
  perturbed spectra through public `nirs4all.predict(model=predictor_bundle,
  data={"X": X, "sample_ids": ...}, all_predictions=False)` without refit or
  recalibration, and remains mutually exclusive with in-memory `predictor`.
  Spectral reports now record `metadata["spectral_replay"]` with the replay
  source, saved bundle path when applicable, replay route, and sample-id
  forwarding status, and `RobustnessReport.summary_artifact()` carries that block
  when present for lightweight UI/CI consumers.
  Broader perturbations and modes remain fail-closed.
  Reports support deterministic JSON export/reload with fingerprint
  verification, deterministic Markdown and standalone HTML summaries, and
  reloadable Parquet-directory tabular export with table row counts and
  fingerprints for CI/release artifacts. Public
  helpers now derive degradation rows against a reference scenario and worst
  diagnostic slices for quick robustness triage. `RobustnessReport.summary_rows()`
  now exposes compact per-scenario cards for CI and Studio, Markdown/HTML
  summaries render the same compact scenario section, and the Parquet
  directory export includes the derived `summary` table. `nirs4all
  robustness-report` republishes verified robustness JSON artifacts as JSON,
  Markdown, HTML, or Parquet-directory outputs for CI/release jobs without
  re-running the audit. `RobustnessReport.save_artifacts()` now writes one
  deterministic publication directory with manifest plus JSON, lightweight
  `summary.json`, Markdown, HTML, and Parquet artifacts for CI, release
  automation, bindings, and Studio. The summary payload is also exposed through
  `summary_artifact()`, `to_summary_json()`, `save_summary(...)`, and CLI
  `--format summary`; `get_robustness_summary_schema()` and
  `robustness_summary_schema_json()` publish its JSON Schema for CI, bindings
  and Studio validation, and `nirs4all robustness-summary-schema` exports the
  same schema from CLI. The full bundle is available from `nirs4all
  robustness-report --format artifacts` and `nirs4all workspace robustness export
  --format artifacts`.
  `RobustnessReport.load_artifacts()` reloads these directories and verifies the
  manifest fingerprint, deterministic summary JSON, Markdown/HTML artifacts and
  Parquet table manifest before returning the report. `nirs4all robustness-report`
  now accepts either a verified JSON report or one of these artifact directories
  as input before republishing to any supported output format.
  `save_workspace_robustness_report()` and
  `load_workspace_robustness_report()` persist/reload verified robustness
  reports in the workspace, with `nirs4all workspace robustness list/show/export`
  exposing the same inventory and artifact publication path for CI and future Studio adapters.
  `robustness(workspace_path=..., workspace_robustness_id=...)` can now persist
  the verified report directly after audit computation, and the keyword/effect
  registry documents the workspace persistence keys separately from scientific
  robustness controls. `PredictResult.robustness(...)` and
  `CalibratedRunResult.robustness(...)` provide result-container convenience
  syntax equivalent to `nirs4all.robustness(result, ...)`. Markdown and HTML
  robustness exports now render fail-loud conformal guarantee details when
  present, including requested/effective engine, method, unit, selected and
  calibrated coverages, invalidation reasons and limitations. The lightweight
  robustness `summary.json` artifact and its JSON Schema now also carry optional
  `conformal_guarantee_status` and `spectral_replay`, so CI, bindings and
  Studio cards can display engine, coverage, invalidation state and spectral
  replay provenance without parsing the full report.
  `RobustnessScenarioSpec` is
  now a public typed helper for `robustness(scenarios=...)`, giving Python,
  Studio, forms and bindings a stable constructor plus fail-closed
  `to_dict()` serialization for observed, prediction-bias, prediction-noise
  and spectral audit cells. The machine-readable keyword registry now also
  exposes `robustness.scenarios.kind`, `.severity`, `.distribution`,
  `robustness.X`, `robustness.predictor`, and `robustness.predictor_bundle` so
  generated docs, Studio/forms and bindings can present scenario syntax and
  effects without parsing prose.
- **Lifecycle registry entries for public `run(tuning=...)` runtime keys.**
  The keyword/effect registry now documents `run.tuning.score_data`,
  `winner`, `calibration`, the top-level `run.calibration` alias, workspace ids/metadata, `resume`, and
  `calibration.workspace_conformal_id` with explicit effects and boundaries.
  The entries keep the current completed-result replay distinct from true
  interrupted optimizer checkpoint resume.
- **Compact tuning summary diagnostics.**
  `TuningResult.summary_artifact()` now includes scalar
  `trials[*].diagnostics` fields such as `error_type`, `score_family`,
  `score_extractor`, `search_space_fingerprint` and `tuning_fingerprint`.
  This lets CLI, bindings, CI cards and future Studio panels explain failed or
  conformal-aware trials from the lightweight summary artifact without parsing
  the full HPO tape. Candidate params and raw exception messages stay out of
  the compact summary.
- **Direct workspace prediction-to-`PredictResult` helper.**
  `nirs4all.save_workspace_predict_result(workspace_path, result, ...)`,
  `nirs4all.predict(..., save_to_workspace=True, workspace_result_metadata=...)`,
  `nirs4all.load_workspace_predict_result(workspace_path, prediction_id)` and
  `nirs4all.load_workspace_predict_results(workspace_path, dataset_name=None)`
  now expose the explicit publisher, prediction-time publisher shortcut,
  one-record loader and bulk workspace/store bridges as public APIs. The
  publisher writes `PredictResult` values plus optional executable
  `X`/`spectra` evidence and `result_metadata`; the loaders open the workspace
  with arrays, convert through
  `PredictResult.from_prediction_record()`, and preserve sample ids, model
  metadata, intervals and conformal/tuning/robustness replay provenance for
  notebooks, bindings, CI and Studio. Explicit lower-level workspace
  `prediction_id` values must now be canonical non-empty strings without
  surrounding whitespace or NULs; omitted ids still generate UUIDs, while invalid
  provided ids fail before insertion instead of being ignored or stringified.
- **Direct workspace prediction-to-robustness helper.**
  `nirs4all.robustness_from_workspace_prediction(workspace_path, prediction_id, ...)`
  now loads one stored prediction through the public `PredictResult` bridge,
  delegates to `nirs4all.robustness()`, consumes executable stored `X`/`spectra`
  plus `predictor_bundle` evidence as spectral/OOD defaults, and can persist the
  report back to the workspace linked to the same `prediction_id`.
  The CLI now exposes the same path as
  `nirs4all workspace robustness from-prediction --prediction-id ...`, with
  `--y-true`/`--y-true-json`, `--scenarios-json`, optional slicing metadata,
  `--save-to-workspace`, and the same JSON/summary/Markdown/HTML/Parquet/artifact
  output formats as persisted robustness exports.
- **Executable spectral/OOD evidence publishing through `Predictions`.**
  Store-backed `Predictions.add_prediction(...)` now accepts `X=...`,
  `spectra=...`, and `result_metadata=...` so Python publishers can write
  row-aligned spectral replay arrays and `robustness_evidence` into the
  workspace array sidecar directly. Reloading with `load_arrays=True` restores
  the arrays into `PredictResult.metadata`, and `Predictions.merge_stores(...)`
  preserves the same sidecar evidence during workspace consolidation.
- **Conformal-aware development objective scoring.**
  `run(tuning=...).score_data` can now include an explicit
  `conformal_calibration` cohort and a conformal metric such as
  `conformal_mean_width` or `conformal_interval_score`. Each candidate gets a
  temporary split conformal calibrator for objective scoring only; the final
  `run(..., calibration=...)` result remains derived from the projected winner.
  Trial diagnostics now expose the conformal score family, temporary-calibration
  extractor, and final-calibration boundary for audit/replay.
  The typed Python syntax now includes `TuningConformalScoreCalibration` and
  validates conformal metric/calibration/coverage consistency before execution.
  Its `metadata`/`calibration_metadata` payloads, and raw
  `score_data.conformal_calibration.metadata`, now reject non-string or
  whitespace-padded keys for both column-style and row-style metadata mappings
  before runtime publication.
  The keyword/effect registry now separately documents
  `run.tuning.score_data.conformal_coverage` and its read-only `coverage` alias.
  The U09 runnable example now exercises the typed conformal-aware objective
  scoring syntax before final winner calibration.
- **Tuning cohort metadata keys are strict before publication.**
  `TuningScoreData.metadata`, `TuningWinner.metadata` and their raw
  `NativeTuning.score_data.metadata` / `NativeTuning.winner.metadata` mapping
  forms now reject non-string or whitespace-padded keys for both column-style
  and row-style metadata before runtime publication.
  The public API regression contract now freezes the native tuning/conformal
  exports, `run(tuning=..., calibration=...)`, and `predict(coverage=...)`.
  `tune_single_estimator()` now consumes `NativeTuning(score_data=...)` directly
  for explicit array/tuple scoring cohorts, including typed conformal-aware
  temporary scoring; dataset-backed `score_data` remains routed through
  `run(tuning=...)`.
  Its public call signature is now frozen by the API regression contract.
  The same contract now also guards the result accessors consumed by downstream
  integrations: `RunResult.tuning_*` and `PredictResult` interval/guarantee
  helpers.
  The native tuning/conformal guide now shows those public accessors directly,
  so downstream code can avoid private fields and serialized JSON layouts.
  The regression contract also freezes the public conformal/robustness function
  signatures: calibration, calibrated prediction, metrics, robustness reports,
  bundle helpers and workspace save/load helpers.
  The same contract now guards the public member surface of typed tuning helpers
  and robustness report containers.
  It also snapshots typed tuning helper serialization (`to_dict()`), including
  conformal-aware scoring and dataset-backed score/winner payloads used by
  downstream forms and bindings.
  `TunedSingleEstimatorConformalResult` now proxies `tuning_best_params` and
  `tuning_best_value` in addition to `tuning_result` and `tuning_id`, so callers
  can inspect the composite tuned+calibrated result without reaching through
  `result.run` for the common tuning evidence.
  `CalibratedRunResult` and `ConformalMetricSet` are now exported from both
  `nirs4all` and `nirs4all.api`, matching the public function annotations and
  documentation for conformal calibration and diagnostics.
  Their public serialization is now covered by the API regression contract:
  `ConformalMetricSet.to_dict()` is snapshotted and `CalibratedRunResult`
  JSON round-trip plus artifact/prediction/guarantee fields are guarded.
  File-oriented conformal helpers now advertise `Path` support in their public
  signatures (`load_calibrated_result`, `export_calibrated_result`,
  `attach_calibrated_result_to_bundle`), matching the runtime behavior tested by
  the calibration suite.
  `calibrate(store_path=..., bundle_path=...)` now also advertises `Path`
  support in its public signature, and the persistence/export tests exercise
  direct `Path` inputs.
  `RobustnessReport.to_dict()` serialization is now covered by the API
  regression contract with a deterministic audit-only report snapshot and JSON
  round-trip, protecting publication artifacts consumed by CI, docs and Studio.
  Artifact container method signatures for conformal and robustness outputs are
  now frozen as public contracts, including JSON/Markdown/HTML/Parquet save/load
  methods used by release automation.
  The native tuning/conformal guide now documents the public result containers
  importable from `nirs4all`: `TunedSingleEstimatorConformalResult`,
  `CalibratedRunResult`, `ConformalMetricSet`, and `RobustnessReport`, including
  their intended accessor/export roles for Python users, CI, Studio and
  bindings.
  `calibrate(calibration_data=(y_true, y_pred, sample_ids, groups, metadata),
  ...)` now accepts a compact replayed-array tuple form with fail-closed arity,
  matching the explicit tuple conventions used by native tuning cohorts while
  still requiring physical calibration sample ids.
  `ConformalCalibrationData` is now exported as a typed helper for
  `calibrate(calibration_data=...)`, covering replayed-array evidence and
  selected dataset-backed calibration cohorts without widening the runtime
  subset. The typed helper now has execution coverage for explicit
  dataset-backed replay lanes (`y_pred`, in-memory `predictor`,
  `predictor_bundle`, `predictor_result`, and `predictor_chain_id` with
  `workspace_path`), including identity/metadata transport and fail-closed
  ambiguity checks. The public `calibrate()` signature now advertises the typed
  helper, mapping, tuple and `PredictResult` calibration evidence forms.
  The U09 executable example now smoke-tests the standalone
  `ConformalCalibrationData` path alongside the integrated
  `run(tuning=..., calibration=...)` workflow.
  The manual module-level API and public-interface reference now list the native
  conformal, robustness and tuning entry points instead of leaving them only in
  the specialized guide.
- **Prediction interval transport in `PredictResult`.**
  `PredictResult` now accepts optional materialized interval blocks, exposes
  `interval(coverage)` / `interval_coverages`, and includes lower/upper interval
  columns in `to_dataframe()`. `nirs4all.calibrate(..., as_predict_result=True)`
  returns this prediction container for the replayed-array conformal surface.
- **Fail-loud conformal guarantee metadata.**
  `CalibratedRunResult.conformal_guarantee_status` and
  `PredictResult.conformal_guarantee_status` now expose the requested/effective
  conformal engine, method, unit, calibrated and selected coverages,
  fingerprints, limitations, and invalidation reasons. `predict(...,
  coverage=...)` updates the selected coverage metadata without recalibrating.
- **Internal filesystem store for conformal calibration results.**
  `nirs4all.pipeline.dagml.conformal_store` persists calibrated replayed-array
  results as a verified directory containing manifest, artifact, and result JSON
  files. Loading checks manifest/result/artifact fingerprints and refuses
  mismatched artifacts. The public replayed-array surface can write the same
  layout with `nirs4all.calibrate(..., store_path=...)` and reload it with
  `nirs4all.load_calibrated_result(path)`.
- **Workspace persistence for conformal calibration results.**
  Workspace schema v3 adds a `conformal_results` table. `nirs4all.calibrate(...,
  workspace_path=..., workspace_conformal_id=...)`,
  `nirs4all.save_workspace_calibrated_result(...)`, and
  `nirs4all.load_workspace_calibrated_result(...)` persist and reload the same
  verified conformal artifact/result JSON from the nirs4all SQLite workspace.
- **Portable `.n4a` archives for calibrated replayed-array results.**
  `nirs4all.calibrate(..., bundle_path="result.n4a")` and
  `nirs4all.export_calibrated_result(result, "result.n4a")` package the verified
  conformal store into a reloadable archive. These bundles contain the conformal
  result/artifact, not yet the predictor/model artifact.
- **Reusing conformal calibrators for new point predictions.**
  `nirs4all.predict_calibrated(result_or_path, y_pred=..., prediction_sample_ids=...)`
  applies a saved replayed-array calibrator to already computed point
  predictions and returns either `PredictResult` with intervals or
  `CalibratedRunResult`.
- **`predict()` bridge for calibrated replayed arrays.**
  `nirs4all.predict(model=calibrated_result_or_path, data={"y_pred": ..., "sample_ids": ...}, coverage=...)`
  now routes to the same conformal replayed-array surface and selects only
  already materialized coverages.
- **Prediction coverage selector validation.**
  `predict(..., coverage=...)` now rejects empty, duplicate, non-finite, or
  out-of-range coverage selectors before selecting calibrated intervals,
  matching the keyword registry schema.
- **Conformal sidecars for existing model `.n4a` bundles.**
  `nirs4all.attach_calibrated_result_to_bundle(model_bundle, calibrated, output_path=...)`
  copies a model bundle and adds the verified `conformal/` sidecar. When such a
  bundle is passed to `nirs4all.predict(..., data={"X": ..., "sample_ids": ...},
  coverage=...)`, nirs4all replays the model bundle first and then applies the
  attached conformal intervals.
- **Empirical conformal diagnostics.**
  `nirs4all.conformal_metrics(result_or_path, y_true=...)` computes observed
  coverage, coverage gap, interval width, interval score, and miss counts for
  already materialized conformal intervals. These metrics are diagnostics on the
  supplied cohort and do not recalibrate or renew a guarantee. Metric payloads
  are validated at construction: observed coverage must match the covered count,
  coverage gap must match `observed_coverage - coverage`, and width/score
  diagnostics must be non-negative or positive infinity for unbounded intervals.
  The underlying prediction/interval blocks also validate coverage keys, shapes,
  method/unit vocabulary, group-key lengths, interval bounds and `qhat` alignment
  before metrics can be evaluated or serialized. Version fields on conformal
  cohort manifests, calibration artifacts and calibrated results reject boolean
  or numeric-string payloads instead of coercing them to schema version `1`.
  Optional artifact identity strings reject empty, non-string or
  whitespace-padded values on construction and reload. Guarantee metadata rejects
  coerced engines, source fingerprints, invalidation reasons and boolean versions
  before conversion to `PredictResult`, and stale predictor/data fingerprints,
  guarantee names or scopes no longer survive reload. Partial or internally
  incoherent guarantee-status payloads also fail closed.
- **Versioned lifecycle keyword/effect registry.**
  `nirs4all.pipeline.get_keyword_registry()` and `keyword_registry_json()` expose a
  deterministic, machine-readable description of current and planned tuning,
  training, calibration, prediction, and robustness syntax. Each entry records
  data reads, state changes, calibration invalidation, per-engine support,
  read-only aliases, documentation anchors, and Studio form hints. The pipeline
  reference renders the same registry and clearly distinguishes implemented,
  partial, and planned surfaces; the registry does not dispatch runtime behavior.
- **Workspace persistence for native tuning results.**
  Workspace schema v4 adds a `tuning_results` table. `WorkspaceStore` now
  persists verified `TuningResult` JSON with contract/result fingerprints, and
  `nirs4all.save_workspace_tuning_result(...)` /
  `nirs4all.load_workspace_tuning_result(...)` expose the round-trip for
  already-produced native tuning results. The internal
  `run_pipeline_objective_tuning(..., workspace_path=...)` seam also stores the
  completed tuning result before terminal refit, preserving the HPO evidence
  tape if refit fails later.
- **RunResult carrier for native tuning evidence.**
  `RunResult` now exposes `tuning_result`, `tuning_id`,
  `tuning_best_params`, and `tuning_best_value` when a native tuning trace is
  attached. The internal
  `project_objective_tuning_to_run_result()` seam projects an
  `ObjectiveTuningRunResult` into that carrier without fabricating prediction
  rows or test scores by default. When callers provide explicit `winner_x`,
  `winner_score`, and `winner_metric`, the same seam now projects a refit
  winner prediction row while treating the score as externally supplied
  evaluation evidence. Public `run(tuning=...)` compiler/wiring remains a
  separate gate.
- **Single-estimator and linear compiler seam for native tuning objectives.**
  `nirs4all.pipeline.dagml.pipeline_objective_compiler.compile_pipeline_objective()`
  now compiles the narrow supported shapes `estimator`, `[estimator]`,
  `{"model": estimator}`, `[{"model": estimator}]`, and linear
  transformer→estimator chains into the shared `PipelineObjective`. Broader
  pipeline syntax remains fail-closed until the public `run(tuning=...)`
  compiler is complete.
- **Prediction-based score extractor for native tuning objectives.**
  `make_prediction_score_extractor(metric, X_score, y_score)` now provides a
  standard `PipelineObjective` scorer that evaluates `predict(X_score)` against
  an explicit score cohort. This removes the need for ad hoc
  `training_result_` callbacks in the internal linear tuning lane while
  keeping data splitting explicit.
- **Linear compile→tune→refit→RunResult orchestration seam.**
  `run_single_estimator_tuning_to_run_result()` stitches the narrow compiler,
  optimizer adapters, optional workspace persistence, terminal refit, and
  `RunResult` projection into one internal path. It supports either one final
  estimator or a linear transformer→estimator chain. Winner prediction
  projection still requires explicit caller-provided
  `winner_score`/`winner_metric`; the helper does not convert development
  objective values into test scores.
- **Python API for the native single-estimator/linear tuning lane.**
  `nirs4all.tune_single_estimator(...)` exposes the implemented native
  single-estimator and linear transformer→estimator lane through the public
  Python package. It requires explicit scoring via `X_score`/`y_score` or a
  custom `score_extractor`, supports workspace tuning-result persistence, and
  returns a `RunResult` with attached tuning evidence.
- **First executable `run(tuning=...)` subset.**
  `nirs4all.run(..., engine="dag-ml", tuning={...})` now executes the same
  native lane for explicit array datasets when `tuning.score_data` is supplied.
  The subset now accepts both single-estimator pipelines and linear
  transformer→estimator chains with parameter paths such as `model.alpha` or
  `scale.factor`. String `transform` and final `model` mappings can now use
  explicit `sklearn.*` import paths with constructor `params`, e.g.
  `{"transform": "sklearn.preprocessing.StandardScaler", "params":
  {"with_mean": false}}` or `{"model": "sklearn.linear_model.Ridge", "params":
  {"fit_intercept": false}}`, while short aliases and arbitrary imports remain
  fail-closed. Constructor `params` must now use canonical string keys and
  TCV1-compatible JSON-native values before import or instantiation.
  Unsupported runtime keys, legacy-engine tuning, dataset loaders, splitters,
  branches and non-linear preprocessing graphs remain fail-closed.
- **Typed Python helpers for public native tuning syntax.**
  `NativeTuning`, `TuningScoreData`, `TuningWinner`, and `TuningCalibration`
  now provide an explicit object syntax for the same public `run(tuning=...)`
  subset. The helpers normalize to the existing mapping form, expose
  `NativeTuning.to_tuning_spec()` for the deterministic optimizer contract, and
  keep runtime-only blocks such as scoring, winner projection, calibration and
  workspace ids outside the tuning fingerprint.
- **Workspace persistence for public `run(tuning=...)` subset.**
  The single-estimator/linear array subset now honors `workspace_path` plus
  `tuning.workspace_tuning_id` / `tuning.workspace_metadata`, persisting the
  completed `TuningResult` before terminal refit and exposing the id on
  `RunResult.tuning_id`. Workspace tuning ids supplied through
  `NativeTuning.workspace_tuning_id`, the raw `tuning_id` alias,
  `save_workspace_tuning_result(..., tuning_id=...)` or the internal objective
  persistence path must now be canonical non-empty strings without surrounding
  whitespace or NULs; omit the id to request an auto-generated UUID.
  Workspace conformal ids and robustness ids now follow the same rule through
  `calibrate(..., workspace_conformal_id=...)`,
  `save_workspace_calibrated_result(..., conformal_id=...)`,
  `robustness(..., workspace_robustness_id=...)` and
  `save_workspace_robustness_report(..., robustness_id=...)`.
  Optional workspace link ids stored beside tuning, conformal and robustness
  rows, including `run_id`, `pipeline_id`, `chain_id`, source `prediction_id`
  and source `conformal_id`, are now validated with the same strict boundary
  instead of being inserted after host-side coercion.
- **Idempotent resume for public `run(tuning=...)` subset.**
  `run(..., engine="dag-ml", tuning={..., "resume": True})` can now reload a
  completed workspace `TuningResult` for the single-estimator/linear array subset when
  `workspace_path` and `tuning.workspace_tuning_id` are supplied. The resume bit
  is treated as operational metadata for contract matching, optimizer-driving is
  skipped, and the call performs only terminal refit/projection. Broader
  pipeline shapes remain fail-closed; n4m optimizer-state resume in the shared
  objective seam is now covered by the N4MOPT checkpoint path below.
- **Optuna storage resume reconstructs compact trial diagnostics.**
  Trials already present in a storage-backed Optuna study no longer fall back to
  metric/direction-only diagnostics when `resume=True`: completed rows use
  `score_extractor="optuna_storage"`, failed rows use
  `score_extractor="failed"` and pruned rows use `score_extractor="pruned"` in
  `TuningResult.trials` and summary artifacts. Resume also fails closed before
  optimizer execution if existing materialized trial params do not match the
  current `tuning.space` keys, preventing a persisted study from mixing
  incompatible search spaces under the same `study_name`/`storage`. Existing
  categorical values must also remain present in the current choices for their
  key, so removed or renamed choices fail closed before optimizer execution.
  Existing numeric values must also remain inside the current range for their
  key, so narrowed ranges that exclude stored trials fail closed before optimizer
  execution. If the current numeric space declares a `step`, stored values must
  also lie on that grid. During storage-backed resume, `n_trials` is now treated
  as the target total trial count instead of an unconditional number of
  additional trials. New storage-backed studies persist nirs4all
  `study.user_attrs` for format, schema version, optimizer contract fingerprint
  and search-space fingerprint; non-empty studies missing those attrs or
  carrying mismatched fingerprints fail closed during resume.
  Restored Optuna `COMPLETE` rows must carry a finite numeric value; missing or
  non-finite storage values fail closed instead of becoming completed trials
  with no usable objective value.
  Restored non-`COMPLETE` rows must not carry a final storage value; failed,
  pruned or in-flight rows with final values are rejected as corrupted optimizer
  history.
  Restored `RUNNING` rows fail closed during resume because interrupted active
  trials cannot be safely recovered into a terminal HPO tape.
  Restored terminal Optuna rows must keep exactly the current `tuning.space`
  parameter keys when the search space is non-empty; rows whose stored parameter
  table was removed fail closed instead of becoming completed trials with empty
  public params.
  Restored queued Optuna `WAITING` rows that already carry materialized params
  or `fixed_params` must also satisfy the current `tuning.space`; incompatible
  values are rejected before Optuna can consume them.
  Restored Optuna trial numbers must be canonical unique integers; corrupt
  storage that yields non-integer or duplicate trial numbers fails closed before
  the HPO tape is projected.
- **n4m optimizer checkpoints are resumable in the shared objective seam.**
  The n4m `PipelineObjective` adapter now accepts
  `storage="file:///absolute/checkpoint-dir"` plus a filename-safe `study_name`
  and writes a JSON manifest containing native N4MOPT checkpoint bytes after
  each terminal trial. `resume=True` reloads only a matching optimizer contract
  and treats `n_trials` as the target total trial count, so a checkpoint with one
  completed trial and `n_trials=2` runs one remaining trial. Restored trial rows
  are decoded back to public `TrialResult.params` and ordered canonically by
  numeric trial id; duplicate restored trial ids or ids that are not canonical
  integers fail closed before `TuningResult` construction. Named categorical
  `options` whose optimizer labels differ from their JSON-native public values
  are decoded before publication.
  Restored checkpoint row params must still match the current `tuning.space` keys
  and value domains: edited or incompatible checkpoint keys, categorical choices,
  numeric ranges or numeric steps fail closed before they can contribute
  optimizer history. Restored `COMPLETE` rows must carry a finite numeric score;
  missing, boolean or non-finite scores fail closed instead of becoming complete
  trials with no usable value.
  Restored failed, pruned and cancelled rows keep compact
  `score_extractor="failed"`, `score_extractor="pruned"` or
  `score_extractor="cancelled"` diagnostics for summary cards. Non-terminal
  checkpoint rows such as `RUNNING` fail closed during resume.
  Restored n4m non-`COMPLETE` rows must not carry a final score; failed, pruned
  or cancelled checkpoint rows with scores are rejected as corrupted optimizer
  history.
- **Integrated `run(tuning=...)` + conformal calibration subset.**
  `run(..., engine="dag-ml", tuning={..., "winner": {...}, "calibration": {...}})`
  now chains the projected winner entry into the replayed-array conformal
  surface and returns `TunedSingleEstimatorConformalResult(run, calibrated)`.
  The calibration payload cannot override `calibration_data`; it is derived from
  the winner projection to preserve the explicit tune→refit→calibrate order.
  When `workspace_path` is supplied to `run()`, the same workspace is used by
  default for `tuning.calibration`, so `workspace_conformal_id` can persist the
  calibrated result beside the tuning trace.
- **Explicit scoring identities for native tuning.**
  `tune_single_estimator()` and the public `run(tuning=...)` subset now accept
  row-aligned `score_sample_ids`/`score_groups`/`score_metadata` or equivalent
  `tuning.score_data` keys. Compatible estimators receive those values in
  `predict()` during objective scoring, while sklearn-style estimators without
  those predict kwargs continue to score normally. Winner ids also accept
  `prediction_sample_ids` and `physical_sample_ids` aliases. Tuple datasets in
  the public `run(tuning=...)` subset can now carry fit identities as
  `(X, y, sample_ids, groups, metadata)`, with row-alignment checks and explicit
  rejection of longer ambiguous tuples. `tuning.score_data` now supports the
  analogous tuple form `(X_score, y_score, sample_ids, groups, metadata)` for
  explicit scoring cohorts.
- **Explicit `SpectroDataset` fit-cohort extraction for native tuning.**
  The public `run(tuning=...)` subset now accepts
  `dataset={"dataset": spectro_dataset, "selector": {...}, ...}`. The selector
  is mandatory, bare `SpectroDataset` inputs remain fail-closed, and optional
  `sample_id_column`, `group_column`, and `metadata_columns` transport fit
  identities into the native tuning lane. `tuning.score_data` now supports the
  same explicit `SpectroDataset` mapping form for objective scoring cohorts.
- **DatasetConfigs/path-backed native tuning cohorts.**
  The explicit dataset-backed mapping used by `run(tuning=...)`, `score_data`,
  and `winner` now accepts `DatasetConfigs`, dataset config mappings, and
  config/path strings resolved by existing nirs4all loaders. The source must
  resolve to exactly one dataset and still requires a selector, so fit, scoring,
  and winner cohorts remain explicit.
- **Explicit `SpectroDataset` winner projection for native tuning.**
  `tuning.winner` can now select a `SpectroDataset` cohort with
  `{"dataset": spectro_dataset, "selector": {...}, ...}`. The selected rows
  supply `winner_x`, `winner_y_true`, physical sample ids and optional metadata
  for `RunResult.best` and downstream conformal calibration, while mixed
  `dataset` + explicit `X/y_true` payloads remain fail-closed. Single-target
  `(n, 1)` `SpectroDataset` targets are normalized to one-dimensional
  `winner_y_true` before the conformal contract is applied.
- **Executable example for native tuning + conformal calibration.**
  `examples/user/04_models/U09_native_tuning_conformal.py` demonstrates
  `run(tuning, calibration=...)` over a linear transformer→estimator chain, conformal
  calibration, workspace reload of both artifacts, and
  `predict_calibrated()` on new point predictions. A dedicated integration
  smoke test keeps the documented flow executable. The user guide now includes a
  dedicated native tuning + conformal page with Python syntax, keyword effects,
  workspace CLI commands, and current fail-closed limits.
- **CLI inspection for native tuning and conformal workspace artifacts.**
  `nirs4all workspace tuning list/show` and
  `nirs4all workspace conformal list/show/predict` expose read-only inspection
  and application of persisted `TuningResult` and `CalibratedRunResult`
  records, with `--json` output for CI/release audits. The `show` commands
  reload and verify the stored typed result before printing it; `conformal
  predict` applies the stored calibrator to explicit point predictions without
  modifying the workspace.
- **Single-estimator tuning output can feed conformal calibration.**
  The `RunResult.best` prediction entry produced by
  `tune_single_estimator(..., winner_x=..., winner_y_true=...,
  winner_sample_ids=...)` now has a covered public test path into
  `nirs4all.calibrate(calibration_data=result.best, ...)`, producing conformal
  `PredictResult` intervals for replayed point predictions.
- **Integrated single-estimator tuning + conformal result.**
  `tune_single_estimator(..., calibration={...})` now runs the same conformal
  replayed-array calibration immediately after winner projection and returns a
  `TunedSingleEstimatorConformalResult` carrying both the tuning `RunResult` and
  calibrated prediction result.
- **Transition workspace compatibility and offline conversion guidance.** The Python
  library keeps the transition release compatible with both legacy workspaces and the
  V1 SQLite workspace format. Legacy DuckDB, legacy filesystem-run, and legacy
  prediction-array layouts are detected before use and warn with the concrete
  `nirs4all workspace convert <workspace> --output <workspace-v2> --verify` command
  for a non-mutating migration. Install `nirs4all[transition]` to bundle the
  `nirs4all-tools` converter plus DuckDB/Parquet readers; the original workspace is
  not overwritten by the offline converter. The legacy reader/converter path is scoped
  to the Python transition line and Studio. Other V1 language/package surfaces consume
  the new workspace format only, and a later release will remove the Python legacy
  compatibility layer after the transition window.
- **Transparent legacy fallback when the dag-ml backend is unavailable.** A new narrow
  `DagMlUnavailable` error is raised by a dag-ml-backend preflight when NEITHER mechanism
  is installed (no in-process `dag_ml._dag_ml` extension AND no `dag-ml-cli` binary).
  `run()` catches it (alongside the existing `DagMlUnsupported` / `NotImplementedError`
  coverage-boundary fallback) and re-runs on the legacy engine with a warning — so a
  wheel install missing the native backend degrades gracefully instead of crashing.
  GENUINE dag-ml runtime/operator errors still propagate untouched (never swallowed).

### 🐛 Fixed

- **`RunResult.best_rmse` / `best_r2` / `best_accuracy` now describe the SELECTED model.**
  These scalar shortcuts previously re-ranked predictions independently per metric
  (`get_best(metric="rmse"/"r2"/"accuracy")`), which ranks rows by their *validation*
  score. Under cross-validation the per-metric-best row is often a different CV *fold*
  model than the one selection chose, so the shortcuts could each report a **different
  model**: e.g. `best_r2` returned a ShuffleSplit fold's test R² (0.5426) instead of the
  selected model's (0.5499), and `best_accuracy` returned a non-selected fold's plain
  accuracy instead of the balanced-accuracy-selected model's. All three now read their
  metric from `best` (the selection-metric winner that `best_score` describes), so the
  scalar shortcuts are mutually consistent (for an rmse-selected single model,
  `best_rmse == best_score`). This is a bugfix, not a contract break — but **CV runs where
  a metric's validation-rank differs from the selection rank may now report different
  `best_rmse` / `best_r2` / `best_accuracy` values** (webapp dashboards reading these
  shortcuts may see changed numbers for such runs).

---

## [0.13.0] — 2026-09-03

### Changed

- Keep the public Python runtime legacy-default while constraining the selectable
  native integration to compatible DAG-ML, Core, and Methods release lines.

### Fixed

- Make manual publication workflow runs build-only; PyPI and Docker publication
  now require a GitHub Release whose tag matches the package version.

---

## [0.12.10] — 2026-08-27

### Fixed

- Persist the attested native Methods HPO checkpoint and trial evidence so a
  resume request is validated and restored by DAG-ML rather than reconstructed
  from free-form Python fields.
- Preflight native nested stacking against its partitioned-outer-fold contract;
  resampled outer CV remains on the explicit compatibility boundary instead of
  failing after native execution begins.
- Make the native export boundary strict: legacy refit is available only through
  the explicit compatibility option and is never a silent export fallback.

---

## [0.12.9] — 2026-08-27

### Fixed

- Require DAG-ML 0.3.18 so native stacking uses its attested nested-OOF
  scheduler rather than an unsupported execution path.
- Make the conformance-example subprocess reader explicitly UTF-8 on Windows,
  and update the frozen retrain public signature for its native refit result.

---

## [0.12.8] — 2026-08-27

### Fixed

- Require `dag-ml` 0.3.17 for native Methods Archive V2 replay, preserving
  canonical conformal endpoint closures after save, reload and prediction.

---

## [0.12.7] — 2026-08-27

### Fixed

- Align the published DAG-ML coverage ledger with native classification vote
  aggregation, and make unsupported tutorial pipelines assert their strict,
  no-fallback boundary.

---

## [0.12.6] — 2026-08-27

### Fixed

- Require DAG-ML 0.3.16, which preserves native replay fingerprints across
  package serialization and reload.

---

## [0.12.5] — 2026-08-26

### Fixed

- Reconcile the published compatibility coverage meter with the authoritative
  native/fallback allowlist used by the release gate.

---

## [0.12.4] — 2026-08-26

### Added

- Run shared preprocessing inside a `by_source` native DAG-ML branch, retaining
  the existing legacy fallback for unsupported branch semantics.

---

## [0.12.3] — 2026-08-26

### Fixed

- Synchronize release documentation and citation metadata with the package
  version used by the publication gate.

---

## [0.12.2] — 2026-08-26

### Fixed

- Use the official CPU-only PyTorch wheel on Linux CI runners. The PyPI CUDA/Triton
  wheel could crash during eager optimizer creation although nirs4all does not
  request compilation.
- Preserve process-local differentiable training parameters and route local losses
  through the native DAG-ML training phases.

---

## [0.12.1] — 2026-08-26

### Fixed

- Native Methods ABI checks now accept compatible additive runtime minors, and
  native portable replay requires DAG-ML 0.3.9 so target-free PREDICT preserves
  validated conformal intervals from the source training evidence.

---

## [0.12.0] — 2026-08-07

### ⚙️ Changed

- **`dag-ml` is now a fully selectable execution backend.** Pass `engine="dag-ml"` (or set
  `$N4A_ENGINE=dag-ml`) and `nirs4all.run()` dispatches to the dag-ml backend — the pipeline
  runs natively (Rust) and returns a `RunResult` of dag-ml's native scores. This is the first
  half of the "nirs4all = nirs4all-core aggregate + Python controllers" North Star.
  **The DEFAULT engine stays `legacy`** — the public-maintained nirs4all remains pure-Python by
  default until a planned global refactoring, after which the legacy-DROP cutover makes dag-ml
  the default. (The ADR-17 flip briefly defaulted to dag-ml; it was rolled back to legacy for
  the public version — see `ADR-17_LEGACY_DROP_HANDOFF.md`.) `predict()` / `explain()` /
  `retrain()` preserve their existing public signatures and remain legacy-only for this
  transition release: passing `engine="dag-ml"` through their existing keyword passthrough, or
  setting `$N4A_ENGINE=dag-ml`, fails loudly until native replay/explain/retrain contracts exist.
  `Session.run()` continues to use the session's `PipelineRunner` directly.
- **In-process dag-ml execution is the default mechanism for `engine="dag-ml"`.** The native PyO3
  path runs without the per-call subprocess import tax. An unset `N4A_DAGML_INPROCESS` means
  in-process; set it to one of `0`/`false`/`off` (case-insensitive) to force the subprocess
  (`dag-ml-cli`) path for debugging/isolation.
- **`dag-ml` and `dag-ml-data` are now hard (core) dependencies**, no longer the optional
  `[dagml]` extra (which has been removed). The native backend ships with every install, so the
  dag-ml engine is selectable out of the box.

### ✨ Added

- **Public replayed-array conformal calibration surface.**
  `nirs4all.calibrate()` now supports the narrow V1 split-conformal path for
  already replayed calibration predictions and prediction outputs with explicit
  physical sample ids. Dataset loading and automatic predictor replay for
  calibration fitting remain fail-closed with structured missing-gate errors.
- **Grouped replayed-array conformal calibration.**
  `nirs4all.calibrate(..., group_by=...)` now executes grouped split conformal
  when calibration and prediction rows provide matching group evidence.
  `prediction_groups` and `prediction_metadata` route prediction rows to
  retained group quantiles; missing or unseen groups fail closed without global
  fallback. Filesystem stores, workspace `conformal_results` rows,
  conformal-only `.n4a` bundles and model `.n4a` sidecars preserve
  `group_keys`, `group_calibrators`, row-aligned grouped `qhat` vectors and
  strict non-boolean integer grouped `n_samples` summaries, then revalidate them
  on reload.
- **Joint-max multi-target conformal calibration.**
  `nirs4all.calibrate(..., multi_target="joint_max")` now supports
  two-dimensional replayed-array regression outputs. nirs4all retains one
  score per physical sample, `max(abs(y_true - y_pred))` across target columns,
  materializes intervals with the same shape as `y_pred`, and publishes a
  simultaneous target-vector guarantee.
- **Prediction-entry calibration input.**
  `nirs4all.calibrate(calibration_data=result.best, ...)` now accepts nirs4all
  prediction dictionaries that already contain `y_true`, `y_pred`, and explicit
  physical sample ids. Extra result metadata is ignored; missing IDs remain
  fail-closed.
- **Raw replayed-array calibration aliases.**
  `nirs4all.calibrate(calibration_data={...})` now accepts
  `y_pred_calibration` / `calibration_predictions`, `calibration_sample_ids` /
  `physical_sample_ids`, `calibration_groups`, and `calibration_metadata` in the
  replayed-array mapping form. The runtime canonicalizes exactly one alias per
  field and rejects ambiguous alias collisions before calibration.
- **Conformal calibration alias registry entries.**
  The keyword/effect registry now publishes `calibrate.calibration_data.groups`
  and `calibrate.calibration_data.metadata` with their read-only aliases for
  bindings, docs static exports and future Studio forms. It also publishes
  `calibration_sample_ids` as a read-only alias for
  `calibrate.calibration_data.sample_ids`, matching the runtime and docs.
- **Dataset-backed calibration sample-id aliases.**
  Raw dataset-backed `calibration_data={...}` mappings now accept
  `calibration_sample_ids` alongside `sample_ids`, `physical_sample_ids`, and
  `sample_id_column` for explicit calibration cohort identities. Multiple
  explicit sample-id aliases in one dataset-backed mapping are rejected as
  ambiguous before cohort extraction.
- **Dataset-backed calibration group/metadata aliases.**
  Raw dataset-backed `calibration_data={...}` mappings now accept
  `calibration_groups` and `calibration_metadata` alongside canonical `groups`
  and `metadata`, with ambiguous alias pairs rejected before cohort extraction.
- **Uniform robustness noise scenarios.**
  `prediction_noise` and `spectral_noise` robustness scenarios now accept
  `distribution="uniform"` in addition to `normal`. Uniform noise is centered and
  samples from `[-severity, +severity]`; registry/static exports and typed
  `RobustnessScenarioSpec` validation expose the same vocabulary.
- **Explicit `SpectroDataset` calibration cohorts.**
  `nirs4all.calibrate(calibration_data={"dataset": spectro_dataset,
  "selector": {...}, "y_pred": ...}, ...)` now extracts calibration targets,
  physical sample ids, optional groups and metadata from a selected
  `SpectroDataset` cohort while keeping replayed calibration predictions
  explicit. The replayed calibration predictions may also be supplied through
  the top-level `y_pred_calibration=` argument.
- **DatasetConfigs/path calibration cohorts.**
  The same `calibration_data.dataset` lane now accepts a `DatasetConfigs`
  object, dataset config mapping, or config/path string resolved by existing
  nirs4all dataset loaders. The resolved source must contain exactly one
  dataset and still requires an explicit selector.
- **In-memory predictor replay for calibration cohorts.**
  `calibration_data.predictor` can now replay a sklearn-like in-memory
  predictor on the selected dataset-backed calibration cohort when
  `calibration_data.y_pred` is not supplied. nirs4all forwards selected
  sample ids, groups and metadata to `predict()` when accepted.
- **Saved predictor path replay for calibration cohorts.**
  `calibration_data.predictor_bundle` now routes through public
  `nirs4all.predict()` on the selected dataset-backed calibration `X`, allowing
  explicit saved bundle/config paths to produce calibration predictions.
- **RunResult and workspace-chain replay for calibration cohorts.**
  `calibration_data.predictor_result` now accepts `RunResult.best`-like
  prediction entries, and `calibration_data.predictor_chain_id` replays a stored
  workspace chain when paired with nested `calibration_data.workspace_path`.
  Both routes use public `nirs4all.predict()` on the selected calibration `X`
  and preserve selected sample ids, groups and metadata. `predictor_chain_id`
  and its typed-helper read alias `workspace_chain_id` must now be canonical
  non-empty workspace chain ids without surrounding whitespace or NULs; invalid
  values fail before replay or provenance publication.
- **Physical sample ids are fail-closed before conformal publication.**
  `calibrate(..., calibration_sample_ids=..., prediction_sample_ids=...)` and
  `predict_calibrated(..., prediction_sample_ids=...)` now require canonical
  non-empty strings without surrounding whitespace or NULs. Invalid IDs are
  rejected before conformal prediction rows, intervals or replay provenance are
  published, instead of being cleaned with `strip()`.
  Conformal artifact identity/provenance strings and guarantee-status strings
  now apply the same NUL-byte rejection on direct construction and reload.
- **Grouped conformal labels no longer use implicit stripping.**
  `calibration_groups`, `prediction_groups` and persisted prediction
  `group_keys` now reject whitespace-padded, NUL-containing or non-string labels
  before group quantiles are fitted or selected.
- **Lifecycle registry entries for explicit calibration cohorts.**
  The keyword/effect registry now documents the public
  `calibration_data.dataset`, `selector`, `y_pred`, `sample_ids`,
  `sample_id_column`, `group_column`, and `metadata_columns` keys so generated
  docs and downstream UI forms can distinguish calibration evidence, replayed
  predictions, identities, groups, and audit metadata.
- **Dataset-backed calibration helper payloads are stricter.**
  `ConformalCalibrationData(dataset=..., selector=...)` now rejects selector
  keys that are not canonical non-empty strings, rejects non-JSON-native
  selector values, and requires `include_augmented` to be a boolean before
  publishing the runtime mapping. Raw `calibration_data={...}` mappings now use
  the same selector and `include_augmented` boundary before cohort extraction.
  Dataset-backed calibration column selectors are strict on both the typed
  helper and raw mapping paths: `sample_id_column` and `group_column` must be
  canonical non-empty strings, and `metadata_columns` must be one canonical
  string or a duplicate-free sequence instead of being coerced with `str(...)`.
- **Native tuning contracts are fail-closed on direct construction.**
  `SearchSpaceParameter`, `ParameterPatch`, `OrderedSearchSpaceSpec`,
  `DagMLTuningSpec`, `TrialResult` and `TuningResult` now canonicalize tuning
  paths, reject non-TCV1 values, non-finite scores, boolean integer contract
  fields, duplicate trial ids and params outside `tuning.space` before
  fingerprinting, JSON persistence or summary publication.
  `TuningResult.from_dict()` and `load_json()` now apply the same strict
  `best_value` check, rejecting booleans and numeric strings instead of
  coercing them with `float()`.
  Direct `OrderedSearchSpaceSpec.parameter_patches(...)` calls now reject
  non-string patch keys instead of converting them with `str(...)`; string keys
  still use the documented dotted/double-underscore canonicalization.
  `TuningResult.summary_artifact()` now also rejects non-scalar payloads under
  its whitelisted compact diagnostic keys instead of publishing stringified
  lists or mappings in CI/UI summary cards.
- **Structured passthrough markers are literal.**
  The native linear `run(tuning=...)` subset still accepts `None`, the plain
  `"passthrough"` string and `{"kind": "passthrough"}` for non-final
  preprocessing no-ops, but the structured marker now requires `kind` to be the
  literal string `"passthrough"` instead of accepting host objects via
  `str(...)` coercion.
- **Native optimizer adapter seams are fail-closed on direct construction.**
  `ObjectiveTuningRunResult` now requires a real `TuningResult` and canonical
  optional `tuning_id`; the internal categorical codec now rejects empty or
  duplicate choices, non-native choices without a decoder, mismatched decoder
  keys, duplicate decoded public values and non-TCV1 decoded payloads before
  Optuna/n4m can enqueue or decode categorical trials.
- **Public tuning helper payloads are stricter.**
  `TuningScoreData(dataset=..., selector=...)` and
  `TuningWinner(dataset=..., selector=...)` now reject non-string or
  whitespace-padded selector keys plus non-JSON-native selector values and
  require boolean `include_augmented`;
  `TuningWinner.score` rejects booleans and numeric strings;
  `TuningCalibration.as_predict_result` must be boolean; tuning
  metadata/extra mappings require canonical string keys and strict JSON-native
  finite values before runtime publication. Non-finite numbers, bytes, tuples,
  sets and arbitrary Python objects are rejected instead of being silently
  published. Raw `NativeTuning(score_data={...})`, `winner={...}` and
  `calibration={...}` mappings now enforce the same boundary before `to_dict()`
  can publish them, including rejection of nested `calibration_data`. Raw
  `calibration.coverage`, `method`, `unit`, `workspace_metadata` and
  `workspace_conformal_id` now use the same strict validation and
  canonicalization as the typed `TuningCalibration(...)` helper. Coverage
  values, including every element in multi-coverage lists, must be real numeric
  scalars; numeric strings are rejected instead of being coerced with
  `float(...)`. Top-level
  `NativeTuning` core fields are now validated through the `DagMLTuningSpec`
  contract before publication, so engine/metric/direction strings are
  canonicalized, integer/bool fields reject coercive strings and booleans, and
  optimizer persistence fields must be canonical strings.
  `TuningScoreData.metric`/`score_metric`, raw
  `NativeTuning.score_data.metric`/`score_metric`, `TuningWinner.metric`,
  `dataset_name`, `model_name`, `task_type` and the corresponding raw winner
  aliases now reject non-string, blank and NUL-containing values before
  publication instead of stringifying them; score/winner metrics and task types
  publish lowercase canonical values, while winner dataset/model labels publish
  trimmed strings.
  Dataset-backed tuning `sample_id_column` and `group_column` now require
  canonical non-empty strings, and `metadata_columns` must be one canonical
  string or a duplicate-free sequence of canonical strings; raw
  `NativeTuning.score_data` and `NativeTuning.winner` mappings enforce the same
  rule before publication.
  Tuple/list `NativeTuning.score_data` now validates its 2–5 field arity and
  strict metadata keys and JSON-native metadata values before publication, and
  valid tuple inputs publish as JSON-native lists instead of raw Python tuples.
  Scalar strings, bytes, numbers and arbitrary objects are rejected because
  public `score_data` must be a mapping or tuple/list cohort.
  The keyword registry now publishes the same strict JSON-native finite-value
  schema for tuning metadata, workspace metadata and calibration extras, so
  Studio, forms and bindings can reject non-canonical metadata before calling
  Python helpers.
  Workspace tuning/conformal persistence now applies the same rule when writing
  `tuning_results` and `conformal_results` rows; invalid metadata fails closed
  instead of being serialized through `default=str`. Workspace conformal-row
  metadata is validated before insertion, so invalid application metadata cannot
  bypass reload-time conformal artifact checks via the database row.
  Public conformal result metadata now uses the same strict JSON-native boundary
  in `calibrate(..., result_metadata=...)` and
  `predict_calibrated(..., result_metadata=...)` before generated guarantee
  metadata is merged. The keyword registry publishes both entries with the same
  strict schema, including their effect on calibrated result metadata and
  fingerprints.
  Robustness workspace metadata uses the same strict JSON-native row boundary
  when writing
  `robustness_results`; `save_workspace_robustness_report(...)` and
  `robustness(..., workspace_path=..., workspace_metadata=...)` fail closed on
  non-canonical keys, Python objects, tuples and non-finite numbers before
  persistence.
  `RobustnessReport.metadata`, which enters the report fingerprint and JSON
  artifacts, now applies the same no-stringify key boundary on direct
  construction and reload: non-string or NUL-containing keys and non-TCV1 values
  fail closed instead of being coerced by `to_dict()`.
  `RobustnessScenarioResult.scenario` and `RobustnessSliceResult.slice_key`,
  which feed report JSON, fingerprints, summary rows and tabular exports, now
  use the same strict mapping boundary on direct construction and reload:
  non-string or NUL-containing keys, non-TCV1 values and boolean result
  severities fail closed instead of being stringified into published evidence.
  Prediction workspace publication now applies the same strict JSON-native
  boundary to `workspace_metadata`/`workspace_result_metadata` and
  `save_workspace_predict_result(..., metadata=..., result_metadata=...)`;
  invalid keys, Python objects, tuples and non-finite numbers fail before the
  prediction sidecar is written.
- **Robustness scenario helpers are fail-closed on direct construction.**
  `RobustnessScenarioSpec` now rejects non-string `kind`/`distribution` values,
  boolean or numeric-string severities and non-canonical or NUL-containing
  `extra` keys before `to_dict()` can publish a scenario payload, instead of
  accepting host objects through `str(...)`, coercing `true` to `1.0` or
  converting non-string keys to strings.
- **Raw robustness scenario mappings reject coercive payloads.**
  `robustness.scenarios=[{...}]` now rejects non-string `kind`/`distribution`
  values, non-canonical or NUL-containing mapping keys and boolean or
  numeric-string severities before execution, matching the typed
  `RobustnessScenarioSpec` boundary.
- **Lifecycle registry correction for `predict.coverage`.**
  `predict.coverage` is now marked as partial support, matching the implemented
  calibrated replayed-array result/store/bundle lane and `.n4a` bundles with an
  attached conformal sidecar. If a bundle advertises an invalid `conformal/`
  sidecar, `predict(..., coverage=...)` now fails sidecar validation instead of
  falling back to uncalibrated prediction. A structurally complete sidecar whose
  `calibrated_result.json` has non-empty predictions but no canonical physical
  `sample_ids` is rejected before raw model prediction runs, so invalid
  conformal identity cannot be hidden by a successful uncalibrated replay. Full
  native predictor replay remains planned.
- **Conformal reload identity is fail-closed.**
  Filesystem conformal stores, workspace `conformal_results` rows and `.n4a`
  conformal sidecars now share the same reload contract: a stored
  `calibrated_result.json` whose non-empty prediction cohort lacks canonical
  physical `sample_ids` fails reload. Corrupted workspace conformal rows with
  the same missing prediction identity are rejected by both
  `load_workspace_calibrated_result(...)` and
  `load_workspace_calibrated_predict_result(...)` before a partial
  `CalibratedRunResult` or conformal `PredictResult` can be exposed. Result
  metadata must also be strict JSON-compatible at construction and reload time:
  non-finite floats, Python objects, non-string keys or whitespace-padded keys
  fail closed before fingerprinting or persistence. Nested mapping keys are
  checked the same way, and tuple values are rejected instead of being silently
  coerced into JSON arrays. Conformal calibration cohort rows built directly or
  reloaded from JSON now require a strict non-boolean integer `row_index`,
  canonical non-whitespace `sample_id`, `role` and optional `group`, plus strict
  JSON-native metadata with string keys, before the cohort manifest can be
  fingerprinted. The optional serialized `n_samples` summary must also be a
  strict non-boolean integer matching the row count. Row-aligned calibration
  metadata supplied as either column mappings or per-row mappings uses the same
  strict key rule: non-string or whitespace-padded metadata keys fail before
  manifest JSON coercion. `ConformalCalibrationSpec`
  validates direct construction the same way as
  `parse_conformal_calibration_spec()`: coverage values must be real numeric
  scalars, not booleans or numeric strings, and method, unit, group keys and
  multi-target mode are canonicalized before fingerprinting. Reloaded cohort
  manifest `unit` and calibrated prediction `method`/`unit` payloads must
  already be strings. Serialized method/unit contract fields reject arbitrary
  Python objects instead of accepting their `__str__` output as evidence.
  Conformal numeric arrays (`y_true`, `y_pred`,
  interval bounds and `qhat`) reject boolean payloads instead of coercing them
  to `0.0`/`1.0`, and reject numeric strings such as `"1.0"` instead of parsing
  them as floats. Python-side `from_dict(...)` payloads carrying NumPy boolean
  scalars in serialized scores or quantiles now fail closed the same way.
  Serialized numeric fields also reject NumPy ndarray scalars instead of
  coercing them to JSON numbers.
  Empirical `ConformalMetricSet` diagnostics now fail closed
  before fingerprinting or publication when observed coverage, coverage gap,
  width, interval score or count consistency is non-finite, out of range,
  negative or arithmetically inconsistent; positive infinity remains valid for
  unbounded interval metrics. Direct `ConformalIntervalBlock` and
  `CalibratedPredictionBlock` construction now fails closed for coverage-key
  mismatches, interval shape mismatches, inverted bounds, unsupported
  method/unit values, invalid group-key lengths, and negative or non-row-aligned
  `qhat` values. Direct `SplitConformalCalibrator` construction now validates
  retained residual scores, coverage keys, recomputed quantiles, method and unit
  before `apply()`, so negative scores, edited `qhat` values or unsupported
  vocabulary fail closed instead of materializing invalid intervals. Version
  fields on conformal cohort manifests, calibration artifacts and calibrated
  results are strict integer contract tags: boolean
  `true`/`false` and numeric strings fail closed instead of being coerced to
  schema version `1`. Optional conformal artifact identity strings
  (`target_name`, `predictor_fingerprint`, `calibration_data_fingerprint`) must
  be null or non-empty strings without surrounding whitespace; invalid
  direct-construction and reload payloads fail closed before provenance
  publication. Guarantee metadata string fields (`effective_engine`,
  `requested_engine`, `source_calibrated_result_fingerprint`,
  `invalidation_reasons`) are also strict provenance fields; booleans, objects,
  empty or whitespace-padded values fail closed instead of being stringified, and
  persisted `conformal_guarantee_status.version` must be the strict integer `1`.
  Status `predictor_fingerprint`, `calibration_data_fingerprint`, `guarantee`,
  and `scope` must also match the embedded artifact on construction and reload.
  A persisted status must include the complete generated field set, and `status`
  must be `active` exactly when `invalidation_reasons` is empty, otherwise
  `invalidated`. The generated `limitations` list must also match the embedded
  artifact's guarantee mode exactly; edited, shortened, empty or non-string
  limitation payloads fail closed.
- **Conformal reload intervals are artifact-derived.**
  Stored conformal quantiles must recompute from retained non-negative residual
  scores, and each materialized interval must equal `y_pred ± qhat` for the
  embedded artifact. Filesystem stores, workspace rows and `.n4a` sidecars reject
  edited intervals or quantiles even when the stored JSON has been made
  self-consistent.
- **DAG-ML D10 cache namespace boundary published.**
  Native training/replay objects carrying `cache_namespace_fingerprints` are
  treated as signed DAG-ML control-plane proofs. nirs4all forwards them
  unchanged through the native client; DAG-ML owns validation, namespace-aware
  handle derivation, file-store payload naming and columnar manifest exposure.
  There is no nirs4all keyword for post-signature mutation of these proofs.
- **Native HPO warm-start contract published.**
  `run(tuning=...)` and `NativeTuning` now expose `force_params` as a strict
  HPO contract key for the shared Optuna/n4m `PipelineObjective` lane. It
  enqueues a caller-provided first trial, requires keys to be a subset of
  `tuning.space`, preserves public decoded categorical values in results, and
  fails closed when n4m bindings do not expose native `optimizer.enqueue(...)`.
- **n4m failed-trial reporting is fail-closed.**
  The n4m `PipelineObjective` adapter now requires native bindings to expose
  either `optimizer.tell_result(...)` with a failed trial status or
  `optimizer.tell(...)` before it can preserve `TrialResult(state="FAIL")`
  entries after candidate fit/score errors. Older bindings that cannot report
  failed candidates fail closed instead of silently losing HPO tape evidence.
- **Optuna pruned trials remain distinct in the HPO tape.**
  The shared `PipelineObjective` adapter now preserves
  `optuna.exceptions.TrialPruned` as `TrialResult(state="PRUNED", value=None)`
  with compact diagnostics `score_extractor="pruned"`, and
  `TuningResult.summary_artifact()` counts `PRUNED` separately from `FAIL`.
- **n4m pruned trials use native `TrialStatus.PRUNED` or fail closed.**
  The n4m `PipelineObjective` adapter now preserves shared-objective prune
  exceptions as `TrialResult(state="PRUNED", value=None)` when the installed
  binding exposes `optimizer.tell_result(..., TrialStatus.PRUNED)`. Older
  bindings that cannot record a pruned terminal state fail closed instead of
  rewriting the candidate as `FAIL` or as a worst completed score.
- **Native keyword/effect quick map published.**
  The native tuning/conformal guide now includes a compact integration map that
  links each supported syntax (`run.tuning.space`, `run.tuning.force_params`,
  `run.tuning.score_data`, temporary conformal scoring, final calibration,
  `predict(coverage)`, `robustness`, spectral/OOD replay and the workspace
  `Predictions` bridge) to its runtime effect, published evidence and
  fail-closed boundary. The release audit and extended Python API index point to
  the same map, and document that integrations should use
  `PredictResult.calibration_replay_source`,
  `PredictResult.tuning_calibration_source` and
  `PredictResult.spectral_replay_evidence_status` instead of scraping sidecar
  rows or synthesizing missing spectral replay inputs.
- **Fail-loud conformal guarantee display in `PredictResult`.**
  Conformal `PredictResult` objects now expose materialized interval coverages
  and `conformal_guarantee_status` in the public prediction reference, and their
  string representation reports the guarantee status, effective engine and
  selected coverages instead of making interactive users infer a statistical
  guarantee from interval arrays alone.
- **Top-level keyword/effect registry exports.**
  `nirs4all.get_keyword_registry()` and `nirs4all.keyword_registry_json()` now
  expose the machine-readable keyword/effect registry from the primary Python
  API, so generated docs, Studio/forms and bindings can discover paths,
  schemas, effects, invalidation rules and UI hints without importing private
  pipeline modules. The same document is exportable from CI/build systems with
  `nirs4all keyword-registry --output keyword-registry.json`, and successful
  HTML documentation builds publish `_static/keyword-registry.json` for
  Studio/Web/static consumers. `get_keyword_registry_schema()`,
  `keyword_registry_schema_json()`, `nirs4all keyword-registry --schema`, and
  `_static/keyword-registry.schema.json` provide a JSON Schema for validating
  the published registry. The published JSON payload now has an explicit
  SHA-256 contract test so schema/content drift is visible before release.
- **Audit-only robustness/generalization reports.**
  `nirs4all.robustness()` now exposes the first public robustness surface for
  already replayed `PredictResult` or `CalibratedRunResult` objects. The initial
  `clean_frozen` lane computes point metrics, conformal diagnostics when
  intervals are materialized, and diagnostic metadata slices without perturbing
  spectra, replaying predictors, recalibrating, or refitting. It also supports
  deterministic `prediction_bias`, seeded `prediction_noise`, and explicit
  `X` + `predictor` or `predictor_bundle` spectral stress cells over already
  materialized predictions and intervals. The saved-bundle route replays
  perturbed spectra through public `nirs4all.predict(model=predictor_bundle,
  data={"X": X, "sample_ids": ...}, all_predictions=False)` without refit or
  recalibration, and remains mutually exclusive with in-memory `predictor`.
  Spectral reports now record `metadata["spectral_replay"]` with the replay
  source, saved bundle path when applicable, replay route, and sample-id
  forwarding status, and `RobustnessReport.summary_artifact()` carries that block
  when present for lightweight UI/CI consumers.
  Broader perturbations and modes remain fail-closed.
  Reports support deterministic JSON export/reload with fingerprint
  verification, deterministic Markdown and standalone HTML summaries, and
  reloadable Parquet-directory tabular export with table row counts and
  fingerprints for CI/release artifacts. Public
  helpers now derive degradation rows against a reference scenario and worst
  diagnostic slices for quick robustness triage. `RobustnessReport.summary_rows()`
  now exposes compact per-scenario cards for CI and Studio, Markdown/HTML
  summaries render the same compact scenario section, and the Parquet
  directory export includes the derived `summary` table. `nirs4all
  robustness-report` republishes verified robustness JSON artifacts as JSON,
  Markdown, HTML, or Parquet-directory outputs for CI/release jobs without
  re-running the audit. `RobustnessReport.save_artifacts()` now writes one
  deterministic publication directory with manifest plus JSON, lightweight
  `summary.json`, Markdown, HTML, and Parquet artifacts for CI, release
  automation, bindings, and Studio. The summary payload is also exposed through
  `summary_artifact()`, `to_summary_json()`, `save_summary(...)`, and CLI
  `--format summary`; `get_robustness_summary_schema()` and
  `robustness_summary_schema_json()` publish its JSON Schema for CI, bindings
  and Studio validation, and `nirs4all robustness-summary-schema` exports the
  same schema from CLI. The full bundle is available from `nirs4all
  robustness-report --format artifacts` and `nirs4all workspace robustness export
  --format artifacts`.
  `RobustnessReport.load_artifacts()` reloads these directories and verifies the
  manifest fingerprint, deterministic summary JSON, Markdown/HTML artifacts and
  Parquet table manifest before returning the report. `nirs4all robustness-report`
  now accepts either a verified JSON report or one of these artifact directories
  as input before republishing to any supported output format.
  `save_workspace_robustness_report()` and
  `load_workspace_robustness_report()` persist/reload verified robustness
  reports in the workspace, with `nirs4all workspace robustness list/show/export`
  exposing the same inventory and artifact publication path for CI and future Studio adapters.
  `robustness(workspace_path=..., workspace_robustness_id=...)` can now persist
  the verified report directly after audit computation, and the keyword/effect
  registry documents the workspace persistence keys separately from scientific
  robustness controls. `PredictResult.robustness(...)` and
  `CalibratedRunResult.robustness(...)` provide result-container convenience
  syntax equivalent to `nirs4all.robustness(result, ...)`. Markdown and HTML
  robustness exports now render fail-loud conformal guarantee details when
  present, including requested/effective engine, method, unit, selected and
  calibrated coverages, invalidation reasons and limitations. The lightweight
  robustness `summary.json` artifact and its JSON Schema now also carry optional
  `conformal_guarantee_status` and `spectral_replay`, so CI, bindings and
  Studio cards can display engine, coverage, invalidation state and spectral
  replay provenance without parsing the full report.
  `RobustnessScenarioSpec` is
  now a public typed helper for `robustness(scenarios=...)`, giving Python,
  Studio, forms and bindings a stable constructor plus fail-closed
  `to_dict()` serialization for observed, prediction-bias, prediction-noise
  and spectral audit cells. The machine-readable keyword registry now also
  exposes `robustness.scenarios.kind`, `.severity`, `.distribution`,
  `robustness.X`, `robustness.predictor`, and `robustness.predictor_bundle` so
  generated docs, Studio/forms and bindings can present scenario syntax and
  effects without parsing prose.
- **Lifecycle registry entries for public `run(tuning=...)` runtime keys.**
  The keyword/effect registry now documents `run.tuning.score_data`,
  `winner`, `calibration`, the top-level `run.calibration` alias, workspace ids/metadata, `resume`, and
  `calibration.workspace_conformal_id` with explicit effects and boundaries.
  The entries keep the current completed-result replay distinct from true
  interrupted optimizer checkpoint resume.
- **Compact tuning summary diagnostics.**
  `TuningResult.summary_artifact()` now includes scalar
  `trials[*].diagnostics` fields such as `error_type`, `score_family`,
  `score_extractor`, `search_space_fingerprint` and `tuning_fingerprint`.
  This lets CLI, bindings, CI cards and future Studio panels explain failed or
  conformal-aware trials from the lightweight summary artifact without parsing
  the full HPO tape. Candidate params and raw exception messages stay out of
  the compact summary.
- **Direct workspace prediction-to-`PredictResult` helper.**
  `nirs4all.save_workspace_predict_result(workspace_path, result, ...)`,
  `nirs4all.predict(..., save_to_workspace=True, workspace_result_metadata=...)`,
  `nirs4all.load_workspace_predict_result(workspace_path, prediction_id)` and
  `nirs4all.load_workspace_predict_results(workspace_path, dataset_name=None)`
  now expose the explicit publisher, prediction-time publisher shortcut,
  one-record loader and bulk workspace/store bridges as public APIs. The
  publisher writes `PredictResult` values plus optional executable
  `X`/`spectra` evidence and `result_metadata`; the loaders open the workspace
  with arrays, convert through
  `PredictResult.from_prediction_record()`, and preserve sample ids, model
  metadata, intervals and conformal/tuning/robustness replay provenance for
  notebooks, bindings, CI and Studio. Explicit lower-level workspace
  `prediction_id` values must now be canonical non-empty strings without
  surrounding whitespace or NULs; omitted ids still generate UUIDs, while invalid
  provided ids fail before insertion instead of being ignored or stringified.
- **Direct workspace prediction-to-robustness helper.**
  `nirs4all.robustness_from_workspace_prediction(workspace_path, prediction_id, ...)`
  now loads one stored prediction through the public `PredictResult` bridge,
  delegates to `nirs4all.robustness()`, consumes executable stored `X`/`spectra`
  plus `predictor_bundle` evidence as spectral/OOD defaults, and can persist the
  report back to the workspace linked to the same `prediction_id`.
  The CLI now exposes the same path as
  `nirs4all workspace robustness from-prediction --prediction-id ...`, with
  `--y-true`/`--y-true-json`, `--scenarios-json`, optional slicing metadata,
  `--save-to-workspace`, and the same JSON/summary/Markdown/HTML/Parquet/artifact
  output formats as persisted robustness exports.
- **Executable spectral/OOD evidence publishing through `Predictions`.**
  Store-backed `Predictions.add_prediction(...)` now accepts `X=...`,
  `spectra=...`, and `result_metadata=...` so Python publishers can write
  row-aligned spectral replay arrays and `robustness_evidence` into the
  workspace array sidecar directly. Reloading with `load_arrays=True` restores
  the arrays into `PredictResult.metadata`, and `Predictions.merge_stores(...)`
  preserves the same sidecar evidence during workspace consolidation.
- **Conformal-aware development objective scoring.**
  `run(tuning=...).score_data` can now include an explicit
  `conformal_calibration` cohort and a conformal metric such as
  `conformal_mean_width` or `conformal_interval_score`. Each candidate gets a
  temporary split conformal calibrator for objective scoring only; the final
  `run(..., calibration=...)` result remains derived from the projected winner.
  Trial diagnostics now expose the conformal score family, temporary-calibration
  extractor, and final-calibration boundary for audit/replay.
  The typed Python syntax now includes `TuningConformalScoreCalibration` and
  validates conformal metric/calibration/coverage consistency before execution.
  Its `metadata`/`calibration_metadata` payloads, and raw
  `score_data.conformal_calibration.metadata`, now reject non-string or
  whitespace-padded keys for both column-style and row-style metadata mappings
  before runtime publication.
  The keyword/effect registry now separately documents
  `run.tuning.score_data.conformal_coverage` and its read-only `coverage` alias.
  The U09 runnable example now exercises the typed conformal-aware objective
  scoring syntax before final winner calibration.
- **Tuning cohort metadata keys are strict before publication.**
  `TuningScoreData.metadata`, `TuningWinner.metadata` and their raw
  `NativeTuning.score_data.metadata` / `NativeTuning.winner.metadata` mapping
  forms now reject non-string or whitespace-padded keys for both column-style
  and row-style metadata before runtime publication.
  The public API regression contract now freezes the native tuning/conformal
  exports, `run(tuning=..., calibration=...)`, and `predict(coverage=...)`.
  `tune_single_estimator()` now consumes `NativeTuning(score_data=...)` directly
  for explicit array/tuple scoring cohorts, including typed conformal-aware
  temporary scoring; dataset-backed `score_data` remains routed through
  `run(tuning=...)`.
  Its public call signature is now frozen by the API regression contract.
  The same contract now also guards the result accessors consumed by downstream
  integrations: `RunResult.tuning_*` and `PredictResult` interval/guarantee
  helpers.
  The native tuning/conformal guide now shows those public accessors directly,
  so downstream code can avoid private fields and serialized JSON layouts.
  The regression contract also freezes the public conformal/robustness function
  signatures: calibration, calibrated prediction, metrics, robustness reports,
  bundle helpers and workspace save/load helpers.
  The same contract now guards the public member surface of typed tuning helpers
  and robustness report containers.
  It also snapshots typed tuning helper serialization (`to_dict()`), including
  conformal-aware scoring and dataset-backed score/winner payloads used by
  downstream forms and bindings.
  `TunedSingleEstimatorConformalResult` now proxies `tuning_best_params` and
  `tuning_best_value` in addition to `tuning_result` and `tuning_id`, so callers
  can inspect the composite tuned+calibrated result without reaching through
  `result.run` for the common tuning evidence.
  `CalibratedRunResult` and `ConformalMetricSet` are now exported from both
  `nirs4all` and `nirs4all.api`, matching the public function annotations and
  documentation for conformal calibration and diagnostics.
  Their public serialization is now covered by the API regression contract:
  `ConformalMetricSet.to_dict()` is snapshotted and `CalibratedRunResult`
  JSON round-trip plus artifact/prediction/guarantee fields are guarded.
  File-oriented conformal helpers now advertise `Path` support in their public
  signatures (`load_calibrated_result`, `export_calibrated_result`,
  `attach_calibrated_result_to_bundle`), matching the runtime behavior tested by
  the calibration suite.
  `calibrate(store_path=..., bundle_path=...)` now also advertises `Path`
  support in its public signature, and the persistence/export tests exercise
  direct `Path` inputs.
  `RobustnessReport.to_dict()` serialization is now covered by the API
  regression contract with a deterministic audit-only report snapshot and JSON
  round-trip, protecting publication artifacts consumed by CI, docs and Studio.
  Artifact container method signatures for conformal and robustness outputs are
  now frozen as public contracts, including JSON/Markdown/HTML/Parquet save/load
  methods used by release automation.
  The native tuning/conformal guide now documents the public result containers
  importable from `nirs4all`: `TunedSingleEstimatorConformalResult`,
  `CalibratedRunResult`, `ConformalMetricSet`, and `RobustnessReport`, including
  their intended accessor/export roles for Python users, CI, Studio and
  bindings.
  `calibrate(calibration_data=(y_true, y_pred, sample_ids, groups, metadata),
  ...)` now accepts a compact replayed-array tuple form with fail-closed arity,
  matching the explicit tuple conventions used by native tuning cohorts while
  still requiring physical calibration sample ids.
  `ConformalCalibrationData` is now exported as a typed helper for
  `calibrate(calibration_data=...)`, covering replayed-array evidence and
  selected dataset-backed calibration cohorts without widening the runtime
  subset. The typed helper now has execution coverage for explicit
  dataset-backed replay lanes (`y_pred`, in-memory `predictor`,
  `predictor_bundle`, `predictor_result`, and `predictor_chain_id` with
  `workspace_path`), including identity/metadata transport and fail-closed
  ambiguity checks. The public `calibrate()` signature now advertises the typed
  helper, mapping, tuple and `PredictResult` calibration evidence forms.
  The U09 executable example now smoke-tests the standalone
  `ConformalCalibrationData` path alongside the integrated
  `run(tuning=..., calibration=...)` workflow.
  The manual module-level API and public-interface reference now list the native
  conformal, robustness and tuning entry points instead of leaving them only in
  the specialized guide.
- **Prediction interval transport in `PredictResult`.**
  `PredictResult` now accepts optional materialized interval blocks, exposes
  `interval(coverage)` / `interval_coverages`, and includes lower/upper interval
  columns in `to_dataframe()`. `nirs4all.calibrate(..., as_predict_result=True)`
  returns this prediction container for the replayed-array conformal surface.
- **Fail-loud conformal guarantee metadata.**
  `CalibratedRunResult.conformal_guarantee_status` and
  `PredictResult.conformal_guarantee_status` now expose the requested/effective
  conformal engine, method, unit, calibrated and selected coverages,
  fingerprints, limitations, and invalidation reasons. `predict(...,
  coverage=...)` updates the selected coverage metadata without recalibrating.
- **Internal filesystem store for conformal calibration results.**
  `nirs4all.pipeline.dagml.conformal_store` persists calibrated replayed-array
  results as a verified directory containing manifest, artifact, and result JSON
  files. Loading checks manifest/result/artifact fingerprints and refuses
  mismatched artifacts. The public replayed-array surface can write the same
  layout with `nirs4all.calibrate(..., store_path=...)` and reload it with
  `nirs4all.load_calibrated_result(path)`.
- **Workspace persistence for conformal calibration results.**
  Workspace schema v3 adds a `conformal_results` table. `nirs4all.calibrate(...,
  workspace_path=..., workspace_conformal_id=...)`,
  `nirs4all.save_workspace_calibrated_result(...)`, and
  `nirs4all.load_workspace_calibrated_result(...)` persist and reload the same
  verified conformal artifact/result JSON from the nirs4all SQLite workspace.
- **Portable `.n4a` archives for calibrated replayed-array results.**
  `nirs4all.calibrate(..., bundle_path="result.n4a")` and
  `nirs4all.export_calibrated_result(result, "result.n4a")` package the verified
  conformal store into a reloadable archive. These bundles contain the conformal
  result/artifact, not yet the predictor/model artifact.
- **Reusing conformal calibrators for new point predictions.**
  `nirs4all.predict_calibrated(result_or_path, y_pred=..., prediction_sample_ids=...)`
  applies a saved replayed-array calibrator to already computed point
  predictions and returns either `PredictResult` with intervals or
  `CalibratedRunResult`.
- **`predict()` bridge for calibrated replayed arrays.**
  `nirs4all.predict(model=calibrated_result_or_path, data={"y_pred": ..., "sample_ids": ...}, coverage=...)`
  now routes to the same conformal replayed-array surface and selects only
  already materialized coverages.
- **Prediction coverage selector validation.**
  `predict(..., coverage=...)` now rejects empty, duplicate, non-finite, or
  out-of-range coverage selectors before selecting calibrated intervals,
  matching the keyword registry schema.
- **Conformal sidecars for existing model `.n4a` bundles.**
  `nirs4all.attach_calibrated_result_to_bundle(model_bundle, calibrated, output_path=...)`
  copies a model bundle and adds the verified `conformal/` sidecar. When such a
  bundle is passed to `nirs4all.predict(..., data={"X": ..., "sample_ids": ...},
  coverage=...)`, nirs4all replays the model bundle first and then applies the
  attached conformal intervals.
- **Empirical conformal diagnostics.**
  `nirs4all.conformal_metrics(result_or_path, y_true=...)` computes observed
  coverage, coverage gap, interval width, interval score, and miss counts for
  already materialized conformal intervals. These metrics are diagnostics on the
  supplied cohort and do not recalibrate or renew a guarantee. Metric payloads
  are validated at construction: observed coverage must match the covered count,
  coverage gap must match `observed_coverage - coverage`, and width/score
  diagnostics must be non-negative or positive infinity for unbounded intervals.
  The underlying prediction/interval blocks also validate coverage keys, shapes,
  method/unit vocabulary, group-key lengths, interval bounds and `qhat` alignment
  before metrics can be evaluated or serialized. Version fields on conformal
  cohort manifests, calibration artifacts and calibrated results reject boolean
  or numeric-string payloads instead of coercing them to schema version `1`.
  Optional artifact identity strings reject empty, non-string or
  whitespace-padded values on construction and reload. Guarantee metadata rejects
  coerced engines, source fingerprints, invalidation reasons and boolean versions
  before conversion to `PredictResult`, and stale predictor/data fingerprints,
  guarantee names or scopes no longer survive reload. Partial or internally
  incoherent guarantee-status payloads also fail closed.
- **Versioned lifecycle keyword/effect registry.**
  `nirs4all.pipeline.get_keyword_registry()` and `keyword_registry_json()` expose a
  deterministic, machine-readable description of current and planned tuning,
  training, calibration, prediction, and robustness syntax. Each entry records
  data reads, state changes, calibration invalidation, per-engine support,
  read-only aliases, documentation anchors, and Studio form hints. The pipeline
  reference renders the same registry and clearly distinguishes implemented,
  partial, and planned surfaces; the registry does not dispatch runtime behavior.
- **Workspace persistence for native tuning results.**
  Workspace schema v4 adds a `tuning_results` table. `WorkspaceStore` now
  persists verified `TuningResult` JSON with contract/result fingerprints, and
  `nirs4all.save_workspace_tuning_result(...)` /
  `nirs4all.load_workspace_tuning_result(...)` expose the round-trip for
  already-produced native tuning results. The internal
  `run_pipeline_objective_tuning(..., workspace_path=...)` seam also stores the
  completed tuning result before terminal refit, preserving the HPO evidence
  tape if refit fails later.
- **RunResult carrier for native tuning evidence.**
  `RunResult` now exposes `tuning_result`, `tuning_id`,
  `tuning_best_params`, and `tuning_best_value` when a native tuning trace is
  attached. The internal
  `project_objective_tuning_to_run_result()` seam projects an
  `ObjectiveTuningRunResult` into that carrier without fabricating prediction
  rows or test scores by default. When callers provide explicit `winner_x`,
  `winner_score`, and `winner_metric`, the same seam now projects a refit
  winner prediction row while treating the score as externally supplied
  evaluation evidence. Public `run(tuning=...)` compiler/wiring remains a
  separate gate.
- **Single-estimator and linear compiler seam for native tuning objectives.**
  `nirs4all.pipeline.dagml.pipeline_objective_compiler.compile_pipeline_objective()`
  now compiles the narrow supported shapes `estimator`, `[estimator]`,
  `{"model": estimator}`, `[{"model": estimator}]`, and linear
  transformer→estimator chains into the shared `PipelineObjective`. Broader
  pipeline syntax remains fail-closed until the public `run(tuning=...)`
  compiler is complete.
- **Prediction-based score extractor for native tuning objectives.**
  `make_prediction_score_extractor(metric, X_score, y_score)` now provides a
  standard `PipelineObjective` scorer that evaluates `predict(X_score)` against
  an explicit score cohort. This removes the need for ad hoc
  `training_result_` callbacks in the internal linear tuning lane while
  keeping data splitting explicit.
- **Linear compile→tune→refit→RunResult orchestration seam.**
  `run_single_estimator_tuning_to_run_result()` stitches the narrow compiler,
  optimizer adapters, optional workspace persistence, terminal refit, and
  `RunResult` projection into one internal path. It supports either one final
  estimator or a linear transformer→estimator chain. Winner prediction
  projection still requires explicit caller-provided
  `winner_score`/`winner_metric`; the helper does not convert development
  objective values into test scores.
- **Python API for the native single-estimator/linear tuning lane.**
  `nirs4all.tune_single_estimator(...)` exposes the implemented native
  single-estimator and linear transformer→estimator lane through the public
  Python package. It requires explicit scoring via `X_score`/`y_score` or a
  custom `score_extractor`, supports workspace tuning-result persistence, and
  returns a `RunResult` with attached tuning evidence.
- **First executable `run(tuning=...)` subset.**
  `nirs4all.run(..., engine="dag-ml", tuning={...})` now executes the same
  native lane for explicit array datasets when `tuning.score_data` is supplied.
  The subset now accepts both single-estimator pipelines and linear
  transformer→estimator chains with parameter paths such as `model.alpha` or
  `scale.factor`. String `transform` and final `model` mappings can now use
  explicit `sklearn.*` import paths with constructor `params`, e.g.
  `{"transform": "sklearn.preprocessing.StandardScaler", "params":
  {"with_mean": false}}` or `{"model": "sklearn.linear_model.Ridge", "params":
  {"fit_intercept": false}}`, while short aliases and arbitrary imports remain
  fail-closed. Constructor `params` must now use canonical string keys and
  TCV1-compatible JSON-native values before import or instantiation.
  Unsupported runtime keys, legacy-engine tuning, dataset loaders, splitters,
  branches and non-linear preprocessing graphs remain fail-closed.
- **Typed Python helpers for public native tuning syntax.**
  `NativeTuning`, `TuningScoreData`, `TuningWinner`, and `TuningCalibration`
  now provide an explicit object syntax for the same public `run(tuning=...)`
  subset. The helpers normalize to the existing mapping form, expose
  `NativeTuning.to_tuning_spec()` for the deterministic optimizer contract, and
  keep runtime-only blocks such as scoring, winner projection, calibration and
  workspace ids outside the tuning fingerprint.
- **Workspace persistence for public `run(tuning=...)` subset.**
  The single-estimator/linear array subset now honors `workspace_path` plus
  `tuning.workspace_tuning_id` / `tuning.workspace_metadata`, persisting the
  completed `TuningResult` before terminal refit and exposing the id on
  `RunResult.tuning_id`. Workspace tuning ids supplied through
  `NativeTuning.workspace_tuning_id`, the raw `tuning_id` alias,
  `save_workspace_tuning_result(..., tuning_id=...)` or the internal objective
  persistence path must now be canonical non-empty strings without surrounding
  whitespace or NULs; omit the id to request an auto-generated UUID.
  Workspace conformal ids and robustness ids now follow the same rule through
  `calibrate(..., workspace_conformal_id=...)`,
  `save_workspace_calibrated_result(..., conformal_id=...)`,
  `robustness(..., workspace_robustness_id=...)` and
  `save_workspace_robustness_report(..., robustness_id=...)`.
  Optional workspace link ids stored beside tuning, conformal and robustness
  rows, including `run_id`, `pipeline_id`, `chain_id`, source `prediction_id`
  and source `conformal_id`, are now validated with the same strict boundary
  instead of being inserted after host-side coercion.
- **Idempotent resume for public `run(tuning=...)` subset.**
  `run(..., engine="dag-ml", tuning={..., "resume": True})` can now reload a
  completed workspace `TuningResult` for the single-estimator/linear array subset when
  `workspace_path` and `tuning.workspace_tuning_id` are supplied. The resume bit
  is treated as operational metadata for contract matching, optimizer-driving is
  skipped, and the call performs only terminal refit/projection. Broader
  pipeline shapes remain fail-closed; n4m optimizer-state resume in the shared
  objective seam is now covered by the N4MOPT checkpoint path below.
- **Optuna storage resume reconstructs compact trial diagnostics.**
  Trials already present in a storage-backed Optuna study no longer fall back to
  metric/direction-only diagnostics when `resume=True`: completed rows use
  `score_extractor="optuna_storage"`, failed rows use
  `score_extractor="failed"` and pruned rows use `score_extractor="pruned"` in
  `TuningResult.trials` and summary artifacts. Resume also fails closed before
  optimizer execution if existing materialized trial params do not match the
  current `tuning.space` keys, preventing a persisted study from mixing
  incompatible search spaces under the same `study_name`/`storage`. Existing
  categorical values must also remain present in the current choices for their
  key, so removed or renamed choices fail closed before optimizer execution.
  Existing numeric values must also remain inside the current range for their
  key, so narrowed ranges that exclude stored trials fail closed before optimizer
  execution. If the current numeric space declares a `step`, stored values must
  also lie on that grid. During storage-backed resume, `n_trials` is now treated
  as the target total trial count instead of an unconditional number of
  additional trials. New storage-backed studies persist nirs4all
  `study.user_attrs` for format, schema version, optimizer contract fingerprint
  and search-space fingerprint; non-empty studies missing those attrs or
  carrying mismatched fingerprints fail closed during resume.
  Restored Optuna `COMPLETE` rows must carry a finite numeric value; missing or
  non-finite storage values fail closed instead of becoming completed trials
  with no usable objective value.
  Restored non-`COMPLETE` rows must not carry a final storage value; failed,
  pruned or in-flight rows with final values are rejected as corrupted optimizer
  history.
  Restored `RUNNING` rows fail closed during resume because interrupted active
  trials cannot be safely recovered into a terminal HPO tape.
  Restored terminal Optuna rows must keep exactly the current `tuning.space`
  parameter keys when the search space is non-empty; rows whose stored parameter
  table was removed fail closed instead of becoming completed trials with empty
  public params.
  Restored queued Optuna `WAITING` rows that already carry materialized params
  or `fixed_params` must also satisfy the current `tuning.space`; incompatible
  values are rejected before Optuna can consume them.
  Restored Optuna trial numbers must be canonical unique integers; corrupt
  storage that yields non-integer or duplicate trial numbers fails closed before
  the HPO tape is projected.
- **n4m optimizer checkpoints are resumable in the shared objective seam.**
  The n4m `PipelineObjective` adapter now accepts
  `storage="file:///absolute/checkpoint-dir"` plus a filename-safe `study_name`
  and writes a JSON manifest containing native N4MOPT checkpoint bytes after
  each terminal trial. `resume=True` reloads only a matching optimizer contract
  and treats `n_trials` as the target total trial count, so a checkpoint with one
  completed trial and `n_trials=2` runs one remaining trial. Restored trial rows
  are decoded back to public `TrialResult.params` and ordered canonically by
  numeric trial id; duplicate restored trial ids or ids that are not canonical
  integers fail closed before `TuningResult` construction. Named categorical
  `options` whose optimizer labels differ from their JSON-native public values
  are decoded before publication.
  Restored checkpoint row params must still match the current `tuning.space` keys
  and value domains: edited or incompatible checkpoint keys, categorical choices,
  numeric ranges or numeric steps fail closed before they can contribute
  optimizer history. Restored `COMPLETE` rows must carry a finite numeric score;
  missing, boolean or non-finite scores fail closed instead of becoming complete
  trials with no usable value.
  Restored failed, pruned and cancelled rows keep compact
  `score_extractor="failed"`, `score_extractor="pruned"` or
  `score_extractor="cancelled"` diagnostics for summary cards. Non-terminal
  checkpoint rows such as `RUNNING` fail closed during resume.
  Restored n4m non-`COMPLETE` rows must not carry a final score; failed, pruned
  or cancelled checkpoint rows with scores are rejected as corrupted optimizer
  history.
- **Integrated `run(tuning=...)` + conformal calibration subset.**
  `run(..., engine="dag-ml", tuning={..., "winner": {...}, "calibration": {...}})`
  now chains the projected winner entry into the replayed-array conformal
  surface and returns `TunedSingleEstimatorConformalResult(run, calibrated)`.
  The calibration payload cannot override `calibration_data`; it is derived from
  the winner projection to preserve the explicit tune→refit→calibrate order.
  When `workspace_path` is supplied to `run()`, the same workspace is used by
  default for `tuning.calibration`, so `workspace_conformal_id` can persist the
  calibrated result beside the tuning trace.
- **Explicit scoring identities for native tuning.**
  `tune_single_estimator()` and the public `run(tuning=...)` subset now accept
  row-aligned `score_sample_ids`/`score_groups`/`score_metadata` or equivalent
  `tuning.score_data` keys. Compatible estimators receive those values in
  `predict()` during objective scoring, while sklearn-style estimators without
  those predict kwargs continue to score normally. Winner ids also accept
  `prediction_sample_ids` and `physical_sample_ids` aliases. Tuple datasets in
  the public `run(tuning=...)` subset can now carry fit identities as
  `(X, y, sample_ids, groups, metadata)`, with row-alignment checks and explicit
  rejection of longer ambiguous tuples. `tuning.score_data` now supports the
  analogous tuple form `(X_score, y_score, sample_ids, groups, metadata)` for
  explicit scoring cohorts.
- **Explicit `SpectroDataset` fit-cohort extraction for native tuning.**
  The public `run(tuning=...)` subset now accepts
  `dataset={"dataset": spectro_dataset, "selector": {...}, ...}`. The selector
  is mandatory, bare `SpectroDataset` inputs remain fail-closed, and optional
  `sample_id_column`, `group_column`, and `metadata_columns` transport fit
  identities into the native tuning lane. `tuning.score_data` now supports the
  same explicit `SpectroDataset` mapping form for objective scoring cohorts.
- **DatasetConfigs/path-backed native tuning cohorts.**
  The explicit dataset-backed mapping used by `run(tuning=...)`, `score_data`,
  and `winner` now accepts `DatasetConfigs`, dataset config mappings, and
  config/path strings resolved by existing nirs4all loaders. The source must
  resolve to exactly one dataset and still requires a selector, so fit, scoring,
  and winner cohorts remain explicit.
- **Explicit `SpectroDataset` winner projection for native tuning.**
  `tuning.winner` can now select a `SpectroDataset` cohort with
  `{"dataset": spectro_dataset, "selector": {...}, ...}`. The selected rows
  supply `winner_x`, `winner_y_true`, physical sample ids and optional metadata
  for `RunResult.best` and downstream conformal calibration, while mixed
  `dataset` + explicit `X/y_true` payloads remain fail-closed. Single-target
  `(n, 1)` `SpectroDataset` targets are normalized to one-dimensional
  `winner_y_true` before the conformal contract is applied.
- **Executable example for native tuning + conformal calibration.**
  `examples/user/04_models/U09_native_tuning_conformal.py` demonstrates
  `run(tuning, calibration=...)` over a linear transformer→estimator chain, conformal
  calibration, workspace reload of both artifacts, and
  `predict_calibrated()` on new point predictions. A dedicated integration
  smoke test keeps the documented flow executable. The user guide now includes a
  dedicated native tuning + conformal page with Python syntax, keyword effects,
  workspace CLI commands, and current fail-closed limits.
- **CLI inspection for native tuning and conformal workspace artifacts.**
  `nirs4all workspace tuning list/show` and
  `nirs4all workspace conformal list/show/predict` expose read-only inspection
  and application of persisted `TuningResult` and `CalibratedRunResult`
  records, with `--json` output for CI/release audits. The `show` commands
  reload and verify the stored typed result before printing it; `conformal
  predict` applies the stored calibrator to explicit point predictions without
  modifying the workspace.
- **Single-estimator tuning output can feed conformal calibration.**
  The `RunResult.best` prediction entry produced by
  `tune_single_estimator(..., winner_x=..., winner_y_true=...,
  winner_sample_ids=...)` now has a covered public test path into
  `nirs4all.calibrate(calibration_data=result.best, ...)`, producing conformal
  `PredictResult` intervals for replayed point predictions.
- **Integrated single-estimator tuning + conformal result.**
  `tune_single_estimator(..., calibration={...})` now runs the same conformal
  replayed-array calibration immediately after winner projection and returns a
  `TunedSingleEstimatorConformalResult` carrying both the tuning `RunResult` and
  calibrated prediction result.
- **Transition workspace compatibility and offline conversion guidance.** The Python
  library keeps the transition release compatible with both legacy workspaces and the
  V1 SQLite workspace format. Legacy DuckDB, legacy filesystem-run, and legacy
  prediction-array layouts are detected before use and warn with the concrete
  `nirs4all workspace convert <workspace> --output <workspace-v2> --verify` command
  for a non-mutating migration. Install `nirs4all[transition]` to bundle the
  `nirs4all-tools` converter plus DuckDB/Parquet readers; the original workspace is
  not overwritten by the offline converter. The legacy reader/converter path is scoped
  to the Python transition line and Studio. Other V1 language/package surfaces consume
  the new workspace format only, and a later release will remove the Python legacy
  compatibility layer after the transition window.
- **Transparent legacy fallback when the dag-ml backend is unavailable.** A new narrow
  `DagMlUnavailable` error is raised by a dag-ml-backend preflight when NEITHER mechanism
  is installed (no in-process `dag_ml._dag_ml` extension AND no `dag-ml-cli` binary).
  `run()` catches it (alongside the existing `DagMlUnsupported` / `NotImplementedError`
  coverage-boundary fallback) and re-runs on the legacy engine with a warning — so a
  wheel install missing the native backend degrades gracefully instead of crashing.
  GENUINE dag-ml runtime/operator errors still propagate untouched (never swallowed).

### 🐛 Fixed

- **`RunResult.best_rmse` / `best_r2` / `best_accuracy` now describe the SELECTED model.**
  These scalar shortcuts previously re-ranked predictions independently per metric
  (`get_best(metric="rmse"/"r2"/"accuracy")`), which ranks rows by their *validation*
  score. Under cross-validation the per-metric-best row is often a different CV *fold*
  model than the one selection chose, so the shortcuts could each report a **different
  model**: e.g. `best_r2` returned a ShuffleSplit fold's test R² (0.5426) instead of the
  selected model's (0.5499), and `best_accuracy` returned a non-selected fold's plain
  accuracy instead of the balanced-accuracy-selected model's. All three now read their
  metric from `best` (the selection-metric winner that `best_score` describes), so the
  scalar shortcuts are mutually consistent (for an rmse-selected single model,
  `best_rmse == best_score`). This is a bugfix, not a contract break — but **CV runs where
  a metric's validation-rank differs from the selection rank may now report different
  `best_rmse` / `best_r2` / `best_accuracy` values** (webapp dashboards reading these
  shortcuts may see changed numbers for such runs).

## [0.10.3] - Release metadata and 0.10.2 hardening - 2026-06-29

### Highlights

Patch release used for the CILS article archive. It preserves the 0.10.x public
API while bundling the post-0.10.2 hardening commits used by the manuscript
reproducibility replay.

### Added

- `nirs4all.data.selection.sampling` with random, stratified and k-means-based
  index-selection helpers for subset and preview workflows.

### Fixed

- Raised NumPy and scientific dependency floors to the versions required by the
  current PLS stack.
- Avoid retaining workspace stores at interpreter exit.
- Updated example plotting code for the supported Matplotlib colormap API.
- Synced release-facing documentation, conda metadata and version guardrails.

---

## [0.10.0] - Heterogeneous source repetitions - 2026-06-13

### 🎯 Highlights

Minor release for the experimental relation pipeline: nirs4all can now model
heterogeneous multisource repetitions where each physical sample has different
source-specific repetition counts, for example `MIR=2`, `RAMAN=3`, `NIRS=2`.
The legacy `repetition=` path remains unchanged; relation-aware workflows opt in
explicitly through `experimental_relation_pipeline`.

### ✨ Added

- **Data relation contracts**: `RepetitionSpec`, normalized relation tables,
  `RawMultiSourceDataset`, explicit representation plans, relation fingerprints,
  and replay manifests.
- **Representation materialization**: `per_source_aggregate`,
  `per_source_observation`, `sample_aggregate`, fixed/padded stack modes, and
  bounded cartesian materializations including train-only augmentation.
- **Pipeline integration**: `rep_fusion` as the explicit boundary from ragged
  source staging to model matrices, relation-aware guards for merge/stacking,
  sample-level reducers, fit-influence policy handling, bundle replay, and
  prediction/explainability lineage accessors.
- **Examples and docs**: heterogeneous relation YAML examples, mirrored sample
  configs, fixture CSVs, an RTD user guide page, and a step-by-step RTD tutorial.

### 🛡️ Changed

- Ambiguous heterogeneous multisource inputs that would previously be silently
  treated as positionally aligned are rejected with explicit relation errors.
- Relation-aware runs persist representation, reducer, missingness,
  fit-influence, and feature-lineage contracts so exported bundles can replay
  prediction materialization safely.

### 🧪 Tests

- Added unit, integration, regression, bundle, storage, API, and example-contract
  coverage for relation materialization, replay, guardrails, fit influence,
  prediction provenance, and docs/example contracts.
- Full validation before release: `7638 passed, 13 skipped`.

---


## [0.9.4] - Slim core (optional viz/explain extras) - 2026-06-11

### 🎯 Highlights

Dependency-only release — **no API change** (the 0.9.x contracts hold). The default
`pip install nirs4all` no longer pulls matplotlib, seaborn, shap or umap-learn: shap
and umap dragged numba + llvmlite (~170 MB) into every install, yet they are only
needed for optional features. `import nirs4all` and all core (non-plotting,
non-SHAP) workflows are unaffected — the heavy imports were already lazy.

### ♻️ Changed

- `matplotlib` moved to a new `viz` extra; `shap` moved to a new `explain` extra
  (which also carries matplotlib, since the SHAP analysis module renders with it).
  Both are included in `all` / `all-gpu`. Get plotting + SHAP with
  `pip install nirs4all[viz,explain]`.

### 🗑️ Removed

- `umap-learn` and `seaborn` were unused inside the package (0 functional imports)
  and are dropped from the core dependencies (no extra). `installation_test` no
  longer reports matplotlib / seaborn / shap as required dependencies.

---

## [0.9.3] - Studio Boundary APIs - 2026-06-06

### 🎯 Highlights

Additive release — **no breaking change** (the 0.9.x stable contracts hold). Eight public APIs
requested by the nirs4all-studio tech-debt closeout, so UIs stop re-implementing library
semantics in their HTTP layers.

### ✨ Added

- **Storage**: `WorkspaceStore.count_chain_summaries()` (COUNT with the same filters as
  `query_chain_summaries`) and `offset` + list-valued filters on `query_top_chains` /
  `query_top_aggregated_predictions` — SQL-side ranking pagination for result browsers.
- **Data**: `nirs4all.data.repetition_detection` — bio-sample/replicate grouping from metadata
  columns (`auto_detect_repetition_column`) or sample-id naming conventions
  (`detect_repetition_groups`).
- **Data**: `SpectroDataset.describe()` — one-call JSON-safe structural summary (sizes, sources,
  task type, signal types, metadata columns, target presence).
- **Analysis**: `nirs4all.pipeline.analysis.model_diagnostics` — bias-variance decomposition over
  repeated CV predictions, normalized robustness axes, learning-curve aggregation.
- **Analysis**: `nirs4all.pipeline.analysis.shape_inference` — pre-fit operator output-shape
  rules (`infer_output_shape`) + the dimension-bound parameter taxonomy, for editor-time shape
  propagation.
- **Analysis**: `nirs4all.pipeline.analysis.splitter_config` — recover the CV setup
  (`extract_splitter_config`) from a stored pipeline `expanded_config`, with the step parser's
  repr-skip rule.
- **Pipeline**: cooperative run cancellation — `should_stop: Callable[[], bool]` on
  `PipelineRunner`/`PipelineOrchestrator`/`nirs4all.run()`, polled at dataset/variant/refit
  boundaries; aborts with the new `RunCancelledError` and the store run is marked failed.

### 🧪 Tests

53 new tests across the eight APIs; full unit tier green.

## [0.9.2] - Storage Crash Safety, Lighter Imports & Debt Cleanup - 2026-06-05

### 🎯 Highlights

Internal-quality release — **no public-API change** (the 0.9.x stable contracts hold). The workspace storage layer is now crash-safe across its three stores (SQLite / Parquet arrays / artifacts), `import nirs4all` is dramatically lighter, and a large technical-debt campaign removed ~17k LOC of dead code with zero behavior regression.

### 🛡️ Storage crash safety (workspace)

- **Delete ordering**: SQLite metadata is deleted before array tombstones are written — a crash mid-delete can only orphan arrays (harmless, reclaimable), never leave live metadata pointing at removable arrays
- **Validated compaction**: tombstones are checked against live SQLite ids before physical removal; a stale tombstone (crash/rollback leftover) can never delete a live prediction's arrays and is dropped instead
- **Atomic flush**: `Predictions.flush()` writes its SQLite rows and Parquet batch inside one transaction (re-entrant `WorkspaceStore.transaction()`); a crash mid-flush rolls the metadata back instead of leaving rows without arrays
- **Inter-process lock**: ArrayStore mutations serialize on an advisory file lock (POSIX `flock` / Windows `msvcrt`), fixing silent last-writer-wins between concurrent processes writing the same workspace
- **Self-healing**: pending tombstones are reconciled on workspace open (gated, validated), and threshold-gated auto-compaction reclaims space after deletes
- `Predictions.clean_dead_links()` now physically reclaims orphaned arrays (previously it only counted them)

### ⚡ Performance

- `import nirs4all` no longer eagerly loads matplotlib, shap, numba or llvmlite — chart and explainability modules import lazily on first use (pinned by a regression test)

### 🐛 Fixes

- Generator: `{"_grid_": {...}, "model": ...}` dict steps were silently dropped — now expanded correctly
- `explain()` on loaded `.n4a` bundles: fixed `step_idx` KeyError
- AOM estimators: scikit-learn ≥ 1.9 compatibility (estimator-type detection via mixin MRO)
- `reset_registry()` clears the controller registry in place (stale-reference bug)
- Same-priority controllers route deterministically (tie-break by class name instead of import order)
- Conda recipe version drift fixed; the recipe now syncs from the single-sourced package version

### 🧹 Internal

- −17,245 LOC of dead/legacy code removed (64 files) with zero behavior regression
- ~30 god-methods decomposed across orchestrator, predictions, merge/branch controllers, executor and storage
- Contract snapshot tests freeze the public API signatures, SQLite schema DDL and `.n4a` manifest format
- SQLite schema version stamped via `PRAGMA user_version` with a forward-incompatibility guard
- Layering fixed: the data layer no longer imports the pipeline layer at runtime (store backend injected at import time)
- Version single-sourced from `nirs4all.__version__` (pyproject reads it dynamically)

### 🧪 Tests

- New crash-injection, validated-compaction, flush-transactionality, process-lock and lazy-import regression suites; full suite green (7171 passed / 0 failed)

---

## [0.9.1] - Pipeline Definition Ergonomics - 2026-04-17

### ✨ Improvements

- **`steps` key alias**: Pipeline definitions accept `{"steps": [...]}` in addition to `{"pipeline": [...]}` for dict-based configs (JSON/YAML and in-code)
- **Batch pipeline detection**: Refined detection so that a single pipeline starting with a nested list step (e.g. `[[...], {...}]`) is no longer misread as a batch of pipelines
- **README**: Clarified nirs4all offerings and documented the stable API contracts introduced in 0.9.0

### 🧪 Tests

- Added coverage for `steps`-key pipeline definitions and nested-list batch detection edge cases

---

## [0.9.0] - Webapp-Ready Release: Stable Signatures & Schemas - 2026-04-16

### 🎯 Highlights

This release marks the first version of `nirs4all` that is **ready for integration with the nirs4all webapp**. Public API signatures (`run`, `predict`, `explain`, `retrain`, `session`, `generate`), result objects (`RunResult`, `PredictResult`, `ExplainResult`), and the workspace storage schemas (`WorkspaceStore` SQLite tables, `ArrayStore` Parquet layout, run manifest structure, `.n4a` bundle format) are now considered stable contracts that the webapp backend can depend on without risk of breaking changes within the 0.9.x line.

### ✅ Stable Contracts for the Webapp

- **Public API signatures**: module-level entry points (`nirs4all.run/predict/explain/retrain/session/generate`) have finalized keyword arguments and return types
- **Result schemas**: `RunResult`, `PredictResult`, and `ExplainResult` expose a locked-in surface (`best_score`, `best_rmse`, `best_r2`, `top(n)`, `export()`) for frontend consumption
- **Workspace schema**: SQLite tables (runs, pipelines, chains, logs, artifacts, predictions metadata) and Parquet array layout are frozen for the 0.9.x series
- **Run manifest**: `dataset_info`, versioning fields, and run identifiers stable for dataset-compatibility checks
- **Bundle format**: `.n4a` export/load contract stable for prediction and retraining workflows

### 🔧 Chores

- Version bumped to 0.9.0 to signal webapp-readiness and schema stability

---

## [0.8.10] - Repetition Aggregation, Grouped Splitters & Storage Refinements - 2026-04-15

### ✨ Improvements

- **Repetition-aggregated predictions**: Added support for storing and retrieving repetition-aggregated prediction scores; database schema updated with aggregation score columns
- **Stable pipeline ordering**: Pipelines are now retained in creation order in `extract_winning_config` and `extract_per_model_configs` for deterministic results
- **Grouped splitters**: Enhanced grouped splitters with explicit error handling and support for tuple groups
- **SPXYGFold capability**: Marked group capability as optional to permit non-grouped usage
- **WorkspaceStore deletion API**: Renamed deletion methods for naming consistency and added prediction-deletion helpers
- **SklearnModelController**: Improved model instance handling and error reporting; added metric normalization

### 🐛 Bug Fixes

- **D04_parallel_branches**: Refactored dataset path handling for portability

### 🧪 Tests

- Extended group-splitting and execution test coverage
- Added tests for model instantiation, prediction deletion, and tuple-group handling

---

## [0.8.9] - Refit Enhancements & Branch Improvements - 2026-04-13

### ✨ Improvements

- **Refit pipeline metadata**: Best chain entries now include `pipeline_id` and `config_name` for better traceability
- **Refit candidate selection**: Improved candidate selection logic to ensure refit pipelines are excluded from CV ranking
- **Branch controller**: Enhanced branch controller with more robust handling and improved internals

### 🧪 Tests

- Added branch controller unit tests
- Added advanced refit, refit executor, and refit infrastructure tests
- Extended stacking refit and parallel execution test coverage

---

## [0.8.8] - PCR Model, score_scope Rename & Operator Refinements - 2026-04-09

### ✨ Improvements

- **New PCR model**: Added `PCR` (Principal Component Regression) under `nirs4all.operators.models.sklearn`, exposed from `operators.models`
- **score_scope rename**: Renamed `score_scope` value from `'final'` to `'refit'` across the codebase (API, executor, orchestrator, resolver, predictions, charts) for consistency with refit semantics; cv-scope value renamed from `'cv'` to `'folds'`
- **XOutlierFilter**: Improved PCA component selection and threshold computation using a chi-squared distribution for better statistical grounding
- **Splitters**: Input-shape-aware handling in splitters to support multi-dimensional feature arrays
- **Operator defaults**: Sensible defaults added for `HighLeverageFilter`, `ResampleTransformer`, `Resampler`, and `RangeDiscretizer` to reduce boilerplate
- **Task-type filtering**: New `PredictionAnalyzer` helper to filter datasets by `task_type`

### 🐛 Bug Fixes

- **PCR**: Fixed type hint in `PCR.fit`
- **Resampler**: Removed unused `crop_mask_` declaration

### 🧪 Tests

- Updated tests to reflect `score_scope='refit'` and cv-scope `'folds'` renames across prediction, ranking, scoring, and aggregation suites

### 🔧 Chores

- **pre-publish script**: Improved error handling during execution
- **Examples & docs**: Updated visualization and cross-validation examples and user guide to use the new `score_scope` values

---

## [0.8.7] - Score Scope Defaults, Aggregation Normalization & Ranking Enhancements - 2026-04-01

### ✨ Improvements

- **Default score_scope changed to 'mix'**: `Predictions.top()` and `Predictions.ranked_scores()` now default to `score_scope='mix'`, returning both refit and CV entries ranked together instead of only refit entries
- **Chart aggregate normalization**: Added `_normalize_aggregate()` to `BaseChart`, resolving `aggregate=True` to the actual repetition column name before passing to rendering methods
- **Prediction ranking and aggregation**: Enhanced prediction ranking with improved score scope handling, better partition-aware display, and more robust aggregation workflows

### 🧪 Tests

- **Score scope and ranking tests**: Updated tests to reflect new `score_scope='mix'` default, added explicit `score_scope='final'` where refit-only behavior is required
- **Aggregation integration tests**: Expanded end-to-end aggregation tests with explicit score scope parameters

### 🔧 Chores

- **Examples updated**: Refreshed visualization and aggregation examples to document score_scope options accurately

---

## [0.8.6] - Prediction Aggregation, Plot Display Lifecycle & Metadata Loading - 2026-04-01

### ✨ Improvements

- **Prediction aggregation defaults**: `PredictionAnalyzer` now infers repetition-based aggregation from prediction context, supports explicit repetition aggregation options, and recalculates display metrics against the effective partition arrays
- **Visualization rendering flow**: Added shared figure lifecycle helpers for display/show/close behavior, opt-in chart saving, and cleaner handling of raw vs aggregated chart variants
- **Task-family-aware charts**: Visualization views now skip incompatible regression/classification chart families more cleanly while preserving task-type filtering

### 🧪 Tests

- **Aggregation and plotting coverage**: Added integration and unit tests for prediction ranking, aggregation analysis, plot visibility flags, and dual raw/aggregated chart outputs
- **SHAP plotting coverage**: Added integration coverage for SHAP visualization behavior

### 🐛 Bug Fixes

- **Metadata NA handling**: `load_XY()` now forces metadata inputs to use `na_policy='ignore'`, preserving metadata rows even when metadata columns contain missing values

### 🔧 Chores

- **Docs and examples**: Refreshed cross-validation docs, example scripts, and developer notes to match the new aggregation and plotting behavior

---

## [0.8.5] - Task Type Filtering, Visualization Improvements & Documentation - 2026-03-31

### ✨ Improvements

- **Task type filtering in visualization charts**: Added `task_type` parameter to Candlestick, Heatmap, Histogram, and TopK Comparison charts with auto-separation of mixed task types
- **Model training parameters**: Updated model training parameters, enhanced prediction handling, and improved error messaging in visualizations
- **Documentation overhaul**: Added comprehensive reference docs for pipeline keywords, models, transforms, splitters, filters, and augmentations

### 🧪 Tests

- **Task type matching tests**: Added tests for task-type matching and filtering in predictions for regression and classification tasks
- **Chart task type tests**: Added tests for task-type auto-separation in visualization charts

### 🐛 Bug Fixes

- **Prediction handling**: Enhanced prediction retrieval and error messaging in visualization components

### 🔧 Chores

- **Docs**: Added new concept guides (augmentation, branching, cross-validation, datasets, generators, pipelines, predictions & deployment)

---

## [0.8.4] - Predictions Metadata, Parquet Schema Alignment & SQLite Migration - 2026-03-27

### ✨ Improvements

- **Per-sample metadata in predictions**: Implement per-sample metadata storage and retrieval in predictions
- **Predictions grouped queries**: Refined prediction retrieval logic for grouped queries; updated chart examples
- **Parquet schema alignment**: Added schema alignment for Parquet tables to handle evolving column sets
- **Augmentation docs**: Updated augmentation module documentation

### 🧪 Tests

- **SQLite migration tests**: Refactored test suite for SQLite migration

### 🐛 Bug Fixes

- **Code quality**: Fixed ruff and mypy errors

### 🔧 Chores

- **CI**: Bump `codecov/codecov-action` from 5 to 6
- **Docs**: Archived docs

---

## [0.8.3] - API Documentation, Bug Fixes & CI Updates - 2026-03-25

### ✨ Improvements

- **Module-level API documentation**: Updated documentation and examples to use the module-level API (`nirs4all.run()`, `nirs4all.predict()`, etc.); added shorthand aliases for transforms

### 🐛 Bug Fixes

- **Repetitions & scores sorting**: Fixed repetition handling and scores sorting issues
- **Confusion matrix balanced_accuracy**: Resolved balanced_accuracy mismatch and regression model filtering in confusion matrix (closes #31, #32)
- **Folder parser file ordering**: Sort files in folder parser for consistent processing order across platforms

### 🔧 Chores

- **CI**: Bump `docker/metadata-action` from 5 to 6; bump GitHub Actions to latest versions

---

## [0.8.2] - DuckDB Stability, Branch/Merge Fixes & Parallel Tests - 2026-02-25

### 🐛 Bug Fixes

#### DuckDB / Storage Stability
- **`WorkspaceStore` atexit handler**: Registers an `atexit` callback to close the DuckDB connection on interpreter shutdown, preventing segfaults when the process exits without an explicit `close()` call
- **`_jittered_delay` return type**: Fixed return type to always be `float`, removing potential `int` return that caused type errors in retry logic

#### Branch / Merge Pipeline Correctness
- **Preserve preprocessing chains after merge** (closes #24): `MergeController.add_merged_features()` was calling `reset_features()` which wiped per-branch preprocessing history from the run summary `Preprocessing` column. Fix builds composite processing names from branch contexts before the reset; added 3 helper methods to `MergeController`, fixed 6 call sites, and removed dead code in `dataset.py`
- **Runner ownership in `RunResult`**: `RunResult` now tracks `WorkspaceStore` ownership so it is closed deterministically when the result object is garbage-collected or used in a `with` block, preventing premature closure when the store is shared across `retrain()` and `session` workflows

### 🧪 Tests

#### Merge Auto-Detection
- **Integration tests** (`test_merge_auto_detect.py`): Validate auto-detect merge strategy selection for duplication and separation branches across common configurations
- **Unit tests** (`test_merge_auto_detect.py`): Cover `MergeController` auto-detect logic for all merge modes

#### Separation Branch Generators
- **Integration tests** (`test_separation_branch_generators.py`): Extensive coverage for generator keywords (`_or_`, `_range_`, `_grid_`, etc.) inside separation branches, including parallelisation scenarios

#### Preprocessing Chain Regression
- **Unit tests** (`test_merge_preprocessing_chain.py`): 13 regression tests ensuring per-branch preprocessing chains survive merge operations

#### Pipeline Config Expansion
- **Unit tests** (`test_pipeline_config_separation_expansion.py`): Verify correct generator expansion for separation branch configs
- **Unit tests** (`test_pipeline_config_separation_gen_keys.py`): Confirm accurate detection of generator usage in separation branches

### 🔧 Improvements

#### Pre-publish Script
- **Parallel example categories** (`pre-publish.sh`): Example categories now run in parallel with per-category log files, reducing total pre-publish validation time

---

## [0.8.1] - DuckDB Resilience, PCA Projections & Sampling - 2026-02-25

### ✨ New Features

#### PCA Projection Utility
- **`nirs4all.analysis.projections`**: New PCA projection module for quick dataset visualization and dimensionality analysis

#### Sampling Functions
- **`nirs4all.data.selection.sampling`**: New sampling utilities for dataset subsampling and selection strategies

#### AOM-PLS Benchmarking Framework
- **`bench/AOM/`**: Next-generation benchmarking framework for AOM-PLS models including DARTS-PLS, MoE-PLS, zero-shot router, and enhanced AOM variants

### 🔧 Improvements

#### DuckDB Concurrency & Crash Recovery
- **Context manager support**: `WorkspaceStore` now supports `with` statement for deterministic resource management
- **Safety net in `__del__`**: Ensures connections are closed if not explicitly done by the user
- **Per-operation retry with jitter**: Replaced irreversible degraded mode with per-operation retries and jitter to avoid thundering herd
- **Transaction batching**: New transaction management to batch multiple writes, reducing lock contention
- **Orphaned file cleanup**: `ArrayStore` cleans up orphaned temporary files during initialization
- **Explicit connection closing**: CLI commands and `api/run.py` now close `WorkspaceStore` after use

#### CI/CD
- **Version consistency check**: CI workflow verifies version consistency across `pyproject.toml`, `__init__.py`, and `conda-forge/meta.yaml`
- **Conda-forge update notification**: CI alerts when conda-forge recipe needs updating

### 🧪 Testing

- **PCA projection tests**: Unit tests for the new projections module
- **Sampling function tests**: Unit tests for the new sampling utilities

---

## [0.8.0] - AOM*-PLS, Parquet Storage & Scoring Overhaul - 2026-02-20

### ✨ New Features

#### Docker Support
- **Multi-stage Dockerfile**: Lightweight production image based on `python:3.11-slim` with build-stage compilation
- **`.dockerignore`**: Optimized Docker build context

#### Conda-Forge Distribution
- **`conda-forge/meta.yaml`**: Recipe for nirs4all package on conda-forge
- **Staged recipes**: Conda-forge recipes for missing dependencies (`cvmatrix`, `ikpls`, `pyopls`, `trendfitter`)
- **Conda-forge setup guide**: Internal documentation for the submission process

### 🔧 Improvements

#### Dependency Management
- **Twinning reimplemented natively**: Replaced `twinning` external dependency with a pure NumPy implementation of the data twinning algorithm (Vakayil & Joseph 2022) in `SPlitSplitter`
- **PLS variants promoted to core dependencies**: `ikpls`, `pyopls`, `trendfitter` moved from optional `[pls]` extra to core dependencies
- **Removed `twinning` from all requirements files**

#### CI/CD
- **macOS compatibility**: Improved CI workflows to avoid deadlocks, handle test coverage, and skip problematic tests on macOS
- **Pre-publish validation**: Enhanced pre-publish script with macOS support and timeout handling
- **Reusable disk cleanup action**: Replaced manual disk cleanup with a reusable GitHub Action


#### AOM-PLS & POP-PLS Models
- **`AOMPLSRegressor`**: Adaptive Operator-selection Meta-PLS — automatic preprocessing selection using a bank of linear operators with sparsemax gating during PLS component extraction
- **`AOMPLSClassifier`**: Classification variant with probability calibration and sklearn compatibility
- **`POPPLSRegressor` / `POPPLSClassifier`**: Penalized Orthogonal Projections PLS for operator selection and validation
- **Linear operator bank**: Identity, Savitzky-Golay filter, Detrend projection, Composed operator, and additional SG/composed variants
- **PyTorch backend**: Optional Torch-based AOM-PLS implementation for GPU acceleration

#### New Preprocessing Operators
- **`NorrisWilliams`**: Norris-Williams smoothing and derivative transform with both function and transformer APIs
- **`WaveletDenoise`**: Wavelet-based denoising transform with configurable wavelet families and threshold modes
- **Orthogonalization transforms**: New orthogonalization module for spectral data

#### Prediction Storage Migration (DuckDB → Parquet)
- **Hybrid DuckDB + Parquet storage**: Structured metadata stays in DuckDB, dense prediction arrays moved to Parquet sidecar files
- **`ArrayStore`**: New module for saving, loading, and verifying prediction arrays in Parquet format
- **Migration utilities**: Automatic migration of legacy DuckDB prediction arrays to Parquet with data integrity verification
- **Tombstone-aware deletion**: Proper handling of soft-deleted data in the new storage format

#### SPXYFold Splitter
- **`SPXYFold`**: K-Fold cross-validation splitter based on the SPXY (Sample set Partitioning based on joint X-Y distances) algorithm

#### Chain Summary System
- **New `v_chain_summary` view**: Aggregate chain summaries with model metadata, CV scores, and final scores
- **Enhanced chain query methods**: `query_chain_summaries`, `top_chains` with list-based filter parameters supporting SQL `IN` clauses
- **Backfill logic**: Populate chain summary columns from existing predictions
- **`task_type` filter**: Additional filter parameter for query specificity

#### Project Management
- **Project CRUD operations**: Create, list, update, and delete projects in the database
- **`projects` table**: New SQL schema for project metadata
- **Run-project association**: Link runs to projects for experiment organization

#### Pipeline Metrics & Reporting
- **Ensemble test scores**: New `Ens_Test` and `W_Ens_Test` metrics for ensemble evaluation
- **Mean fold validation**: New `MF_Val` metric for cross-validation reporting
- **RMSEP-based sorting**: Tab report manager now sorts by RMSEP instead of RMSECV
- **Score scope filtering**: `build_aggregated_query` and `build_top_aggregated_query` support filtering by scope (`CV`, `all`, `final`)

#### Stacking & Model Helpers
- **`stack_params` helper**: New utility for fine-tuning stacking model parameters with enhanced model parameter handling

#### Data Loading
- **Gzip and tar file support**: Enhanced CSV and folder parsing for compressed file formats

### 🔧 Improvements

#### Pipeline Execution
- **Memory cleanup between datasets**: `PipelineOrchestrator.cleanup()` releases memory between dataset iterations
- **Graceful dataset failure handling**: Orchestrator logs errors and cleans up resources on dataset failures
- **Parallel execution**: Improved joblib/loky backend compatibility by removing unpicklable objects
- **Deferred artifact persistence**: `ArtifactRegistry` supports deferred persistence and enhanced generator keyword handling
- **Random state propagation**: Consistent random state throughout pipeline for reproducibility

#### Refit System
- **Multi-criteria refit**: Enhanced handling with independent model selection across multiple criteria and improved error diagnostics
- **`selection_score` rename**: `best_score` → `selection_score` in `LazyModelRefitResult` for clarity
- **Per-model config extraction**: New `extract_per_model_configs` function for extracting best configurations per model class
- **Competing branches refit**: `execute_competing_branches_refit` refits all branches with average CV scores in predictions
- **List-based refit parameters**: Support for list-based refit parameters with aggregation reporting

#### DuckDB Resilience
- **Degraded mode**: Automatic fallback when DuckDB encounters persistent lock failures
- **Retry logic**: Enhanced error handling and retry for DuckDB lock conflicts in pipeline execution and storage

#### Scoring & Validation
- **Scoring computation invariants**: Correct RMSECV calculation from pooled OOF predictions, proper None score preservation
- **NIRS/ML naming conventions**: Consistent metric naming conventions across contexts
- **`v_aggregated_predictions_all` view**: Supports querying both CV and refit entries

#### Configuration & Generators
- **Generator count limits**: `log_range_strategy`, `or_strategy`, `range_strategy`, `sample_strategy`, and `zip_strategy` now allow no limit when count ≤ 0
- **`BestChainEntry` dataclass**: Track best preprocessing chain per model during cross-validation for more efficient refit

#### Code Quality
- **2000+ mypy errors fixed**: Comprehensive type-checking cleanup across the codebase
- **Type aliases**: Added type aliases for clarity in multiple modules
- **Ruff and mypy CI integration**: Enhanced CI with ruff and mypy checks
- **Polars version**: Bumped minimum `polars` requirement to 1.0.0

### 📚 Documentation

- **Workspace architecture docs**: Updated for hybrid DuckDB + Parquet storage system
- **Operator catalog**: New spectral augmentation and advanced PLS variants documented
- **Prediction lifecycle**: Clarified scalar scores (DuckDB) vs. arrays (Parquet) storage
- **Core audit**: Pre-webapp core audit notes

### 🧪 Testing

- **AOM-PLS test suite**: Regressor, classifier, operator adjoint identity, sparsemax, sklearn compatibility, custom operator banks, Torch backend parity
- **POP-PLS test suite**: Regressor and classifier, operator selection and validation
- **New operator tests**: NorrisWilliams, FiniteDifference, WaveletProjection, FFTBandpass, wavelet denoising
- **Parquet storage tests**: ArrayStore save/load/integrity, migration from DuckDB, tombstone handling
- **Workspace store tests**: Chain replay, chain summaries, bulk update, API inventory
- **Scoring invariant tests**: RMSECV pooling, None preservation, metric naming, config deduplication
- **OptunaManager tests**: Aggregation (BUG-2), grid search (ISSUE-17), config validation, refit skip (BUG-4), single-path holdout (BUG-3), train_params sampling (ISSUE-4)
- **Parallel execution tests**: No pickling errors, result consistency between parallel and sequential runs
- **Refit tests**: Lazy refit, model selector, advanced refit, warm start, stacking refit, infrastructure
- **Prediction analyzer tests**: Comprehensive visualization and analysis coverage
- **Step cache tests**: Correctness, copy-on-write, cacheability
- **Classifier sklearn wrapper tests**: New comprehensive test suite

### 🐛 Bug Fixes

- **OptunaManager `_aggregate_scores`**: Fixed incorrect aggregation behavior (BUG-2 regression)
- **Grid search suitability**: Fixed `_is_grid_search_suitable` and `_create_grid_search_space` (ISSUE-17)
- **Single-path optimization**: Now uses holdout split to prevent overfitting (BUG-3 regression)
- **Refit phase finetuning**: Refit phase correctly skips finetuning; `finetune_params` stripped from steps (BUG-4 regression)
- **NaN checks in `RunResult`**: Refactored NaN validation and error handling
- **Polars DataFrame inference**: Set `infer_schema_length` to None for prediction DataFrames

### 🗑️ Removed

- **`csv_loader.py`**: Removed deprecated CSV loader
- **`lazy_loader.py`**: Removed deprecated lazy loading module
- **`io.py`** (data): Removed deprecated data I/O module
- **`legacy_parser.py`**: Removed deprecated legacy parser
- **Prediction component modules**: Removed `aggregator.py`, `array_registry.py`, `indexer.py`, `query.py`, `ranker.py`, `schemas.py`, `serializer.py`, `storage.py` (replaced by Parquet-based storage)
- **Storage I/O modules**: Removed `io.py`, `io_exporter.py`, `io_resolver.py`, `io_writer.py`, `manifest_manager.py` (replaced by new workspace store)
- **`reproducibility.py`**: Removed deprecated utilities; functionality integrated into runner and orchestrator
- **`branch_diagram.py`**: Removed deprecated visualization module
- **`library_manager.py`**: Removed deprecated workspace library manager
- **CI quick mode**: Removed quick mode from example verification workflows; all examples now execute fully

---

## [0.7.1] - Caching, Workspace Store & Refit Improvements - 2026-02-08

### ✨ New Features

#### Copy-on-Write Caching Mechanism
- **Step-level cache** (`StepCache`): Cache and restore dataset state between pipeline steps to avoid redundant recomputation
- **Copy-on-write `ArrayStorage`**: Block-based shared memory with automatic detach-on-write for efficient dataset cloning
- **Cache configuration** (`CacheConfig`): New centralized cache configuration dataclass
- **Memory estimation utilities** (`nirs4all.utils.memory`): Accurate byte-level memory estimation for datasets and cache entries

#### Pipeline Refit System
- **`RefitExecutor`**: Full refit pipeline for retraining best models on the entire dataset
- **`ModelSelector`**: Select best model configurations from completed runs
- **`ConfigExtractor`**: Extract pipeline configurations for refit execution
- **`StackingRefitExecutor`**: Specialized refit support for stacking/meta-model pipelines
- **`RefitParams`**: Configuration dataclass for refit behavior

#### Pipeline Topology Analysis
- **New `nirs4all.pipeline.analysis.topology` module**: Analyze pipeline structure including stacking detection, branch separation, and feature merge identification
- **Pattern detection**: Identify stacking, separation branches, and feature merges in pipeline definitions

#### WorkspaceStore Enhancements
- **Thread-safe database access**: Concurrent DuckDB access with proper locking
- **Aggregated predictions view** (`v_aggregated_predictions`): New database view aggregating prediction metrics across folds
- **Enhanced query system**: New queries for aggregated predictions, chain predictions, and top aggregated predictions with metric-aware ranking
- **Prediction array retrieval**: Direct access to prediction arrays from the store
- **Artifact query service** (`QueryService`): Centralized artifact querying with filtering and sorting

#### Hashing Utilities
- **`nirs4all.utils.hashing`**: New module for deterministic data content hashing
- **`SpectroDataset.content_hash()`**: Compute content-based hash for dataset change detection without unnecessary materialization

### 🔧 Improvements

#### Pipeline Execution
- **Enhanced `PipelineExecutor`**: Improved artifact management and prediction safety
- **Enhanced `PipelineOrchestrator`**: Explicit workspace path requirements, improved run tracking
- **Prediction resolver**: Deterministic resolution modes for consistent prediction handling

#### Model Training & Validation
- **Enhanced model training logic**: Improved validation score calculation and dataset handling
- **Refined splitter functionality**: Better cross-validation splitting behavior
- **Controller improvements**: Enhanced `TransformerMixinController` with extended step cache support

#### Storage & Artifacts
- **Enhanced `ArtifactRegistry`**: Content verification against full hashes
- **Enhanced `ArtifactLoader`**: Improved step index handling and artifact loading behavior
- **Schema improvements**: Updated store schema with new views and idempotent creation

#### CI/CD
- **Parallel pytest execution**: Enhanced CI workflows with parallel test execution support
- **Parallel CI example runner**: Job control and improved output validation in `run_ci_examples.sh`
- **Optimized example parameters**: Reduced computational load in CI examples for faster execution

### 📚 Documentation

- **Cache optimization guide**: New section in pipelines user guide
- **Session API documentation**: Detailed guide for stateful workflows
- **SpectroDataset cache investigation**: Comprehensive analysis of caching mechanisms and memory management strategy
- **Technical debt review**: Prioritized debt analysis for workspace/predictions/artifacts
- **Enhanced user guides**: Added related examples across preprocessing, visualization, merging, multi-source, and stacking docs

### 🧪 Testing

- **Pipeline executor regression tests**: Execution and prediction flushing coverage
- **Pipeline orchestrator tests**: Explicit workspace path requirement enforcement
- **Pipeline topology analysis tests**: Stacking, separation branches, and feature merge patterns
- **Execution phase and hashing tests**: Deterministic behavior verification
- **OOF prediction accumulation tests**: Correct averaging across validation folds
- **WorkspaceStore tests**: Chain replay, prediction upsert, artifact registration, method signature validation
- **Prediction resolver tests**: Determinism and resolution mode coverage
- **Step cache tests**: Cached state restoration, data integrity, statistics accuracy
- **Content hash tests**: Hash consistency on mutations
- **Memory estimation tests**: Accurate byte calculations for datasets and cache entries
- **Refit and run entity tests**: Transition validation and metric comparison

### 🗑️ Removed

- **`csv_loader.py`**: Removed deprecated CSV loader
- **`lazy_loader.py`**: Removed deprecated lazy loading module
- **`io.py`**: Removed deprecated data I/O module
- **Generator constraint/strategy files**: Removed unused generator constraint and strategy registry modules

---

## [0.7.0] - Major Architecture & Operator Overhaul - 2026-02-05

> **⚠️ Documentation Notice:** Due to the extensive scope of this release, some documentation may be temporarily incomplete or out of sync. Updates are in progress.

### ⚠ BREAKING CHANGES

#### Synthesis Module Relocated
- **`nirs4all.data.synthetic`** → **`nirs4all.synthesis`** — update all imports
- Generator now delegates to operators for path length, instrumental broadening, and noise effects

#### Augmenter Base Class Removed
- **`Augmenter` base class deleted** (`abc_augmenter.py` removed entirely)
- **`IdentityAugmenter` deleted** — remove from all configs
- All augmentation operators now inherit from `TransformerMixin + BaseEstimator` or `SpectraTransformerMixin`
- **Migration**: Replace `Augmenter` subclasses with `TransformerMixin, BaseEstimator` or `SpectraTransformerMixin`

#### Operator API Changes
- **`apply_on` parameter removed** from all augmentation operators — replaced by step-level `variation_scope`
- **`copy` parameter removed** from all augmentation operators
- **`lambda_axis` parameter removed** from all augmentation operators — wavelengths are now auto-injected by the controller
- **`augment()` method removed** — use standard `transform()` instead
- **`transform_with_wavelengths()` removed** — use `transform(X, wavelengths=wl)` or let the controller handle it

#### SpectraTransformerMixin Simplified
- `transform_with_wavelengths(X, wavelengths)` replaced by `_transform_impl(X, wavelengths)` (internal abstract method)
- Public API is now standard `transform(X, **kwargs)` — wavelengths passed via kwargs
- `_requires_wavelengths` attribute: `True`, `False`, or `"optional"`
- `_validate_wavelengths()` helper for wavelength validation

### ✨ New Features

#### NA Handling System
- **Centralized NA policy**: New `apply_na_policy` utility for consistent NA handling across all loaders
- **NA policies**: `remove_sample`, `remove_feature`, `replace`, `ignore`, `abort`
- **`NAFillConfig`**: Configurable NA replacement strategies (mean, median, constant, interpolate)
- **Enhanced error reporting**: Detailed messages for NA detection including affected rows/columns
- **Loader support**: MatlabLoader, NumpyLoader, ParquetLoader all support new NA policies

#### Controller-Managed Variation (`variation_scope`)
- New `variation_scope` parameter at the `sample_augmentation` step level: `"sample"` (default), `"batch"`
- Per-transformer override via dict spec: `{"transformer": ..., "variation_scope": "batch"}`
- Hybrid performance model: operators with `_supports_variation_scope = True` handle variation internally; others get per-sample cloning from controller

#### SpectraTransformerMixin Foundation
- **New `SpectraTransformerMixin` base class**: Enables wavelength-aware transformations with full sklearn compatibility
- **Automatic wavelength passing**: Controller detects operators that require wavelengths and extracts them from the dataset
- **`_requires_wavelengths` class flag**: Operators can declare mandatory or optional wavelength requirements

#### New Augmentation Operators
- **`PathLengthAugmenter`**: Multiplicative path length variation
- **`BatchEffectAugmenter`**: Wavelength-dependent batch effects (offset + gain)
- **`InstrumentalBroadeningAugmenter`**: Gaussian convolution broadening (FWHM-based)
- **`HeteroscedasticNoiseAugmenter`**: Signal-dependent noise
- **`DeadBandAugmenter`**: Random dead band (non-responsive region) simulation

#### Environmental Effect Operators (`nirs4all.operators.augmentation.environmental`)
- **`TemperatureAugmenter`**: Simulates temperature-induced spectral changes with region-specific effects for O-H, N-H, and C-H bands
- **`MoistureAugmenter`**: Simulates moisture/water activity effects on spectra

#### Scattering Effect Operators (`nirs4all.operators.augmentation.scattering`)
- **`ParticleSizeAugmenter`**: Simulates particle size effects on light scattering
- **`EMSCDistortionAugmenter`**: Applies EMSC-style scatter distortions

#### Spectral Components Expansion
- **111 predefined spectral components** (expanded from 48): Added petroleum/hydrocarbon components (crude oil, diesel, gasoline, kerosene, PAH)
- Enhanced metadata with synonyms and tags for better categorization

#### Run Management System
- **New `Run` module**: Manage experiment sessions with run configurations and status transitions
- **`RunConfig`, `RunSummary`, `TemplateInfo`, `DatasetInfo`**: Data classes for run-related data
- **Manifest management**: Create, update, serialize run manifests with checkpoints

#### Feature Selection Enhancement
- **`FlexiblePCA` and `FlexibleSVD` classes**: New flexible dimensionality reduction
- Enhanced feature selection module documentation

#### AutoDetector Improvements
- **Improved header detection**: Handle cases with and without headers
- **Wavelength header detection**: Based on value characteristics and spacing
- **Signal type detection**: Check both header and data values
- **Word-boundary-aware pattern matching**: For filename detection in FolderParser

### 🔧 Improvements

#### Storage & Infrastructure
- **DuckDB storage migration**: Refactored artifact storage from `binaries/` to `artifacts/` directory
- **Centralized workspace path**: `get_active_workspace()` function for consistent path management

#### RunResult Enhancements
- Simplified metrics retrieval (removed unnecessary parameters)
- Enhanced prediction metrics handling

#### Documentation Structure
- New modules: `branch_utils`, `exclude`, reconstruction submodules
- Enhanced augmentation module with new submodules: `edge_artifacts`, `random`, `spectral`, `splines`
- Pipeline documentation with branching and merging keywords

#### Tag System
- Unit tests for QueryBuilder tag filtering (boolean, numeric, range, list membership, callable, null handling)
- Tag serialization in IndexStore
- SpectroDataset tag operations (add, set, get, remove)

### 📚 Documentation

- **Pipeline samples**: 10 new pipeline samples (JSON/YAML) demonstrating branching, stacking, filtering, model tuning
- **Filtering guide**: Comprehensive documentation for non-destructive filtering system
- **Merging guide**: Detailed examples for feature and prediction merging strategies
- **ViT-NIRS roadmap**: Integration strategy for Universal Spectral Embedding project
- **Academic paper**: LaTeX document for nirs4all framework

### 🧪 Testing

- **Reconstruction module tests**: Forward model, calibration, inversion, distributions, generator, validation
- **Scattering operators tests**: ParticleSizeAugmenter, EMSCDistortionAugmenter
- **SpectraTransformerMixin tests**: 23 tests for base class behavior
- **Environmental operators tests**: With environmental parameter handling
- **Bundle export tests**: Integration tests for special operator types
- **DuckDB storage tests**: Updated assertions for `store.duckdb` persistence
- Removed obsolete tests: `test_catalog_export.py`, `test_library_manager.py`, `test_query_reporting.py`

### 🐛 Bug Fixes

- CI example scripts file permissions
- Fixture reproducibility for standard regression dataset

### Configuration Migration

**Before:**
```yaml
sample_augmentation:
  transformers:
    - GaussianAdditiveNoise(apply_on="samples", sigma=0.01)
    - LinearBaselineDrift(apply_on="global", lambda_axis=[...])
  count: 5
```

**After:**
```yaml
sample_augmentation:
  variation_scope: "sample"
  transformers:
    - GaussianAdditiveNoise(sigma=0.01)
    - transformer: LinearBaselineDrift()
      variation_scope: "batch"
  count: 5
```

---

## [0.6.3] - Wavelength-Aware Operators & Generator Migration - 2026-01-17

### New Features

#### SpectraTransformerMixin Foundation
- **New `SpectraTransformerMixin` base class**: Enables wavelength-aware transformations while maintaining full sklearn compatibility
- **Automatic wavelength passing**: Controller detects operators that require wavelengths and extracts them from the dataset
- **`_requires_wavelengths` class flag**: Operators can declare mandatory or optional wavelength requirements
- **Dual interface support**: Both `transform(X, wavelengths=...)` and `transform_with_wavelengths(X, wl)` supported

#### Environmental Effect Operators (`nirs4all.operators.augmentation.environmental`)
- **`TemperatureAugmenter`**: Simulates temperature-induced spectral changes with region-specific effects for O-H, N-H, and C-H bands
  - Configurable shift, intensity, and broadening effects
  - Literature-based parameters from Maeda et al. (1995), Segtnan et al. (2001)
- **`MoistureAugmenter`**: Simulates moisture/water activity effects on spectra
  - Models free vs. bound water state transitions
  - Affects 1st overtone (1400-1500nm) and combination (1900-2000nm) water bands

#### Scattering Effect Operators (`nirs4all.operators.augmentation.scattering`)
- **`ParticleSizeAugmenter`**: Simulates particle size effects on light scattering
  - Wavelength-dependent baseline (lambda^(-n) relationship)
  - Configurable path length effects
- **`EMSCDistortionAugmenter`**: Applies EMSC-style scatter distortions
  - Multiplicative and additive components
  - Configurable polynomial order for wavelength-dependent baseline

#### Generator Integration
- **Operators-first architecture**: Synthetic data generator now uses operators exclusively for environmental and scattering effects
- **Simplified generator API**: Removed `use_operators` flag - operators are always used when configs are provided
- **Consistent augmentation**: Same operators used in both data generation and pipeline augmentation

### Improvements

#### Controller Enhancement
- **`TransformerMixinController`**: Updated to detect `SpectraTransformerMixin` instances and pass wavelengths automatically
- **Wavelength extraction fallback**: Primary via `dataset.wavelengths_nm()`, fallback to numeric headers
- **All execution paths updated**: Main transform, batch augmentation, and sequential augmentation paths all support wavelength passing

### Code Cleanup

#### Dead Code Removal
- Removed `TemperatureEffectSimulator`, `MoistureEffectSimulator`, `EnvironmentalEffectsSimulator` classes
- Removed `ParticleSizeSimulator`, `EMSCTransformSimulator`, `ScatteringCoefficientGenerator`, `ScatteringEffectsSimulator` classes
- Removed legacy convenience functions (`apply_temperature_effects`, `apply_moisture_effects`, etc.)
- Retained configuration dataclasses used by operators

### Documentation

- **Developer guide**: New `docs/_internals/spectra_transformer_mixin.md` with implementation notes
- **User guide**: Updated augmentation guide with wavelength-aware operators section
- **API docs**: Added documentation for `operators.augmentation` and `operators.base` packages

### Testing

- **Unit tests**: 23 tests for SpectraTransformerMixin, 42 tests each for environmental and scattering operators
- **Controller tests**: 21 unit tests for wavelength passing logic
- **Integration tests**: 7 pipeline tests for spectra transformers, 11 generator parity tests
- **Configuration tests**: Updated tests for retained configuration classes

---

## [0.6.2] - Synthetic Data Enhancement & Pipeline Improvements - 2026-01-02

### ✨ New Features

#### Synthetic Data Generation (Phase 4)
- **Wavenumber utilities**: Conversions, NIR zone classification, overtone/combination band calculations, hydrogen bonding shifts
- **Procedural component generation**: Functional group types, properties dictionary, and procedural generator
- **Application domain priors**: 20 predefined domains across agriculture, food, pharmaceutical, and industrial categories
- **Instrument simulation**: Instrument archetypes (FOSS, Bruker, SCiO), detector types, multi-sensor stitching, measurement modes
- **Environmental/matrix effects**: Temperature, moisture, particle size effects simulation
- **Spectral realism validation**: Scorecard with correlation length, derivative stats, peak density, SNR metrics, adversarial validation
- **Benchmark dataset matching**: Generate synthetic data matching published dataset characteristics
- **GPU acceleration**: JAX/CuPy backends for fast generation
- **Real data fitting**: Analyze real spectra and create matching generators
- **48 predefined spectral components** (expanded from 31): Added casein, gluten, dietary fiber, glycerol, malic acid, tartaric acid, polymers, plastics

#### Pipeline Improvements
- **Run tracking in logs**: PipelineOrchestrator now logs current run and total runs for better progress visibility
- **Batch execution**: Enhanced support for multiple pipelines and datasets in `nirs4all.run()`
- **Group-by in `top()`**: Get top N results per group with `return_grouped` option

#### Optuna Integration
- **Sorted tuple parameter type**: New parameter type for OptunaManager
- **Detailed configuration support**: Enhanced parameter sampling with log-scale and advanced options

#### Deep Learning
- **FCK-PLS Torch**: End-to-end learnable Fractional Convolutional Kernel PLS prototype (in bench/)
- **PyTorch model improvements**: Better target handling and custom regularization support

### 🔧 Improvements

- **Dataset handling**: Support for lists of SpectroDataset instances, deep copies to prevent mutation
- **Non-linear target complexity**: NonLinearConfig, ConfounderConfig, MultiRegimeConfig for complex scenarios
- **CI/CD**: Aggressive disk cleanup, improved Windows test stability, logging reset for file handle issues

### 🐛 Bug Fixes

- **OptunaManager**: Support both tuple and list formats for length configuration
- **ConcentrationPrior tests**: Use unified params dictionary structure
- **Procedural generator tests**: Corrected parameter names for consistency

### 📚 Documentation

- **New examples**: D07-D09 synthetic generator examples (wavenumber, domains, instruments)
- **Reference examples**: R05-R07 for environmental effects, validation, and fitting
- **Updated developer path**: Reflects new synthetic data examples
- **pybaselines dependency**: Added to project requirements

## [0.6.1] - GitHub Actions CI/CD Update - 2025-12-31

### 🔧 Infrastructure

- **GitHub Actions**: Updated CI/CD workflows for improved build and deployment processes
- **Minor Fixes**: Removed sparse-pls and mbpls dependencies. Implemented natively the numpy versions.

## [0.6.0] - Major API Overhaul and Architecture Improvements - 2025-12-27

This release introduces a new module-level API, complete documentation overhaul, sklearn integration, branching/merging pipelines, synthetic data generation, and extensive architectural improvements.

### ✨ New Features

#### Synthetic Data Generation
- **New `nirs4all.generate()` API**: Generate realistic synthetic NIRS spectra for testing and prototyping
- **Convenience functions**: `nirs4all.generate.regression()`, `nirs4all.generate.classification()`, `nirs4all.generate.multi_source()`
- **Builder pattern**: `SyntheticDatasetBuilder` with fluent interface for full control
- **Physically-motivated generation**: Beer-Lambert law with Voigt profile peaks, realistic noise and scatter
- **Predefined components**: 8 spectral components (water, protein, lipid, starch, cellulose, chlorophyll, oil, nitrogen_compound)
- **Configurable complexity**: `"simple"` (fast tests), `"realistic"` (typical NIR), `"complex"` (challenging scenarios)
- **Classification support**: Controllable class separation and imbalanced class weights
- **Multi-source generation**: Combine NIR spectra with auxiliary data (markers, sensors)
- **Metadata generation**: Sample IDs, groups for GroupKFold, repetitions
- **Batch effects simulation**: For domain adaptation research
- **Export capabilities**: `to_folder()`, `to_csv()` compatible with DatasetConfigs
- **Real data fitting**: `from_template()` to generate data matching real dataset characteristics
- **Pytest fixtures**: Comprehensive test fixtures in `tests/conftest.py` for reproducible testing
- **CSV variation generator**: Test loaders with different formats (delimiters, headers, decimals)

#### Module-Level API (Primary Interface)
- **New `nirs4all.run()` function**: Simplified entry point for training pipelines with intuitive parameters
- **New `nirs4all.predict()` function**: Make predictions on new data using trained models
- **New `nirs4all.explain()` function**: Generate SHAP explanations for model interpretability
- **New `nirs4all.retrain()` function**: Retrain pipelines on new data
- **New `nirs4all.session()` context manager**: Resource reuse across multiple pipeline runs
- **New `nirs4all.load_session()` function**: Load saved sessions from bundle files
- **Result wrapper classes**: `RunResult`, `PredictResult`, `ExplainResult` with convenient properties like `best_rmse`, `best_r2`, `top(n)`

#### sklearn Integration
- **New `NIRSPipeline` class**: sklearn-compatible wrapper for trained pipelines
- **New `NIRSPipelineClassifier` class**: Classification-specific sklearn wrapper
- **SHAP compatibility**: Use `NIRSPipeline` with SHAP explainers directly
- **`from_result()` and `from_bundle()` factory methods**: Easy creation from training results or exported bundles

#### Branching and Merging
- **`branch` keyword**: Create parallel execution paths with different preprocessing/models
- **`merge` keyword**: Combine branch outputs (features or predictions for stacking)
- **`source_branch` keyword**: Per-source preprocessing for multi-source datasets
- **`merge_sources` keyword**: Combine features from different data sources
- **Meta-model stacking**: Train meta-models on OOF predictions from base models
- **Branch disambiguation**: Unique naming for models across branches

#### Concat-Transform Pipelines
- **`concat_transform` keyword**: Concatenate outputs from multiple transformers
- **Action modes**: `extend`, `add`, `replace` for feature augmentation
- **Cartesian product generation**: `_cartesian_` keyword for multi-stage preprocessing combinations

#### Data Handling
- **Repetition transformation**: Convert spectral repetitions to sources or preprocessings
- **`RepetitionConfig` class**: Configure handling of unequal repetition counts (error, drop, pad, truncate)
- **3D array support**: Handle preprocessing dimensions in dataset merging
- **Aggregation methods**: Mean, median, vote with outlier exclusion using Hotelling's T²
- **Signal type detection**: Automatic detection and handling of reflectance, absorbance, Kubelka-Munk

#### Filtering and Quality Control
- **`SpectralQualityFilter`**: Filter samples by NaN ratio, Inf values, zero ratio, variance, value range
- **`XOutlierFilter`**: Detect outliers using Mahalanobis distance, PCA residual, Isolation Forest
- **`YOutlierFilter`**: Detect target outliers using IQR, Z-score, percentile, MAD methods

#### Preprocessing
- **`ReflectanceToAbsorbance` transformer**: Convert reflectance spectra using Beer-Lambert law
- **`PyBaselineCorrection` class**: Integration with pybaselines library (ASLS, AirPLS, SNIP, etc.)
- **Wavelet feature extraction**: `WaveletFeatures`, `WaveletPCA`, `WaveletSVD` classes
- **CARS and MC-UVE**: Feature selection methods for wavelength selection

#### Cross-Validation
- **`force_group` parameter**: Use any splitter with group-based splitting
- **`GroupedSplitterWrapper`**: Wrap non-group splitters for group-aware splitting
- **Fold sample ID remapping**: Correct handling of sample IDs across folds

#### Model Controllers
- **AutoGluon support**: `AutoGluonModelController` with `random_state` for reproducibility
- **GPU memory management**: Automatic memory reset before/after training for CatBoost and other GPU models
- **Customizable NN architecture**: Parameters for neural network architecture in model training

### 🔧 Improvements

#### Architecture
- **Artifact ID system V3**: Chain-based artifact IDs for better traceability in complex pipelines
- **Lazy backend loading**: TensorFlow and PyTorch loaded only when needed
- **`require_backend` utility**: Clear error messages when optional backends are missing
- **Centralized logging system**: Replace print statements with structured logging throughout
- **Exception hierarchy**: Centralized error management with error codes and context
- **`PredictionCache`**: Cache expensive prediction computations for performance

#### Pipeline Execution
- **Validation score calculation**: Prevent data leakage in BaseModelController
- **Step number tracking**: `RuntimeContext` tracks execution progress
- **Substep indexing**: TraceRecorder supports substep configurations within branches
- **Branch state restoration**: PipelineExecutor restores chain state from branch snapshots

#### Configuration
- **JSON/YAML file loading**: Load dataset configurations from external files
- **Detailed error handling**: Line and column numbers for invalid JSON/YAML syntax
- **Key normalization**: Standardize configuration keys across formats
- **Generator expansion**: Always expand generator syntax during configuration processing

#### Workspace
- **Simplified directory structure**: Remove date prefixes from artifact paths
- **Lazy directory creation**: Directories created only when needed
- **Model export functionality**: `PipelineRunner.export()` method for model bundles

#### Visualization
- **Branch diagram improvements**: Branch-specific metadata and improved clarity
- **NaN value handling**: ScoreHistogramChart handles missing values gracefully
- **Best per model option**: Filter to show only best result per model type

### 📚 Documentation

- **Complete documentation refactor**: Restructured docs with Sphinx, RTD theme
- **New API reference**: Module-level API, sklearn integration, data handling, synthetic generation
- **User guides**: Preprocessing guide, API migration guide, augmentation guide, synthetic data guide
- **Specifications**: Pipeline syntax, config format, metrics, nested CV
- **40+ pipeline examples**: Comprehensive catalog for branching, merging, multi-source
- **Reorganized examples**: User examples by topic, reference examples for syntax
- **Developer guide**: Synthetic data generator internals and extension
- **Synthetic data examples**: U09, U10 (user), D10, D11 (developer)

### 🧪 Testing

- **Comprehensive unit tests**: API module, sklearn wrappers, result classes
- **Integration tests**: Source branching, merging, multi-source, stacking
- **pytest-xdist support**: Parallel test execution with GPU markers
- **Performance benchmarks**: pytest-benchmark for regression detection

### 🐛 Bug Fixes

- **Fold sample ID handling**: Correct remapping of sample IDs to positional indices
- **Aggregation sorting**: Fixed sort order for aggregated predictions
- **Missing RMSE handling**: Use `.get()` to avoid KeyErrors for missing metrics
- **DiPLS prediction handling**: Fixed prediction logic for DiPLS models
- **Whitespace cleanup**: Fixed trailing whitespace in docstrings

### 🗑️ Removed

- **Deprecated example scripts**: Removed outdated JAX and LightGBM examples
- **Emoji utility module**: Replaced by structured logging system
- **Outdated documentation**: Removed obsolete reports and proposals

### ⚠️ Breaking Changes

- **Minimum Python version**: Now requires Python 3.11+
- **Dependency versions updated**: numpy>=1.24, scikit-learn>=1.2, pandas>=2.0
- **`save_files` parameter renamed**: Now `save_artifacts` and `save_charts`
- **Metric naming**: Some metrics renamed for consistency (e.g., RMSE to MSE in certain contexts)

### 📦 Dependencies

- **Updated minimum versions**: numpy, pandas, scipy, scikit-learn, and all optional dependencies
- **New optional dependencies**: ruff for linting, mypy for type checking, sphinx for docs
- **kennard-stone**: Updated to >=2.2.0
- **flax**: Added to JAX optional dependencies

---

## [0.5.1] - Charts performance fix - 2025-11-25

### Fixed
- **Charts**: Applied Polars optimization fix to all visualization charts in the library

## [0.5.0] - Enhanced Metrics and Visualization - 2025-11-24

### Added
- **Metrics**: Added new metrics including consistency, NRMSE (Normalized Root Mean Squared Error), NMSE (Normalized Mean Squared Error), and NMAE (Normalized Mean Absolute Error).
- **Metrics Management**: Implemented full metrics calculation for all partitions in `BaseModelController`.
- **Predictions**: Added scores management in `Predictions` class with serialization and retrieval support.
- **Visualization**: Enhanced heatmap and top-k comparison charts to display scores with local scaling options.
- **Documentation**: Added initial Sphinx documentation with project overview, features, and installation instructions.
- **Examples**: Changed binary dataset for improved testing scenarios.

### Changed
- **Architecture**: Refactored chart classes to standardize signatures and support optional metrics validation.
- **Controllers**: Updated `PredictionRanker` to utilize pre-computed scores with fallback to legacy methods.
- **Controllers**: Enhanced `PredictionSerializer` to handle serialization of scores.
- **Balancing**: Updated `BalancingCalculator` methods to fix `ref_percentage` that was equivalent to `max_factor`.
- **Charts**: Improved `FoldChartController` with better debugging and documentation.
- **CSV Export**: Updated `save_to_csv` method to accept `path_or_file` and `filename` parameters for better flexibility.

### Fixed
- **Pipeline**: Plot charts layout and display during pipeline execution.
- **Tests**: Updated balancing calculator tests to reflect new method signatures.

## [0.4.2] - Torch, Jax and sklearn style models - 2025-11-21

### Added
- **Model Support**: Fixed support for XGBoost, LightGBM, CatBoost models and added support sklearn style models.
- **Deep Learning**: Added JAX and PyTorch model controllers with data preparation utilities and `JaxModelWrapper` for state management.
- **Metrics**: Added balanced accuracy metric.
- **Pipeline**: Reintroduced parallel execution in pipeline steps (ongoing development).
- **Installation**: Enhanced backend detection and installation instructions (TensorFlow, PyTorch, JAX with GPU).
- **Inference**: Automatic inference for ranking logic (ascending parameter can be None).

### Changed
- **Architecture**: Refactored file saving architecture to implement "Return, Don't Save" pattern.
- **Controllers**: Refactored `BaseModelController` for improved execution flow and parallel training.
- **Controllers**: Updated `SklearnModelController` to enhance framework detection.
- **Examples**: Updated JAX and PyTorch model examples for prediction reuse.
- **Tests**: Refactored tests to use `RuntimeContext`.

### Fixed
- **Regression**: Ensure fold averages are only created for regression tasks with multiple folds.
- **Pipeline**: Correct pipeline definition by adding missing ShuffleSplit instance for regression comparison.

### Removed
- **Examples**: Removed deprecated example scripts for JAX and LightGBM.

## [0.4.1] - Folder/File structure rc - 2025-11-20

### Major Refactoring and Architecture Improvements
This release introduces significant architectural changes, refactoring the codebase for better modularity, type safety, and maintainability.

### Added
- **Core Architecture**:
  - **Folder Structure**: Complete reorganization of `controllers`, `core`, `data`, `tests`, `examples`, and `docs`.
  - **Context Handling**: Typed `ExecutionContext` and mutable `DataSelector`.
  - **Dataset**: `SpectroDataset` refactored to use `ArrayRegistry` and split-parquet storage.
  - **Pipeline**: Refactored execution, step handling, and artifact management.
  - **Models**: Modularized `BaseModelController`.
- **Features & Tools**:
  - `run.ps1` script for unified example execution.
  - `--show-plots` CLI argument.
  - `StratifiedKFold` and `StratifiedShuffleSplit` support.
  - New storage modules for pipeline management.
- **Feature Components Architecture**:
  - New modular component-based architecture for `FeatureSource`.
  - Type-safe enums for layouts and header units.
  - Six specialized components: `ArrayStorage`, `ProcessingManager`, `HeaderManager`, `LayoutTransformer`, `UpdateStrategy`, `AugmentationHandler`.
- **Predictions Components Architecture**:
  - New modular component-based architecture for `Predictions` class.
  - Six specialized components: `PredictionStorage`, `PredictionSerializer`, `PredictionIndexer`, `PredictionRanker`, `PartitionAggregator`, `CatalogQueryEngine`.

### Changed
- **Visualization**:
  - Refactored `FoldChart`, `SpectraChart`, `ConfusionMatrix`.
  - Improved classification visualization (discrete color mapping).
  - Reorganized SHAP and PCA analyzers.
- **Internal**:
  - Migrated component imports to internal `_*` modules.
  - Centralized evaluator and serialization logic.
  - Hardened Optuna sampling and logging.
- `FeatureSource` class moved to `nirs4all/data/feature_components/feature_source.py`.

### Fixed
- **Critical**: Missing `pipeline_uid` in prediction ranker results.
- **Critical**: NumPy array weights handling in predictions.
- Evaluator import path issues.
- Header unit preservation when adding samples.

### Documentation & Tests
- Restructured tests to mirror source code.
- Added a few architecture reviews, roadmap updates, and developer guides.
- Removed obsolete or review documents.
