# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [1.11.0] - Unreleased

- `explain` accepts `vip`, `selectivity_ratio` and `coefficients`. The fitted profile has one value per feature or group and supports the spectral chart.
- Preview a recipe’s folds with `chart("folds", dataset=data, pipeline=recipe)`. A run of native transformations alone returns its data blocks, including the held-out rows.

- `by_repetition=True` works with `repetition="fruit", aggregate=False`, as in 1.10.
- `tuning` finds named pairs such as `("pca", PCA(2))` in branches, choices and the steps of a source.
- `nirs4all.dataset(table, unit="cm-1")` declares the unit of the DataFrame columns, and titles such as `5000 cm-1` give their own.
- A choice after a branch can compare a `MetaModel` with `{"merge": "mean"}`.
- `robustness` takes a calibration on rows without names. SHAP and LIME accept seeds above 32 bits.
- `chart` draws explanations made with `include_rows=True`. The spectral, beeswarm and waterfall figures use Core and no longer require `shap`. Signal detection uses Core and IO.
- `get_active_workspace()` follows changes to `NIRS4ALL_WORKSPACE` even after `set_active_workspace()`.
- `nirs4all.compare_preprocessings` replaces `PreprocPCAEvaluator`. Pass its answer to `chart` or read the ranking in `answer["summary"]`.
- A chart keeps the supplied run when the dataset has folds. Spectral SHAP bars use the mean absolute contributions of Core.

- Calibration and robustness match DataFrame columns by target or class name. Predictions from a fitted model keep their target names for intervals and coverage.
- Install and import `nirs4all` for all Python functions. The compiled wheel is internal and the `n4a` import is gone.

- `inspect_n4a` can read a native training archive that requires the Web host to run.
- RESULT-CHANGES File headers, explicit DataFrame labels and a Series name identify bands and targets, including digits. Default DataFrame columns match training labels such as `1, 0`, `y1, y0` or `V2, V1` by number. If training columns had no names, these labels on new rows also match by number. Bare arrays and headerless files keep their positions.
- `change_spectra` accepts datasets created with `nirs4all.dataset`.
- `model(path, row)` and `model(data, row)` select the refitted pipeline of a result row from the path or bytes of a run’s `.n4a` file.
- A row of workspace or experiment results selects its own refitted model. `robustness` accepts an experiment folder and `explain` accepts DataFrame sample IDs just as `predict` does.
- `calibrate`, `robustness` and tuning read the same `X` and `y` mappings as `run`, including `independent_unit_ids`. DataFrames keep explicit integer labels when columns move.
- Search data keep DataFrame band names. NumPy masks and missing pandas values now reach the model as missing cells.
- `workspace()` checks the revision of an opened workspace. `result.models` keeps models with the same name under their run IDs, adding the model name if the run ID also repeats.
- `load_model` opens JSON records, renamed archives and saved experiment folders. `transform` refuses a second set of sample names, as `predict` does.
- `robustness` calls fitted estimators on calibration rows before evaluation rows, including each matched recalibration.
- `run(..., save_artifacts=False)` writes no charts. Use `plots_visible=True` to see them in a window.
- A first run can read recipe files and text without loading a second copy of the Methods library.
- A stack keeps a source merge when a source name contains `prediction`. DAG-ML checks empty selectors and extra residual options when reading the recipe.

- Pass a pandas DataFrame as `X` for training, prediction, transformation or explanation. Its columns give the bands and its index is ignored. Give either `feature_names` or `wavelengths`.
- Python now uses the same YAML reader as the other bindings for dataset configurations. It preserves names such as `001` and refuses repeated keys.

- Datasets keep independent units, renamed datasets and named target columns in runs. A search selects rows from the complete dataset record.
- The Python packages SHAP and LIME predict masks in batches with the group, unit and metadata of the explained sample.

- Full retraining keeps folds, repetitions and scores by sample. Use `random_state` for draws. Datasets accept operands and named metadata columns. Pass `layout` and `columns` by keyword in `x` and `metadata`.
- A search runs each recipe on each dataset. Prediction refuses a row from another run and a request that would silently skip a dataset.
- Import charts, workspace functions and dataset construction from `nirs4all`. See the migration table for the renamed arguments and dataset methods.

- `PredictResult.raw_values` holds the numbers of the model beside the classes of `y_pred`, as in R, JavaScript and Octave.
- `SpectroDataset` aligns added rows and copies by source and band and refuses extra targets before a run.
- Prediction, transformation and explanation read dataset tuples and mappings as training does, including the groups in `(X, y, {"groups": g})`.
- `SpectroDataset.rows()` shows positions, sample ids, partitions and copy origins for the same selectors as `x()`. Use `set_groups()` and `set_header_unit()` to change those declarations.
- `run()` accepts `prediction_names` for unscored outputs on several datasets and returns the runs in dataset order.

- Example R03 names the four predictions used by the final forest.
- Updated the Python examples and their source links for the current recipes, results and model files.
- A chart step and `chart()` accept a `renderer`, a host name or a Python function that returns a matplotlib figure or file content.
- A model file from an earlier version is refused, so train again or predict with the version that wrote it.

### Numbers and rows that are checked

- Robustness keeps the class order of fitted classifiers without probabilities and warns when it excludes training copies.

- `calibrate` and `robustness` select rows before prediction for runs, result rows, sessions, files and fitted models. Classifiers with `predict_proba` can now calibrate class sets.
- A transferred model and its file now recognize unnamed calibration arrays in the same labelled dataset and refuse intervals for those rows.
- **`OKLMPLS` and its featurizers left the package: use `n4m.roles.KoopmanPLS`.** The step on the dynamics had the wrong sign,
  and its penalty is in no publication. The new class is the published part, equal to scikit-learn and PyDMD.
- **`score_data` that holds training samples stops the run also when they are named `s0`, `s1`.** Their own fit was scored.
  Rows that a `selector` takes from a dataset keep the names of their samples without `sample_id_column`, and the copies of
  an augmentation are left out.
- **Rows without names that a `selector` takes from the training dataset stop a search too**, in `score_data` and
  `calibration_data`: they scored their own fit. Other names in `sample_id_column` or `sample_ids` do not hide them. Declared
  names `s0`, `s1` do not collide with training rows that nobody named.
- **The same rows of one dataset cannot score and calibrate a search**, also without names. A second batch with the spectra of the
  training rows and other targets scores a search again, and `sample_id_column` always gives its names to the model.
- **`predict_calibrated` takes the names that you give after the prediction of a matrix as names**: real names such as `predict:1`
  were read as numbers, so calibration rows had active intervals.
- `calibrate` asks a transferred model for the selected rows alone. It predicted the whole dataset a second time.
- **`predict_calibrated` refuses the calibration rows also when nobody named them**, and accepts new rows without names beside a
  calibration with declared names `s0`, `s1`. `prediction.metadata["row_identity"]` tells them apart.
- **`predict` reads the names of a matrix in the metadata column `sample_id`**, as `run` does, and gives them back. A model that
  reads the names received `predict:1`. `sample_ids` comes first.
- **Declared sample names `s0`, `s1` are compared as any other name** by `calibrate`, `robustness` and `retrain`: a
  calibration on the training samples kept its intervals `active`, and `retrain` replaced listed folds.
- **`metadata` in a DataFrame or with pandas columns follows the order of the rows** in `score_data` and in the datasets of
  arrays. It followed the labels of the index, so the rows of a slice got the values of others, or none.
- `MultimodalRegressor` and `MultimodalClassifier` need the sources that their `transformers` name, and no others: they
  predict from these sources alone, and a row that another source lacks stops no fit. After a search, these are the sources
  of all its trials. `auto_transfer_preproc` before them
  compares these sources only: other values of an unused sensor could change its choice.
- `prediction.scoring_targets` gives no class to a masked value, and refuses a `validity_mask` with a missing flag. A masked
  value and a NaN flag counted as measured.
- `predict` reads `groups` and `metadata` beside `sources` with their own `sample_ids`. They raised a `TypeError`.
- The migration page gives each unit the same weight when it repeats the rows. Its recipe repeated the first scans of a unit
  more often than the others.
- **`calibrate` and `robustness` give the groups, the metadata and the names of the rows to `predict_proba` too.** Only `predict`
  received them, so the labels and the probabilities of one classifier could disagree.
- **`MultimodalRegressor` and `MultimodalClassifier` refuse a transform that gives new samples another shape than in the fit, or
  another number of rows.** One row stood for every sample, and two sources could exchange a column.
- A `Pipeline` with a step that learns nothing, such as `FunctionTransformer`, is a transform of these models for rows with weights.
- A run with AutoGluon names its library as `autogluon.tabular` when the package has no version. It was `None`.
- `run` of a regression and a classification, or of recipes with other metrics or other classes, gives its result again. It
  raised an error after the training. `result.runs` has the result of each recipe.
- Complex numbers in the samples are refused. Their imaginary parts were dropped without a message.
- `SpectroDataset.add_metadata(None)` does nothing, as in 1.10. It was an error.
- `procedure_outputs` takes `sample_ids` and `target_ids` again: `paired=True` compares the rows of the same samples.
- Ctrl+C stops a command of `nirs4all`, with the status 130. A command of Core did not stop.
- `MultimodalRegressor` and `MultimodalClassifier` refuse `source_masks` that leave a source out, or that are no list of
  True and False with one value for each row: the hidden rows of this source taught the model.
- The same models refuse new rows whose source has another shape than in the training, also when all the sources together
  have as many columns, a weight that is negative or not finite, and an image without a transform
  for a model that reads one matrix.
  `MultimodalClassifier` refuses a regressor as its `model`, and targets that are no classes. These checks and the search
  for a source without a training row come before the first transform learns.
- A table of `MultimodalRegressor` and `MultimodalClassifier` reaches its transform with the names of its columns.
  `source_names_`, `input_shapes_`, `output_widths_` and `source_weights_` are back, and a model without `fit` raises
  `NotFittedError`.
- `MetadataFilter.get_mask` refuses a metadata column with another number of values than the rows.
- `robustness` and `calibrate` on a dataset record use the rows of `selector={"partition": "test"}`. They used all rows,
  the training rows too, and an unknown partition was not refused.
- `predict` reads `{"sample_ids": ids, "sources": {"nir": {"sample_ids": ..., "values": ...}, ...}}` again, for a live result and
  for a `.n4a` file: the rows of each source are found by their `sample_ids`. `feature_axis_cm1` of a source gives its bands.
- A selector of a dataset takes conditions on numbers again, as `{"score": "> 0.5"}`, `{"score": "0.3..0.7"}` or a function, for
  tags and for metadata columns. They selected no row, without a message.
- A workbook with several sheets gives a warning with the sheet that is read, and files that are paired by position give one when
  their sample names differ in some rows.
- `robustness` refuses predictions with other `sample_ids` or another number of rows than the data. It scored them
  against the targets of other samples. A model of `retrain(mode="transfer")` gets the names of the rows.
- `PredictResult.to_dataframe` refuses interval limits that do not have the shape of the predictions, and `repr` lists
  the coverages.
- `retrain(refit=False)` is refused, as in 1.10: it trained a final model all the same.
- `tuning` reads a recipe whose steps are class names, as `["sklearn.linear_model.Ridge"]`, and a step named
  `passthrough` or `None`.
- A changed, incomplete or older `.n4a` file is refused with the name of the file and what to do.

### Results, charts and multimodal models

- `chart` shows the models of all the recipes and datasets of a result. It showed the best run alone.
- The text of an sklearn adapter says whether it has a model, with its name and its number of classes, and that of a calibrated
  prediction gives the state of its guarantee.
- `NIRSPipeline.from_result` and `NIRSPipelineClassifier.from_result` refuse a result without predictions, such as a closed one.
- `is_available` ignores the case of the name.
- An empty `sample_id_column` or `group_column` in `score_data` is refused. It was ignored.
- The chart steps draw with `save_artifacts=False` too, as in 1.10: the option concerns the models. The log names the best model in
  validation and its score.
- `MultimodalRegressor` and `MultimodalClassifier` accept a list of matrices in the order of `transformers` again, in `fit` and `predict`.
  `MultimodalClassifier` has `decision_function` again when its model has it. A second `fit` that fails leaves the model as it was.
- `result.searches` lists the searches of every recipe, with their `run_id`.
- `predict` accepts numbers in `sample_ids`, and answers with texts, as the training does.
- A search with `tuning` that goes on with other training rows, another recipe or other folds is refused with a message that says so.

### Rules that IO and Core have now

- DAG-ML finds the models that a `MetaModel` reads, by name and by class, in each generated pipeline. A model written as
  `{"class": ...}` was left out by `AllPreviousModelsSelector` and by `ExplicitModelSelector(..., strict=False)`, without
  a word. `AllPreviousModelsSelector` follows `allow_meta_sources` too.
- Core gives a residual model its name when you give none: a base written as a class path was `Residual_str+str`.
- A choice in one branch does not repeat the models of the other branches in the results, and a choice between numbers of
  folds is refused with several models too.
- The targets of a file keep the names of their columns in the results and in the `.n4a` file, as `protein`. The name was
  lost, as in 1.10, which wrote `y0`. Arrays have them with `{"X": X, "y": y, "target_names": ["protein", "moisture"]}`.
- A model of several sources reads a matrix with their columns side by side, in the order of the training, as in 1.10.
- `tuning` with `model__alpha` reaches the model inside each `MultimodalRegressor` of an `_or_`, as in 1.10.
- `MultimodalRegressor` and `MultimodalClassifier` read the sources that `transformers` names, and leave the others. So one
  search compares fusions of other sources.
- With `fusion="intermediate"`, the model gets its blocks in the written order of `transformers`. A recipe sorted them by name.
- A subclass of `SpectroDataset` can name its sources with `source_name(index)`. Two sources with as many columns were
  exchanged without a message when only this function named them.
- A recipe can be a NumPy array of steps.
- The default unit of a calibration, the samples that trained a model, the count of the rows of targets and metadata, and
  the type of a metadata column come from IO and Core. The other languages have the same rules.
- Core alone says whether a run has seen the rows of `calibrate` and `robustness`: it reads the whole dataset, and
  `selector` names the rows to use. The arrays that trained a run without names are found again (`invalidated`, was
  `not checked`). `training_ids` adds samples to those of a run, and `structural_refit` accepts rows without names,
  with `trained_samples` None. When `training` is a dataset, its test rows stay out of the new fit.

### One way for a dataset

- nirs4all-io reads every form of a dataset and writes its record for Core, with the rules on names,
  targets, groups, folds and copies. `predict`, `explain`, `calibrate`, `robustness` and the search use the same way.
- `winner` of `tuning` is gone. Give the rows that score the final model as the test rows of the dataset:
  `(X, y, {"train": rows, "test": rows})`. `tuning` with `score_data` accepts any form of dataset for the training.
- `tuning` reads the training rows as a run without it. With `storage`, `score_data` or `calibration_data`, `repetition`
  was refused and repeated `sample_ids` were duplicates. The training rows are a dataset of `run`: write
  `{"X": X, "y": y, "sample_ids": names, "groups": labels}` in place of a tuple of five, and a dataset with only its
  training rows in place of `{"dataset": ..., "selector": ...}`. `score_data` and `calibration_data` still take both.
- The numbers of a metadata column stay whole when another partition does not have this column: the name of
  a sample is `7`, as it is when each partition has the column. It was `7.0`.
- `sample_indices` count the rows that you gave, also when a partition with your own name stands before the others.
- A dataset can have sources that measured a sample another number of times. `repetitions` in the file or in
  `MultimodalDataset` says how to join the scans: `mean`, `median`, `combinations`, `columns` or `rows`. The rows of
  a sample stay in one fold and count as one. 1.10 described this in its files, and refused to run them.
- `run` takes a dataset of nirs4all-datasets as it is: `nirs4all.run(recipe, nirs4all_datasets.get(name))`. IO reads its
  files, joins its sources and keeps the scans of a sample together.

- **Changed results.** `aggregate` alone names the sample of each row for every form of dataset, as it did for a configuration:
  the folds keep the scans of a sample together. `SpectroDataset.set_aggregate("sample")` left them in two folds, and
  its validation scores were too good. A warning names the column. `repetition: false` refuses it, and `repetition` alone also
  gives the joined scores.
- `aggregate: true` and `aggregate: "y"` are refused: name a metadata column.
- `DatasetConfigs` reads the dictionary of arrays with `groups`, `sample_ids` and `metadata` that `run` reads.
- `explain` takes a dataset with several sources. The name of each column has the one of its source.

### Functions of 1.10 that come back

- `predict` accepts one matrix with the columns of all the sources side by side, in the order of the training.
- `train_score` and `test_score` of every variant and fold, and not of the chosen variant only.
- `row["params"]` of the final model shows the values of its own fit when `refit_params` changes them.
- `retrain(..., random_state=3)` gives the seed of the new run. A transfer refuses it: it draws nothing.
- The short names of n4m in a recipe, as `n4m.GroupSparsePLS`.
- A model that raises `optuna.TrialPruned` ends its trial of `finetune_params` as pruned, and the search goes on.
- `storage`, `study_name` and `resume` of `finetune_params` keep the trials of each search and continue them, now for
  both engines. `storage` is a folder, and 1.10 took the URL of an Optuna database.
- A `study_name` that exists is refused without `resume`, as in 1.10. `resume` of a study that does not exist starts it
  with a notice, and 1.10 stopped.
- `verbose` of `train_params` reaches a network: 1 reports an early stop, and 2 the losses.
- The groups and the metadata of the rows reach a model whose `predict` has an argument for them, in `tuning` with
  `score_data`, `predict` and `calibrate`. `calibrate` takes `groups` beside `X` and `y`.
- `predict` and `export` refuse the row of one fold, such as `fold0`: a run keeps no model of a fold, and the final model
  answered in its place. Take the row `final` or `avg` of this pipeline: `result.cv_best` predicts as before.
- `prediction.scoring_targets(y)` gives the classes of new measured values, with the points that cut the training target.
  `prediction.metadata["cut_points"]` has the points.
- `fit` of your own model gets the names of the groups again, and the metadata of its rows, when it has the arguments
  `groups` and `metadata`. It got the numbers of the groups, and no metadata.
- `tuning` reads again `("ridge", Ridge())` and `"sklearn.dummy.DummyRegressor"` as whole recipes, `{"transform": None}`
  and `{"kind": "passthrough"}` as steps that do nothing, the attribute of an object without `set_params`, as
  `model.settings__alpha`, and NaN as a parameter.
- A file that nirs4all Web saved in its own format says that it opens only there.
- `conformal_metrics(prediction, y)` measures the intervals with the units and the groups that made them. It has no
  `unit_ids` and no `groups` any more: other groups gave the coverage of other intervals.
- `calibrate` and `predict_calibrated` refuse predictions that are booleans or texts, such as `"3.1"`.
- A closed session raises `SessionClosedError`. After `close()`, it could still run, and gave errors about a missing model.
- `predict` refuses `sample_ids` given twice, and an option that it does not know, before it reads the model.
- The figures `waterfall` and `force` of `explain` start from the base value of the row that they show. With
  `baseline="interpolate"`, they started from the mean of all rows and ended beside the prediction. With `lime` and
  `occlusion`, they are refused before the model is read.
- A `SpectroDataset` without `aggregate` gives no warning about `aggregate`.
- A `RaggedSeriesSource` trains a recipe again: `RaggedSeriesEncoder(roles.RaggedSummary(...))` is the first step
  that reads it, alone or in the steps of this source beside other ones. New rows and `.n4a` files work.
- `result.export(path, source=row)` and `nirs4all.predict(row, X)` accept a base model of a stack.
- Pipelines that do not predict the same training rows are ranked on the rows that all of them predict.
  `result.notices` gives their number. Before, the pipeline with fewer rows was not ranked.
- `NIRSPipeline.transform(X)` gives the rows that the model reads. The new `nirs4all.transform(model, data, "snv")`
  gives them after one step too, with the names and the wavelengths of the columns, for each branch and
  source. `get_transformers()` describes the steps.
- `tuning` chooses the parameters by the width or the coverage of the intervals: a `metric` such as
  `conformal_mean_width`, `coverage`, and the rows of `calibration_data`. The interval score and the measures
  of the coverage also need `score_data`. A measure of the coverage gives a warning: it cannot rank models.
- The metadata column `sample_id` names the rows of `tuning` and of `calibrate` too, as in a run. A search lost these
  names: `calibrate` then found no overlap on the rows that chose the parameters. When some rows of the search have
  no name, it says `not checked`, unless a name is in both.
- `result.score_summary()` gives the count, mean and spread of the scores of each branch, and
  `result.compare({"branch_name": "a"}, {"branch_name": "b"})` the difference of two rows on the samples that both
  predict.
- `row["weights"]` gives the weight of each fold in the average `w_avg`.
- `describe_variants(recipe)` of `nirs4all_core.generator`, and `nirs4all recipe-variants`, say what each variant
  of a recipe changes from the first one, without a run.
- `nirs4all_core.pipeline_columns(20, recipe, host=nirs4all_core.SklearnHost())` gives the number of columns after each
  step, without a run. `run` refuses a recipe before the first fit when each of its variants asks for more components
  than it has columns.

### Stacks, networks and recipes with the numbers of the run

- **Export again a stack on another stack with `test_aggregation`.** Its file could give other predictions than the run,
  when the first stack chooses its models (`TopKByMetricSelector`, `"select": "best"`).
- With `selection={"metric": "r2"}`, a stack ranks its models and its folds by R², and no longer by RMSE.
- `train_params` of a step make the final model when `finetune_params` searches the same parameter: with `batch_size` 8
  in the step and 2 or 4 in the trials, the final network had the size of the last search.
- `row["model_name"]` of a `ResidualModel` names the complete model, as in 1.10. Its learner had this name.
- A subclass of `SpectroDataset` that redefines `y()` gives its own targets to a run, as in 1.10.
- A splitter of your own needs `split(X, y=None)` only, as in 1.10.
- `TopKByMetricSelector(k=2)` keeps the two best models, by the mean of their folds. It kept the two best folds, which
  could be those of one model. The same for `per_class` and for `DiversitySelector`, which has no `preferred_classes`
  any more: they changed only the order of the columns.
- `ExplicitModelSelector([])`, `TopKByMetricSelector(k=0)` and `DiversitySelector(max_per_class=0)` stop at once.

### Recipes and messages

- A recipe file can have `name`, `random_state`, `refit`, `selection`, `tuning` and `generation` beside its steps. An
  argument of `run` replaces the one of the file.
- `finetune_params` on a `MetaModel` searches the parameters of its model in each fold.
- A transfer method with `fit_inputs: {"target_source": 1}` runs on a dataset of two sources: the steps read the
  other one. `n4m:models.neural.multibranch_regressor` has one branch for each source. 1.10 refused both.
- `nirs4all.run` takes a recipe in the form of the workspace, `{"schema": ..., "dsl": ...}`, and
  `save_recipe` takes Python objects.
- `{"model": {"_or_": [MetaModel(...), MetaModel(...)]}}` runs, with or without a merge before it.
- `MultimodalRegressor` and `MultimodalClassifier` take a transform with a sparse result, as `OneHotEncoder()`.

### Metrics and forms of 1.10

- Each row of a result has every metric of 1.10, and `top`, `report`, the charts and the new option
  `selection` of `nirs4all.run` accept each of them: `selection={"metric": "r2"}`.
- A partition with your own name, as `new instrument`, reaches the fit of a transfer method with
  `fit_inputs: {"target_partition": ...}`, and no fold and no score.
- `by_metadata` takes `values` and `min_samples`. A merge of sources takes `stack`, `dict` and a list of
  sources. A network reads a stack as one channel for each source.
- `NIRSPipelineClassifier.from_bundle(path).classes_` gives classes that are numbers too.
- `result.export("model_v1.2")` writes `model_v1.2.n4a`, and `model.pkl` is refused with the name to write.
- A search tries the members of an `Enum`.
- A result says that it is closed when you predict after `close()`.
### Models of R in a recipe

- A recipe can name a model of an R package beside the objects of Python, as
  `{"model": {"class": "r:mixOmics::pls", "params": {"ncomp": 8}}}`. The variable `NIRS4ALL_HOST_R`
  gives the path of `Rscript`. The `.n4a` file holds the fitted R model. `result.operators` names
  the library, the program and the versions that ran each step. The same recipe runs from R,
  Octave, Node.js and Rust. See "Models of R and of Other Languages" in the user guide.
### Charts and commands of 1.10 that are back

- A chart step can stand after any step, and shows what the next step receives in the final fit.
  `include_excluded` and `highlight_excluded` show the rows that `exclude` removed.
- `spectral_distribution`, `exclusion_chart`, `augment_chart` and `augment_details_chart` are steps
  again, and `chart` draws `candlestick`, `branch_summary` and `pipeline_diagram`.
- The commands `dataset-diff` and `robustness-report`, and a filter on the scores in
  `workspace-predictions`.
- Dataset configurations read `.xls`, `.csv.xz`, `.tar`, `.tar.gz`, `.tar.xz` and MATLAB 7.3 files, and the
  texts of a MATLAB file, as class names. `h5py` is no longer a dependency.

### Independent units in Core

- `independent_unit_ids` with several rows for a unit now runs in Core, with one source or
  several. The n rows of a unit weigh 1/n in each fit, and each score takes the mean
  prediction of a unit first, as in 1.10.0. SNV and the other steps that learn nothing from the
  rows are now accepted, and so are `WeightedPLS` and every fold average: 1.10.0 had no
  score by unit for the average of the fold models on the test rows.
- Each step of a scikit-learn `Pipeline` that learns gets these weights, and a step without weights, such as `PCA`, is
  refused by its name. The scaler of `make_pipeline(StandardScaler(), Ridge())` counted each row once, without a
  message. When all units have the same number of rows, such a step runs: the weights change nothing in it. 1.10.0 refused it.
- `val_score`, `test_score` and `scores` of a prediction row count each unit once, as
  `best_score` does. In 1.10.0 they counted each row, so a table could rank the models in
  another order than the run.

### The rows that validate, decided by Core

- A dataset with folds or a partition `val` runs with several recipes of which only some have a
  splitter. It was refused. Each recipe is read apart, by the same rules as before.
- A splitter with a partition `val` and no test rows runs: the validation rows are the test rows, as
  the guide says. It was refused.
- A full retrain on a dataset with a partition `val` keeps these rows for the validation, as `run`
  does. It trained on them.
- `nirs4all.calibrate` recognises the training dataset of a model read from its `.n4a` file, when
  the samples have no names. It said that nobody could check.

- An object in the parameters of a saved recipe refuses a key beside `class` and `params`, and `_range_`,
  `_log_range_` and `_sample_` refuse a key that they do not read. These keys had no effect.

### More recipes in Core

- `{"exclude": MetadataFilter(...)}` removes its rows before the folds, from the validation
  too, and a warning counts them. The test rows stay.
- `KBinsDiscretizer` in `y_processing` learns its points once, from all the training rows of the
  run and never from the test rows. It learned them again in each fold.
- `warm_start` in `refit_params` works for networks and for every scikit-learn model that descends
  a gradient by samples, after other steps too. It was for `SGDRegressor` alone.
- `progress_callback` of `tuning` receives the finished trials after each new one. The search
  stops when it returns False.
- The text `nan` in the column that names the samples or the groups is a missing name.

### Explanations and instrument transfer in Core

- `nirs4all.explain` computes its values in Core with nirs4all-methods, for the complete
  recipe and whichever library runs its operators. A recipe whose steps are all affine gets
  exact values for each column. Another one gets sampled values, for groups of 20 columns
  when there are more than 20; `group_width` and `group_ranges` choose other groups.
  - `engine="shap"` and `engine="lime"` use these Python packages. They replace
    `explainer_backend`. `output` replaces `output_index`.
  - `explainer_type` takes `auto`, `linear`, `permutation`, `kernel` and `exact`. `tree` and
    `deep` are removed: a forest or a network is explained by its predictions.
  - Figures are drawn only when `visualizations` names them, so an explanation needs neither
    `shap` nor matplotlib.
  - A model of an earlier version is refused. Run its recipe again.
  - `explain_preflight` and `nirs4all.api.advanced_capabilities` are removed.
- `auto_transfer_preproc` runs in Core and in every language. The choice is made once, before
  the folds, and reads no target. Its options are `preprocessing_spec`, `depth`, `keep`,
  `top_k`, `merge`, `n_components` and `weights`. `preset`, `source_partition`,
  `target_partition`, `apply_recommendation`, `use_augmentation` and the stages are removed.
  The folds of the recipe compare the three best chains (`top_k`), with the targets. 1.10 took
  the first one alone: write `top_k: 1` for that.
- `nirs4all.analysis` is removed. The command `nirs4all transfer-choice` compares the
  candidates without a run.

### Runs in Core

- In a list of recipes or datasets, one that fails in cross-validation no longer stops the
  others. A warning says which one, and `result.failed_recipes` has its message.
- The model learns from `fit_transform` of a transformer that treats its training rows in another
  way, such as `TargetEncoder`. Its scores change, because the old ones read the target.
- `train_params` of the last model of a stack are used in the folds too. The scores of such a
  recipe change.
- `StackingRegressor(cv=...)` or `GridSearchCV(cv=...)` gives a warning when its own folds can
  separate the scans of a specimen.
- `top(by_repetition=...)` uses the method that the dataset declares, such as the median.
- A stack of classifiers reads the probabilities of its models, with or without
  `use_proba=True`. 1.10 read the numbers of the classes by default, which have no order.
- A list can hold a regression and a classification. It has no best recipe, and a notice says so.
- When one recipe of a list has a splitter and another one uses the `val` rows, a notice tells
  that their scores come from other rows. 1.10 always chose the recipe with the splitter.
- `nirs4all.run` gives each recipe to `nirs4all-core`, and returns its
  `RunResult`. An error in the recipe is raised at once.
  - The folds, the selection, the final fit and the scores are those of
    Core. Scores agree with those of 1.10 for the same seed. Copies of
    `sample_augmentation` and other random draws differ: Core has its own
    seed for each fit.
  - The rows have `dataset`, `variant_id`, `model_id`, `branch_name`,
    `preprocessings`, `n_samples` and `n_features`. They have no `chain_id`.
  - Core takes several sources, a `MultimodalDataset`, the folds and the
    repetitions of a dataset, `val` rows, rows without a target, every form of
    `refit`, `results_path`, and the chart steps on the data.
    `save_charts=True` writes them in `charts/` of the workspace.
  - A source of a `MultimodalDataset` can be an image, a series of one length
    or a table with words. A `MultimodalRegressor` gets each source by its
    name, and `tuning`, `_grid_` and `finetune_params` search its parameters,
    as `transformers__image__n_components`. A sample can lack a source with
    `missing_source_policy="zero_with_indicator"`; the run says how many do.
    A `DataProvider` makes its rows once. The `.n4a` file keeps these models.
  - In a dataset of several sources, `tuning` names a step by its own `name`:
    `{"name": "encoder", "transform": TensorPCA(2)}` and
    `encoder__n_components`.
  - `nirs4all.predict` takes a `SpectroDataset` with several sources, or files
    that give one, for a model of Core.
  - Core reads new files by their wavelengths or names, in every use of a model:
    `predict`, `explain`, `calibrate`, `robustness`, a transfer, `score_data` and
    `winner`. Bands in another order are put back in place, more bands are left out
    with a warning, and a missing band is refused by its name. An array is read by
    position, with a warning. It must have the columns that the model learned: one
    that still holds a band removed by `na_policy: remove_feature` is refused.
  - A `MultimodalDataset` with several rows for one of its
    `independent_unit_ids` is refused: Core counts each row once.
  - `val` rows without a splitter choose the model, and `cv_best_score` is
    their score, also for one model. The final model does not learn them.
  - A class that does not exist, or that refuses its parameters, stops the
    run before the first fit, also in one choice of `_or_`.
  - A recipe without a splitter has a validation score, from two folds.
  - `tuning` is the search of Core. `searches` of the result gives its trials,
    and `tuning_best_params` the chosen values under the names that you wrote.
    The workspace keeps these names too. The rows of `score_data` choose the
    parameters, and the final model does not learn from them, as in 1.10. A
    notice gives their number. The rows of `winner` are test rows, scored by Core. `storage` is
    a folder, and `study_name` the file of the trials in it.
  - `exclude` judges the spectra as the steps before it left them, also after
    `feature_augmentation`, `concat_transform`, a choice of transforms and in
    a search. SDK 1.10.0 judged the original spectra there, with a
    warning.
  - `nirs4all.calibrate` warns when the calibration rows trained the model of
    the result.
  - `nirs4all.predict` and `nirs4all.retrain` take this result, the row of its
    final model, or the `.n4a` file of its `export`. A transfer gives a model
    without scores, which `predict` takes and `export` writes. Core trains it,
    and says what each `.n4a` file holds.
  - `RunResult.export_model` writes the fitted model alone with joblib: the
    object of scikit-learn or of another library of the recipe. A model of
    nirs4all-methods is refused there: `export` writes it.
  - A row of a result holds its run. A row that another program rebuilt is
    refused by `predict` and `retrain`: pass the result or its `.n4a` file.
  - A metadata column that a dataset cannot hold, such as `group_id` or
    `partition`, is left out with a warning.
  - `n_jobs` computes the folds with several workers, and `-1` takes one for
    each processor. The scores do not depend on it. `checkpoint` names a file
    that keeps the finished folds, and the same call goes on from there after
    a stop. `progress` receives each finished task, and an error that it
    raises stops the run.
- `nirs4all.hosts.PythonHost` gives each operator to the Python library that
  runs it: PyTorch, TensorFlow, JAX, AutoGluon, then scikit-learn. A network is a factory
  with the decorator `framework`, or an object of its library.
  - Each fit of a network has its own seed, from the `random_state` of the run.
    1.10 seeded a run once, so the first weights of a fold and its scores
    differ. The same weights, rows and order of batches give the same numbers.
  - `patience` stops the training of a PyTorch or JAX network early. In 1.10 it
    changed nothing. With `patience` or `validation_split`, a part of the rows
    of each fit (a fifth, unless `validation_split` says otherwise) watches the
    training and the best weights come back. DAG-ML draws them with the seed of
    the fit, by class for a classifier, and keeps the rows of one sample or
    group on the same side. These rows are never those that give a score. Without the two, all the rows train the network, as before.
  - The archive holds the recipe of the network and its weights.
  - A binary classifier with two outputs trains in Keras without a written loss.

### Integer targets

- **Recheck every regression on integer targets.** This concerns targets such
  as moisture in whole percent, days, counts or grades, with 2 to 100
  distinct values, and a few distinct decimals between 0 and 1, when the
  dataset had no declared task. SDK 1.10.0 read
  them as class labels, numbered them 0, 1, 2..., and trained the regressor
  on these numbers. For targets 28, 40 and 29 the model learned 7, 18 and 8.
  Scores and predictions were in label numbers. In one example with targets
  from 20 to 35, the RMSECV was 0.496 and is now 2.481.
  - *Who is affected.* Regressors on undeclared integer targets, in every kind
    of pipeline. Targets that already are 0, 1, 2... keep their results, and
    so do classifiers and datasets with `task_type="regression"`.
  - *How to recognize it.* `y_true` in the stored results holds 0, 1, 2...
    instead of your values.
  - *What to do.* Train again. The model now learns the measured values. A
    model or `.n4a` file trained before keeps predicting label numbers, and
    nothing in the file shows it.
- **Search again a regressor whose targets are the numbers 0, 1, 2...**
  `finetune_params` of a regressor ranked its trials by balanced accuracy when
  the targets were exactly 0, 1, 2... without a declared task, although the
  run itself reported an RMSE. It now ranks them by RMSE. A search with its
  own `metric` keeps its results.
- **Recheck every regression whose targets were text or held an empty Python
  value.** SDK 1.10.0 sorted the texts and trained the regressor on their
  ranks. One cell such as `<LOD`, `n.d.` or `1,234.5` was enough to turn a
  whole target column into ranks, also from a CSV file. The old scores look
  better than the right ones: an RMSECV of 11.8 in one example is now 32.2.
  - *Who is affected.* Regressors without a declared task, on arrays of
    strings (`"28.06"`), on object arrays with `None`, and on arrays or files
    with a cell that is no number. Files with only numbers and empty cells
    were read correctly.
  - *What changes.* Numbers written as text are read as numbers. In a
    regression, a cell that is no number is a missing target. A warning names
    the cell, and its row takes no part in the fits and scores.
    `na_policy="abort"` refuses it. With `task_type="regression"`, SDK 1.10.0
    refused such a cell. It is now read in the same way.
  - *Separators.* A regression refuses a target column written entirely as
    `1,234.5` or `1234,5`. SDK 1.10.0 trained on ranks: the RMSECV was 7.3 in
    one example, where the right value is 210.7. Write `1234.5`. Targets in a
    file such as `0,57` or `2,0e+01` are refused too. For the first form, declare
    `decimal_separator: ","`. Write the second one `2.0e+01`.
  - *What stays.* A classifier keeps its text labels. A regressor on text
    without any number, such as `"low"` and `"high"`, still learns the label
    numbers.
- The model decides the task and the default metric: a regressor is scored
  with RMSE and a classifier with balanced accuracy, whatever the target
  values. Networks and AutoGluon follow the task of the dataset.
- **Recheck your own models written `class MyModel(BaseEstimator, RegressorMixin)`**,
  the usual order before scikit-learn 1.7. On whole-number targets SDK 1.10.0 took
  them for classifiers. In one example the predictions were 17.0 and 7.5, and are
  now 38.5 and 28.3. After a new training, the `.n4a` file of a classifier with the
  bases in this order predicts your labels, `mid` where SDK 1.10.0 gave 2.0. The same holds
  for `GridSearchCV` around such a model, for `StackingRegressor` without a
  `final_estimator`, and for a regressor that holds a classifier in `model`. A model without
  `RegressorMixin` or `ClassifierMixin` still needs `task_type="regression"` in the dataset.
- **Recheck a classifier of yours written `class PLSDA(PLSRegression, ClassifierMixin)`.**
  scikit-learn takes it for a regressor, because of its first base. SDK 1.10.0 gave
  an RMSE on the class numbers, and its file predicted 0, 1, 1. A class with
  `ClassifierMixin` is now scored with balanced accuracy, and its file predicts your labels.
- **Recheck every result of an XGBoost model beside a choice, in a scikit-learn `Pipeline`, in
  `GridSearchCV`, `MultiOutputRegressor` or `TransformedTargetRegressor`, or after `retrain`.**
  The run used the default parameters, 100 trees of depth 6, in place of yours, without a
  message. In one example with 30 trees of depth 2, the RMSECV was 3.02 in place of 2.81.
  LightGBM lost only the parameters that are not in its signature, such as
  `feature_fraction`, `bagging_fraction` and `reg_sqrt`. Your own classes that take their
  parameters through `**kwargs` had the same defect. All parameters are now used. An
  XGBoost model alone in a recipe without a choice was right.
- **Recheck a random forest, extra trees or bagging regressor with `max_features=1`** in a scikit-learn
  `Pipeline` or after `retrain`. The run used all columns (the default `1.0`) in place of one. In one
  example the RMSECV was 1.24 in place of 1.44.
- **Recheck a class of yours that passes arguments to its parent class through `**kwargs`**, such as
  `super().__init__(**kwargs)`. The run used the defaults of the parent, as SDK 1.10.0 did: one example gave an RMSECV
  of 2.027 in place of 1.645. These arguments are now used. A class that keeps an argument under another name,
  such as `self.p = power`, had the same defect inside a `Pipeline` and is refused.
- The `train_params` of a search accept number keys, as in `class_weight={0: 1, 1: 40}`.
- **Recheck a model of yours that takes a member of an `Enum`.** The run gave it a text, as SDK 1.10.0 did, and the
  RMSECV was 1.006 in place of 0.871 in one example. The member is now used.
- A splitter, a function that Python can import and a NumPy function run as arguments: `RidgeCV(cv=KFold(5))`,
  `GridSearchCV(..., cv=KFold(3))`, `KNeighborsRegressor(weights=my_function)`, `FunctionTransformer(np.log1p)`.
  A search with `finetune_params` accepts them too. SDK 1.10.0 stopped with an error of scikit-learn.
- A key that no run reads now gives a warning in more places: in `_range_` and `_log_range_`, in the search
  space of a parameter (`"logg": True`), in `concat_transform`, beside `transformer` in `sample_augmentation`,
  and in a nested component (`"param"` in place of `"params"`). At the root of a recipe (`random_stat`), it stops the run.
  `target_size` and the other options of a balance give one without `balance`.
- **Recheck a recipe with `RFECV()`, `RFE()`, `KMeans()` or a `Pipeline` that ends with one of them before a model.**
  It runs as a second model, as in SDK 1.10.0, and the next model gets the data without it. A warning now says so and
  names `{"preprocessing": RFECV(...)}`, which makes it a step.
- **Classes given as `datetime` or `datetime64` are refused.** SDK 1.10.0 trained the model, and its file predicted
  numbers such as 1577836800.0. Write them as text, `y.astype(str)`. Objects of `datetime.date` still work.
- An outlier detector of scikit-learn in `exclude` is refused with the name of the filter to use, `XOutlierFilter`.
- **An argument that the text of a recipe cannot hold is refused**, for example
  `RandomForestRegressor(random_state=np.random.RandomState(4))`, a lambda, a set or a `Path`. The message names the class, the argument and what to write: `random_state=4`. The same
  holds for a splitter beside a choice or a range. SDK 1.10.0 stopped too, with an unclear message.
- `retrain(mode="full")` accepts a model that `tuning` found with its preprocessing. It stopped with "StandardScaler
  instance is not fitted yet". All steps of the chosen structure are fitted again.
- `retrain` accepts a model with number keys in a parameter, such as `class_weight={0: 1, 1: 5}`. The exported
  file held the keys as text, and scikit-learn stopped, as with SDK 1.10.0. Export such a model again: a file
  that already exists keeps its text keys.
- **Recheck a Keras network that you compiled yourself.** The run compiled it again with Adam, a learning
  rate of 0.001 and the default loss, without a message, as SDK 1.10.0 did. In one example the RMSECV was 4.65
  in place of 1.47. What `model.compile()` chose is now used, except what `train_params` names. The targets of
  a classifier are class numbers: a loss for one-hot targets becomes `sparse_categorical_crossentropy`, and a
  warning says so when the loss had other options.
- **Recheck a `sample_augmentation` with an entry such as `{"StandardScaler": {}}`**, the
  form of a former page of the guide. SDK 1.10.0 ran it without any augmentation and
  without a message. It is now refused. Write `{"class": "sklearn.preprocessing.StandardScaler"}`.
- **Recheck a `{"merge": "features"}` after your own transformer with a method named
  `split`.** SDK 1.10.0 left this transformer out without a message, and the branch gave the
  raw spectra: 1.391 in one example, where the right error is 1.431.
- A regressor on whole numbers beside a text target, such as moisture and a grade
  `low`, `mid`, `high`, learns the measured numbers, as in SDK 1.10.0.
- `bool` targets are stored as the whole numbers 0 and 1.
- Bins declared in `y_processing`, such as `RangeDiscretizer(edges=...)`, cut
  the measured values. On integer targets SDK 1.10.0 cut the label numbers.
- `{"model": {"_or_": [PLSRegression(3), LogisticRegression()]}}` on **two
  classes** still ranks both by balanced accuracy. The regressor learns 0 and 1
  and now predicts the nearest class: a PLS regression is then a PLS-DA. SDK
  1.10.0 rounded its output without a limit, so -0.6 was class -1 and counted as
  an error (0.750 instead of 0.760 on 96 samples). It also returned the decimal
  number, where `predict` now returns the class.
- The same choice on **three classes or more** is refused. SDK 1.10.0 fitted the
  regressor on the class numbers as a quantity (balanced accuracy 0.557, against
  0.760 for PLS-DA). Use a classifier, such as `PLSDA` of `n4m.roles`.
- A classifier of two classes behind `{"y_processing": StandardScaler()}` now
  has the right test score for the mean of the folds. SDK 1.10.0 read the scaled
  numbers -1 and 1 as classes (balanced accuracy 0.300 instead of 0.689 on 90
  samples). The cross-validation score and the final model stay.

### Data partitions

- **Scores of every run change slightly.** Spectra and numeric targets keep
  their 64-bit values from the data to the model, in training, `predict`,
  `explain`, `retrain` and the previews. SDK 1.10.0 rounded them to 32 bits. The
  same recipe on the same data now gives the same score in Python as in Core, R,
  Octave, JavaScript and Rust, and as scikit-learn alone. A `float32` array is
  converted without a change of value.
  - *What changes.* Linear models change by about one part in a million. A tree
    model or a selection of wavelengths can take another split or another
    wavelength: the RMSECV of a genetic selection went from 0.1129 to 0.1147 in
    one example, and tree models can change by several percent on a small dataset.
    `Ridge` with a small penalty on wide spectra was solved in 32 bits: its
    RMSEP changes by up to 0.05 %, and one prediction can change by a few percent.
  - *What stays.* Neural networks compute in 32 bits. Images and series keep
    their own type. An `.n4a` file made before still predicts: the largest
    difference in 14 recipes was 6.3e-6.
  - *What to do.* Nothing in most cases. Train again if the targets need more
    than seven digits, such as whole numbers above 16,777,216. The spectra take
    twice the memory in the dataset.
- A warning gives the number of rows without a target. They take no part in the
  fits and scores, as in SDK 1.10.0, which said nothing. In a CSV file, a class
  named `None`, `NA` or `null` is read as an empty cell. To keep it, set
  `train_y_params` and `test_y_params` to
  `{"keep_default_na": False, "na_values": [""]}`.
- A warning gives the number of training rows that no fold names, for example
  12 of 48 with `ShuffleSplit(1, train_size=0.5, test_size=0.25)`. The final
  model does not learn from them, as in SDK 1.10.0, which said nothing.
- **Recheck comparisons of models without a splitter or validation data.** SDK
  1.10.0 chose the winner on the test rows, so its test score was too good. In
  one example the exported model changed from `alpha=0.001` to `alpha=3000` when
  only the test targets changed. Such a run now has no winner. Add a splitter,
  or choose a model yourself with `result.export(..., source=row)`.
  - *One model.* Its test score stays in `best_score`, `result.top()` and
    `result.models`. `result.models[...].cv_score` is `None`, where SDK 1.10.0
    repeated the test score.
  - *Rows of one model.* `result.best`, `result.final` and `result.top()` give
    the test row, as after a cross-validation. SDK 1.10.0 gave the training row
    first, with the same score. Code that reads `result.best["y_pred"]` now
    gets the test predictions; `result.top(rank_partition="train")` gives the
    training row. For a classifier, `best_rmse` and `best_r2` are `nan`, as
    after a cross-validation.
  - *One model on several datasets.* There is no common winner either. SDK
    1.10.0 took the dataset with the lowest test error. Use
    `result.top(dataset_name=...)`, and `source=row` to export.
  - *A list where only some pipelines have a splitter.* The best model is
    chosen among the pipelines with a validation score. A warning names the
    others. SDK 1.10.0 compared a test score with a cross-validation error: in
    one example it chose the model without a splitter.
- **Recheck a list of pipelines where a `by_metadata` branch won.** When all the
  training rows of one site are in one fold, the cross-validation has no
  prediction for this site. The score of the branch then left these rows out, and
  was compared with scores on all rows. In one example the branch won with an
  RMSECV of 0.66 on 32 rows, against 23.5 on 48 rows, and its test RMSE was 14.3.
  Such a pipeline is now left out of the choice of the best model, with a warning
  that gives the number of rows. Run it alone to use its model.
- **Recheck a model that you took from the first row of `result.top()`.** After
  a cross-validation of several models, SDK 1.10.0 placed the final models by
  their test score. The first row could be the model with the worst
  cross-validation error: RMSECV 6.677 in a test, where the best was 1.806.
  All rows are now ordered by their validation score, also with another
  metric, such as `result.top(rank_metric="r2")`.
  `result.best` and `result.top(score_scope="refit")` do not change.
- `best_val` in `WorkspaceStore.list_pipelines()` is now always the score of all
  validation rows together, and `best_test` the test score of the final model. In
  SDK 1.10.0 both came from the first row of `result.top()`, so they could belong
  to one fold: 0.650 and 1.049 in a test, where they are 0.764 and 0.893 now.
- `run(..., random_state=...)` now fixes the draws of `_sample_` and `_or_`
  with `count`. In SDK 1.10.0 they changed at every run. A random model without
  a seed has its own seed in each fit, which comes from that of the run. In SDK
  1.10.0 a named branch continued the random numbers of the branch before it.
- **Recheck runs on a `SpectroDataset` that you filled yourself, when
  `add_metadata` got more or fewer rows than the samples.** Rows are paired by
  position, so SDK 1.10.0 gave the next partition the groups and values of other
  samples. A run now refuses such a dataset, and names the counts for targets too. A
  partition can still have no metadata, and a warning says when rows go to an earlier
  partition that had none. Files and arrays were already checked.
- **Recheck runs on data that you augmented with
  `dataset.augment_samples(data, ["raw"], ...)`.** The dataset ignored
  `data` and stored a copy of each original spectrum. It now stores the
  values you give.
- A dataset augmented before `nirs4all.run` now trains, with or without a
  splitter. Synthetic rows stay in the training side of their original
  sample and are never validated. The run refuses synthetic rows outside
  the training partition, and a processing that only they have.
- A training prediction with augmented rows names the original sample of each
  row in `metadata["origin_sample_id"]`, also in the workspace.
- **Recheck runs that used an `n4m` augmenter without a seed**, if it has no
  `variation_scope` parameter (25 augmenters, for example linear drift). Every
  row of the step got the same draw: 24 equal spectra gave 24 equal copies.
  Each row now gets its own, with seed 0 plus its position, and
  `result.per_dataset[<dataset>]["augmentation_seeds"]` lists the seeds. The
  other augmenters, and runs with a seed, keep their values.
- **Recheck `sample_augmentation` steps where an `n4m` augmenter without an
  axis (for example `GaussianNoise`) comes before one that uses it.** The
  second one then got channel numbers instead of wavelengths:
  `InstrumentBroaden`, `LinearDrift`, `LocalWarp`, `MagnitudeWarp` and
  `WavelengthShift` changed. On 60 channels from 1100 to 2280 nm the slope of `LinearDrift`
  was 20 times too small. `Temperature`, `Moisture`, `ParticleSize`,
  `EMSCDistort` and the detector and edge effects were refused. Each
  augmenter now gets the axis in any order.
- **Recheck `sample_augmentation` steps with `variation_scope="batch"` and
  `count` above 1.** With one augmenter, every row got its own draw, as with
  `"sample"`. With several, all copies that one augmenter made of a spectrum
  were equal: two augmenters and `count: 4` gave 48 different rows out of 96.
  The rows of one copy now share a draw, as with `count: 1`, and each copy has
  its own. Copy `k` uses the seed plus `k`. This concerns the nine augmenters
  with a `variation_scope` parameter, for example `GaussianNoise`.
- **Recheck runs with `spline_y_perturbations` and
  `variation_scope="batch"`.** The perturbation depended on validation rows.
  It is now drawn inside each training fold.
- A sample augmenter that learns from data no longer learns from the rows
  that it has just generated.
- **Recheck runs with your own sample augmenter that learns from targets.** SDK
  1.10.0 gave it no targets. It now receives those of the training rows. In one
  example the RMSECV goes from 1.365 to 1.448.
- **Recheck runs with several augmenters when one of them changes `X` in place**,
  for example with `X *= 1.1`. The others could receive the changed spectra. Each
  one now gets its own copy. In one example the RMSECV goes from 1.4772 to 1.4755.
- `fit_inputs` accepts `target_source` and `target_partition` in native
  Methods runs (DS, PDS, SAPS, local centering, domain-invariant PLS).
- Kernel, Gaussian process and local PLS models store training spectra. They
  run when the model step has `allow_training_rows_in_artifact: true`.
- With a declared test set, pipelines that end with a Methods recipe step
  retain predictions from each fitted fold even when `refit=False`.
  Inspect them with `result.predictions.filter_predictions(partition="test",
  load_arrays=True)`. The fold models still use only their training rows.
- A `SpectraTransformerMixin` step with its own `fit` receives the measured
  wavelengths on transformation. SDK 1.10.0 refused the run unless this
  `fit` stored them through the base class. A feature index still cannot
  stand in for a physical wavelength.
- **Recheck models that you chose with `val_x` and `test_x` in the data, and no
  splitter.** SDK 1.10.0 left the validation rows out without a message and
  chose on the test rows. The validation rows now choose, and the test rows
  only measure. The test score of a single model does not change.
  - *With a splitter.* The folds choose, as before. A warning now says that the
    validation rows are not used. In a test, the RMSECV of 0.433 and the test
    RMSE of 0.422 stay the same.
  - *Without `test_x`.* The validation rows measure the model, as before: a test
    RMSE of 0.309 in the same test. If they choose between several models, the
    winner stays the same and its error is in `cv_best_score`. It is no longer
    also given as `final_score`, because these rows made the choice.
  - *Tuples.* A tuple that declares `val` needs an explicit `test` selector to
    keep other rows for testing.
- `val_x` without `val_y` beside training data is refused. SDK 1.10.0 loaded these
  rows as test rows.
- An n4m step such as `roles.SNV` runs after a step that fills empty cells, such as
  `SimpleImputer`. SDK 1.10.0 refused the data with a message about JSON. Before an imputer,
  a step that spreads an empty or infinite cell over the whole spectrum, such as SNV, is still
  refused, also in a branch.
- **Recheck runs on several sources with an empty or infinite cell** before an n4m step such as
  SNV and a model that accepts missing values. SDK 1.10.0 trained on a spectrum that SNV had
  emptied, without a message. The run is now refused, as with one source.
- A flat spectrum stays flat after `SavitzkyGolay`, so SNV after it gives zeros. In SDK 1.10.0
  the filter left a rounding error, which SNV scaled to values up to 28 or not, depending on the
  level of the spectrum: an RMSECV of 1.596 or 1.685 in one example, where 1.609 is right.
- `roles.MSC` and `roles.EMSC` refuse a constant spectrum, whose slope on the reference is zero.
  SDK 1.10.0 divided by a rounding error. A `MinMaxScaler` before `MSC` can make such a
  spectrum: a sample with the lowest value at every wavelength. Put `MSC` before the scaler.
- A test partition without targets, such as new samples given as `test_x` without `test_y`,
  no longer stops the run. The model is trained, validated and refitted. The new samples get
  predictions without a score, in the partition `"prediction"`, and a warning says so, as with
  a column of empty cells.
- A step that accepts missing values, such as `StandardScaler`, runs before
  `sample_augmentation`, for a model that takes them. SDK 1.10.0 said that the replay of the
  transform differs.
- **Recheck runs on `(X, y, {"train": 18})`, and on masks or slices in this form,
  when `y` is a pandas Series.** SDK 1.10.0 chose the rows of `y` by their index, so
  after `train_test_split` the targets belonged to other spectra: an RMSECV of 1.989
  in one example, where the right value is 1.464. X and `y` are now paired by
  position, as in `(X, y)` and in the dict form. A DataFrame, refused before, works.
- `DatasetConfigs.from_io_infer` now shows the warnings of its plan, for example
  when a folder holds both validation and test files and neither is loaded.
- `DatasetConfigs.from_io` and the dataset preview read `val_x`, `val_y` and
  `val_group` as the validation partition, as `DatasetConfigs` does. They read
  them as test data before.

### Several sources

- **Recheck every run on two sources or more with a step before the model.** A
  step now reads each source alone, as with the `legacy` engine of SDK 1.3. SDK 1.10.0
  gave it the joined row of all sources: SNV mixed a spectrum with the markers beside it, and one
  `PCA(3)` served all sources. In one example with SNV the RMSECV was 7.720 and is
  now 9.820. With `PCA(3)` it was 7.288 and is now 7.468. These are the
  values of scikit-learn.
  - *Who is affected.* All steps on spectra before the model or a merge, with
    scikit-learn and `n4m.roles` steps, in `concat_transform`,
    `feature_augmentation`, branches, choices, stacks, searches and residual
    models, also after `rep_to_sources`. Datasets with one source keep their
    results, and so do `by_source` branches.
  - *What to do.* Train again. To give the joined row to a step, write
    `{"merge_sources": "concat"}` before it. A file trained before keeps its
    predictions.
- `{"merge": "features"}` accepts steps before the branches and after the merge with
  several sources. Its columns come branch by branch, then source by source.
- `{"merge_sources": "concat"}` now also stands before branches, choices,
  `feature_augmentation`, `y_processing` or several models. It is refused before
  `sample_augmentation`: place it after.

### Branches by metadata

- **Recheck recipes with a transform in a `by_metadata` branch and the model
  after `{"merge": "concat"}`.** Each group now fits its transform on its own
  training rows. SDK 1.10.0 fitted every transform on the rows of all groups.
  On three sites with different offsets and scales, `StandardScaler` per site
  before a ridge regression changes from an RMSECV of 2.149 to 0.437, and
  from 2.462 to 0.506 on the test rows, the values of scikit-learn with one
  scaler per site.
  - *Who is affected.* Transforms that learn from the training rows, such as
    scalers, MSC and PCA. Row-wise steps such as SNV keep their results, and
    so do branches that also hold the model.
  - *What to do.* Train again. A file trained before keeps its transforms.
  - *Folds without training rows for a group.* The transform of that group
    learns from all training rows of the fold, as in SDK 1.10.0, and a warning
    names the group.
- **Recheck the scores of a `by_metadata` model branch without a merge.**
  `cv_best_score`, `best_score` and `result.models` now cover the rows of all
  groups, as with `{"merge": "concat"}`. SDK 1.10.0 gave the scores of the
  group that was easiest to predict: 0.156 in cross-validation and 0.141 on
  the test rows, where all rows together give 0.718 and 1.944. The scores of
  each group stay in `result.predictions` and in `result.top()`.
- Test rows of a group without training rows have no model. The scores leave
  them out, as in SDK 1.10.0, and a warning now gives their number and their
  group. A second warning gives the number of training rows that no fold can
  predict because all training rows of their group are in the validation part.
- The final model and test predictions of a group that no fold can score are
  in the result. SDK 1.10.0 left them out without a message.
- The class probabilities of a group have one column for each class of the
  training rows. A class that the group lacks has probability zero.
- `_or_` in a `by_metadata` branch before `{"merge": "concat"}` gives the scores
  and predictions of all groups together, as without the merge. SDK 1.10.0
  finished with a score of `nan`.

- An empty cell of a text column in `metadata` can be `None`, `NaN` or `pd.NA`, as pandas writes it. `NaN` in a
  mapping of arrays stopped with `'float' object is not an instance of 'str'`, in training and in prediction.

### Runs without a seed

- **Compare again runs made without `random_state`.** Such a run now uses seed
  91. A forest, a network, a shuffled splitter, `PCA(5)` on more than 500
  columns or a `_sample_` search gives the same result each time. In SDK 1.10.0
  each run gave another result.
  - *What changes.* `np.random.seed(...)` before `nirs4all.run` no longer
    decides the run. In one example, a forest after `np.random.seed(7)` had an
    RMSECV of 1.179. It now has one value, whatever the caller did before.
  - *What to do.* To choose the seed, pass `random_state`, or write it at the
    root of the pipeline definition. SDK 1.10.0 ignored the second one.
  - *What stays.* Runs with `random_state` and runs without a random step keep
    their results, except in the cases below. So do native PLS searches, Methods
    multimodal models and `tuning.seed`, which had a fixed seed already.
  - *Your own classes.* A class that draws random numbers must take its seed from
    its parameter `random_state`. With `np.random.default_rng()` or
    `default_rng(None)` in its code, each run still gives another result.
- A run without `random_state` leaves the Python, NumPy and PyTorch generators
  of your session as they were. Runs in several threads at the same time do not.
- The workspace and the `.n4a` archive record the seed. `retrain` uses it,
  unless you pass `random_state`.
- Models by source and Methods multimodal models use the recorded seed too. With
  `N4A_DAGML_INPROCESS=0`, the forest of a source used 12345.
- **Compare again runs with `random_state` that use one of these steps.** SDK
  1.10.0 ignored the seed there, and the result changed at every run:
  - `sample_augmentation` with several transformers, or with `balance`, and
    no `random_state` of its own;
  - several models after one shuffled splitter without a seed;
  - `run(tuning=...)` with `score_data`, for models without a seed and for the
    Optuna sampler without `tuning.seed`.
- A function that you call outside a run still draws new values at each call
  when you give no seed, as in SDK 1.10.0. This concerns `nirs4all.generate`,
  its variants, the generators and simulators of `nirs4all.synthesis`,
  `random_sample`, `stratified_sample` and `kmeans_sample`. Pass `random_state`
  (`seed` for the samplers) to get the same values each time.
- `auto_transfer_preproc` and `TransferPreprocessingSelector` rank equal scores
  in the order of the candidates. In SDK 1.10.0 the candidate whose thread
  finished first won: with the same rows as source and target, 12 identical
  calls gave 6 different winners.
- `CSVVariationGenerator`, `RealDataFitter`, `RealBandFitter`,
  `compute_spectral_properties`, `compute_adversarial_validation_auc`,
  `compute_spectral_realism_scorecard` and `validate_against_benchmark` use
  seed 0 by default. The same data give the
  same files and the same measures. Pass `random_state=None` for new draws.

### Moved to Nirs4all Core and its packages

The Python package becomes a binding of Nirs4all Core with the controllers of the Python
libraries. These parts left it:

- **Breaking:** `nirs4all-io` reads dataset configurations and files.
  `nirs4all.data.{loaders,parsers,detection,schema,serialization,config_parser,performance}`
  are removed. Relative paths in a JSON or YAML file start at its folder. `.xls`, `.tar*`,
  `.bz2` and `.xz` files are refused. The targets of `train_y_filter: [6, 3]` keep the order
  of the file. The `folds` of a configuration are used.
- **Breaking:** `nirs4all-io` reads fold files. A row number that is not an integer is refused.
- **Breaking:** `detect_task_type` has no `threshold`: `nirs4all-io` detects the task.
- **Breaking:** DAG-ML expands the recipe generators. A draw without a seed uses the seed of
  the run or 0, and says so. `get_keyword_registry()` returns the words of a recipe with
  their place, status and text. Its schema and JSON functions, `validate_spec`,
  `_depends_on_` and the Run entities of `nirs4all.pipeline.run` are removed.
- **Breaking:** Core computes the report table. `result.report()`, also on `Predictions`,
  gives one row for each model of each dataset: the cross-validation score, the mean of the
  folds, the test scores, every metric and the statistics of the true values of each
  partition. `PredictionResult.summary()`, `nirs4all.visualization.reports` and
  `nirs4all.visualization.naming` are removed, and so is `report_naming="auto"`, which was
  `"nirs"`. The last line of a run names the metric: `cross-validation rmse=2.14`.
- **Breaking:** Core computes and draws the charts of predictions, scores, spectra, folds and
  targets. `nirs4all.visualization.chart(name, result, dataset, **options)` gives a chart to
  save as SVG or PNG, with its numbers and a matplotlib figure for those who ask.
  `PredictionAnalyzer.plot_top_k`, `plot_confusion_matrix`, `plot_histogram`, `plot_heatmap`
  and `plot_branch_heatmap` are removed, and so are the chart classes behind them and
  `nirs4all.visualization.chart_utils`. The steps `chart_2d`, `fold_chart` and `y_chart` keep
  the picture of Core. They have no option left: `include_excluded`, `highlight_excluded` and
  `layout` are refused, as is an unknown one. A step gives one picture for all sources.
- **Breaking:** `nirs4all` starts the commands of Core: `recipe-check`, `dataset-check`,
  `workspace-runs`, `workspace-best` and the others that `nirs4all help` lists. They have named
  options and print JSON. The groups `workspace`, `config`, `dataset`, `artifacts`, `workflow`,
  `results` and `tuning`, and `nirs4all.cli.commands`, are removed. `--version`,
  `--test-install` and `--test-integration` stay. The migration page has the new form of each
  command.
- **Breaking:** `nirs4all.config` has `CacheConfig` only. `validate_pipeline_config`,
  `validate_dataset_config`, `validate_config_file` and `PIPELINE_SCHEMA` are removed: the
  commands `recipe-check` and `dataset-check` of Core check the files. `jsonschema` and
  `referencing` are no longer installed with the package.
- **Breaking:** `nirs4all.core.logging` has `get_logger`, `configure_logging`,
  `configure_run_logging` and `reset_logging`. `log_file` is the path of a file. The progress
  bars, the contexts, the rotation of the files and the formats are removed; a handler of
  Python can be added to the logger `nirs4all`, and a run now keeps it. nirs4all no longer
  changes the class of the loggers of other packages.
- **Breaking:** the generation of synthetic spectra is removed: `nirs4all.generate`,
  `nirs4all.synthesis`, `generate_preflight` and the variable `N4A_GENERATE_PLUGIN`. It has no
  replacement in this version.
- **Breaking:** `push_results`, `push_archive`, `fetch_archive`, `pull_scores` and
  `pull_public_scores` are in `nirs4all_providers.server`.
- **Breaking:** the functions that served the old Studio are removed:
  `nirs4all.api.{inspector_*,library_playground,dataset_documents,dataset_inspection,native_capabilities}`,
  `studio_scientific_job_v1` and `v2`, `studio_run_detail_http_inputs_v1`,
  `WorkspaceStore.get_studio_run_detail_v1`, `nirs4all.analysis.playground_*` and
  `compute_pca_projection`. So are `nirs4all.data.{selection,repetition_detection,meta_features}`,
  `MinimalArtifactProvider` and the variable `N4A_DAGML_HPO_MODE`, which nothing used.

### Loading files

- **Recheck a model trained on instrument files that you read with
  `nirs4all_formats` without naming the signal.** A file can hold several signals.
  Formats 0.5 opened some files on a reference, not on the sample.
  - *Who is affected.* Avantes `.Raw8` and `.IRR8` files, and Ocean Optics `.jdx`,
    `.JazIrrad` and `.jaz` files: they gave the dark reference. Spectral Evolution
    `.sed` files gave the counts of the white reference in three of our samples.
    SCIO `.csv` exports and ARM MFRSR `.nc` files gave raw counts.
  - *What changes.* Formats 0.6 opens the spectrum of the sample.
  - *What to do.* Read the files again and train again. A model trained on the former
    signal needs the same signal for new files: name it, for example
    `to_numpy(signal="dark_reference")`.
  - *What stays.* Files with one signal, and each call that names its signal.
- **`target_column` works.** The documentation shows it in five places, but SDK
  1.10.0 refused it for CSV and Excel files with an error about pandas, and
  ignored it at the root of the configuration. The named column is now the
  target, and it is never a feature. It can hold text classes. A name that the
  file does not hold is refused. For `.npz` and `.mat` arrays, which have no
  column names, the option gives a warning and has no effect, as before. With
  `target_column` at the root, a dataset that had no target now has one.
- **Load the data again if you wrote `key`, `variable`, `sheet_name` or
  `member` at the root of a dataset configuration.** SDK 1.10.0 ignored them
  there, although it accepts the other loading options at the root, and read
  the first table of the file.
  - *What changes.* The declared table is read for the feature files (`.npz`,
    `.mat`, Excel and archives). A name that the file does not hold is refused.
  - *What stays.* The same options in `train_x_params` or `global_params`
    worked before and still win. Target and metadata files do not use the
    options of the root: declare their table in `train_y_params`.
- **Load a CSV file again if you wrote `has_header` as text.** SDK 1.10.0 read
  `"false"` as true, so the first sample became the header and was lost. The words
  `true`, `false`, `yes`, `no`, `on`, `off` and the numbers 0 and 1 are now read
  as they are written. Any other value is refused.
- **Load files without a header again if you declared `header_unit: none`.**
  The documentation describes this value as "No header row", but SDK 1.10.0
  still read the first row as column names and lost the first sample of X, y
  and the metadata.
  - *Who is affected.* CSV and Excel files whose first row holds only numbers,
    with `header_unit: none` and without `has_header`.
  - *What changes.* The first row is a sample. The dataset has one more row,
    so scores change. This includes a first row of X that rises or falls steadily.
    Band names that lie among the values of the spectra are then a sample too.
  - *What stays.* Names of text, evenly spaced band names and the names 0, 1, 2...
    that pandas writes are still a header, and `has_header` still decides when it
    is declared.
- **Load a CSV file again if it has a title line above the band names.** SDK 1.10.0
  kept only the last band and read the band names as a sample, without a message:
  an RMSECV of 322.28 in one example, where the right value is 1.234. Such a file is
  now refused, and the message names `skiprows`. A title of a file with one or two
  columns is not recognized.
  - *Two or more unnamed columns before the named ones* look the same and are refused
    too, where 1.10.0 read them as row names. Declare them: `index_col: [0, 1]`.
- **Check every result whose training, test or new data name other bands, or the
  same bands in another order.** SDK 1.10.0 matched the columns by position,
  without a message. In one example the test RMSE was 60.48 when the test file
  listed the bands from last to first, and 24.25 when the two files had each
  lost another band. The right value is 0.0001.
  - *Who is affected.* Train, validation and test files, each source of several,
    the score data of a tuning, and `predict`, `Session.predict`, `explain`,
    `calibrate` and `retrain(mode="transfer")` on new data. Typical causes are a
    descending axis in one file, two instruments, and an export with other
    columns.
  - *What changes.* The same bands in another order are put in the order of the
    training data, with their headers. Other bands are refused when all names
    are plain numbers in the same `header_unit` and one lies half a band step
    or more from the training band. nm and cm-1 are not converted.
  - *What to do.* Load the data and predict again. Keep the same bands in every
    file. Declare `has_header: false` for a file without a row of band names:
    if its first sample is read as names, the data can now be refused.
  - *What stays.* Data without band names on one side is matched by position. So
    are names written differently (rounded, `V1`), with a warning: check these
    columns. `1000`, `1000.0`, `1000 nm` and `X1000` are one name. Files in two
    units, as nm and cm-1, are refused: write the bands of both in one unit. A model file made by SDK 1.10.0 does not hold its bands, so new data for it
    is not compared.
- **Check every result obtained with `na_policy: remove_feature` when training
  and new data had gaps in different bands.** The policy removes a band on the
  evidence of one file. When the training file lost 1300 nm and the test file
  1100 nm, both kept the same number of columns, and SDK 1.10.0 read 1200 nm as
  1100 nm without a message. The RMSE was 19.01 in one example, where the same
  bands give 0.0001.
  - *Who is affected.* Train, validation and test files, one source of several,
    the score data of a tuning, and `predict`, `explain`, `calibrate` and
    `retrain(mode="transfer")` on a file with a gap in another band.
  - *What changes.* The training file decides which bands remain, and the same
    bands are dropped from the other data. A gap in a band that the training
    data keeps is refused, and the message names the band. Models and `.n4a` files now record their training
    bands. A file made before does not have them: the first gap in new data
    gives a warning that nothing can be checked.
  - *What to do.* Remove the same bands from every file, or use another policy
    such as `remove_sample`.
  - *What stays.* The same gap in every file, a file that never held the removed
    band, and files without gaps give the same results. A gap in the training
    file only is now accepted. Columns numbered again after a gap are read by
    position, with a warning.
- **Check every result on a file that holds spectra and target, when the target
  was chosen with `train_y_filter`, `val_y_filter` or `test_y_filter` and the
  policy was `remove_feature` or `replace`.** SDK 1.10.0 applied the policy
  before it took the target out. A missing value in an earlier band moved every
  column, so `train_y_filter: [3]` read the next band as the target and the
  target as a band, without a message: 1.3 instead of 459.68 in one example.
  - *Who is affected.* With `remove_feature`: a position from the start with a
    gap before the target, a position from the end (`[-4]`) with a gap after
    it, and a target with a missing value, which was dropped so that the next
    band took its place. With `replace`: a target with a missing value became
    0 or the value of the next band, and `forward_fill` or `backward_fill`
    could copy the target into the band beside it.
  - *How to recognize it.* `y_true` in the stored results holds band values.
  - *What changes.* The positions count the columns of the file, and the policy
    changes only the bands. A missing target stays missing, as for a target in
    its own file. A last column, refused before as out of range, is now read.
    A target of text is now refused: it is read as numbers here. With
    `remove_feature` it was dropped, and with `replace` the model trained on
    zeros. Choose it with `target_column`.
  - *What to do.* Train again.
  - *What stays.* A target chosen by `target_column` or in its own file, files
    without gaps, and the other policies.
- **The loader now says what it guesses.** Values and results stay the same.
  Each case below was silent in SDK 1.10.0 and gives a warning:
  - The first row holds only numbers and is read as column names, so the first
    sample is lost. The shipped folders `regression`, `binary` and `multi` have
    this form. Declare `has_header`.
  - The files of X and Y hold the same column, for example a sample number.
    Rows are paired by position, and the column is read as a feature and as a
    target.
  - Two sources hold the same sample column with different values on some rows,
    or `repetition` or `aggregate` is declared with several sources. Sources
    are paired by position.
  - The file holds several arrays, variables, sheets or archive members, and
    none is declared. The warning names the one that was read. An array with
    more than two dimensions is also named.
  - The columns are numbers up to 2600 without `header_unit`, and an operator
    needs the axis in nm. The file loader reads such an axis as cm-1, so 1100
    to 2480 becomes 9091 to 4032 nm. `Temperature` with 10 degrees then
    changes nothing; with `header_unit: "nm"` it changed test spectra by up
    to 0.09. Declare the unit. The configuration page wrongly gave `"auto"`
    as the default.
  - One of two files only counts its columns (`V1`, `V2`). They are matched by
    position, and the warning shows the first names that differ.
- **Recheck the test scores when one targets file served the training and the
  test rows.** With `sources` that have `train_x` and `test_x`, and
  `targets: {"path": ...}` without a `partition`, both partitions read the file
  from its first row. With as many test rows as training rows, the test rows
  got the targets of the training rows without a message. In one example the
  test RMSE was 4.06 and is 0 with the right file. The same held for
  `metadata`. The run is now refused.
  - *What to do.* Give one file for each partition: a list of
    `{"path": ..., "partition": "train"}` and the same for `"test"`.
- An empty text or the text `"nan"` in a target array is a missing target, not a
  class, as in a file. NumPy writes `"nan"` when it makes a text array from a list
  with a missing value. A warning counts the rows. In one example the balanced
  accuracy goes from 0.594 to 0.946.
- Targets given as bytes, for example from an HDF5 file, are read as UTF-8 text.
  The labels of a prediction are text: they were bytes.
- A CSV file of spectra with another delimiter or a decimal comma gives a message
  that names the format found and the `global_params` to declare. A cell of text
  gives a message with this text. Both said only `NA values detected`, with the
  name of a column.
- The message for a missing data file is `File does not exist: ...`. It was in
  French for a path in a configuration, and spoke of a folder for a path given to
  `run` or `predict`.
- `nirs4all dataset export` works. It always stopped with `cannot import name
  'SerializationFormat'`.
- `nirs4all dataset validate` accepts `sources:` and `variations:` files that `run`
  accepts. It stopped with `Expected dict for train_x_params, got list`. It also
  warns about a key that a run ignores, such as a key with a typing error.
- With `DatasetConfigs.from_io`, the `id` of a source in the specification (`nir`, `snp`) is its
  name in a `by_source` branch. `source_0` and `source_1` name the sources that have no `id`.
  A wrong name is refused with the names of the dataset.

- **Recheck a dataset with a mapping under `aggregation`**, such as `{"group_by": "sample_id", "method": "mean"}`.
  It had no effect, as in SDK 1.10.0: one example gave an RMSECV of 1.226 in place of 1.243. It is now refused.
  Write `aggregate: sample_id` and `aggregate_method: mean`.
- An unknown key in the configuration of a dataset of files, such as `global_param` or `performance`, now
  gives a warning, as for arrays.

### Folds, groups and tuning

- **Recheck cross-validations on arrays passed with `groups`.** With
  `{"X": X, "y": y, "groups": groups}`, SDK 1.10.0 dropped the groups without a
  message. `KFold` then trained on rows of the groups that it validated: in one
  example 48 of 54 validation rows, with an RMSECV of 2.50 where whole groups
  give 14.22.
  - *What changes.* The groups are now the metadata column `groups`.
    `GroupKFold`, the other group splitters and `group_by: "groups"` use it.
    SDK 1.10.0 refused these recipes, and also the documented form
    `(X, y, {"groups": groups})`.
  - *What stays.* `KFold` and other splitters without groups keep their folds,
    as in scikit-learn. A warning now says that the groups are not used, and
    names `GroupKFold` and `group_by`.
  - `metadata` in the dict form is also kept when another key, such as
    `sample_ids` or `repetition`, stands beside it. A dict that declares two
    different `groups` is refused.
- **Recheck datasets with the key `group_by` beside `repetition`, or with several
  columns in `group_by`.** The key is another name of `aggregate`, and a warning now
  says it. The folds do not follow it in these two cases. Write
  `{"split": KFold(5), "group_by": "batch"}` in the pipeline. The results stay the same.
- A run names the keys of `{"X": X, "y": y, ...}` that it does not use, such as
  `sample_weight` or `sample_ids`, in a warning. SDK 1.10.0 dropped them
  without a message.
- **Recheck the training rows `avg` and `w_avg` of the base models of a stack.** They also held
  the models of the folds inside the stack. They are now the mean of the fold models of the run:
  a training RMSE of 1.1135 becomes 1.0978 in one example. The other rows stay the same.
- **Recheck stacks, merges of predictions and `by_source` or `by_metadata`
  branches in which a step declares `fit_inputs`.** SDK 1.10.0 dropped the
  declaration of scikit-learn models and of transformers such as `EPO` without a
  message, and trained without the column. So did a scikit-learn model without a
  splitter. These recipes are now refused before the training. Use the `n4m`
  model alone or after `{"merge": "features"}`, or remove `fit_inputs`.
- **Recheck runs on a dataset configuration with `fit_influence`.** The pages
  said that it gives each sample the same influence, but no run reads it: every
  row has weight 1, also in `cartesian_full` tables. The numbers stay. A
  configuration with `fit_influence` and without `repetitions` is now refused:
  remove the key.
- `fit_inputs` inside a component, as in `{"class": "n4m.roles.EPO",
  "fit_inputs": {...}}`, has no effect, as in SDK 1.10.0. A warning now says so.
  Write it beside `model` or `preprocessing`.
- **Run again if you attached folds with `dataset.set_folds` and gave no
  splitter.** SDK 1.10.0 ignored these folds without a message, although its
  documentation recommends them. It fitted the model once and gave no
  cross-validation error.
  - *Who is affected.* Recipes without a splitter on a dataset with attached
    folds. This includes folds declared in a configuration that is loaded with
    `DatasetConfigs.from_io`.
  - *What changes.* The attached folds are the cross-validation, exactly like
    `{"split": "folds.csv"}` with the same samples. A choice or a parameter
    range is now selected on their error. One attached fold is a holdout: the
    model is fitted on its training samples and scored on the others.
  - *What stays.* A splitter in the recipe, or a declared validation
    partition, still decides. A warning now says that the attached folds are
    not used.
- **Recheck comparisons made with an unseeded shuffling splitter.** Each
  model of an `_or_`, or each value of a `_range_`, got its own folds. The
  scores then also compared the folds. One run now draws the folds once for
  all candidates. Seeded splitters keep their results.
- **Recheck the values chosen by `finetune_params` when the recipe has folds.**
  `eval_mode` is now `"mean"` by default: a trial is ranked by the mean of its
  fold scores. SDK 1.10.0 ranked it by its best single fold, so a trial that was
  good on one easy fold could win. In one example with three folds, 1.10.0 chose
  a constant of 30 (mean RMSE 19.7) and 1.11 chooses 10.33 (13.1).
  `"eval_mode": "best"` still gives the old rule, with a warning.
- **Recheck tuned models on data with repetitions or `group_by`.**
  `finetune_params` could validate a parameter on replicates of its own
  training samples. In SDK 1.10.0 this happened with `approach="single"` and
  `"individual"`, and with `"grouped"`, the default, on datasets with a
  repetition column. It favoured models that copy the nearest sample. In one
  example with three scans per sample, a nearest-neighbours model chose 1
  neighbour, with a test RMSE of 1.530. It now chooses 30, with 0.870. The
  inner folds now keep the groups together.
- **Recheck a model with `finetune_params` inside `_or_` or a `branch` with a merge.** The
  search did not see the splitter of the recipe. It used one draw of 20 % of the training rows
  instead of the folds, without a message, and could separate a group. The scores of the outer
  folds were right. The same model written as an ordinary step chose its values correctly.
- **Recheck a model with a list or a range in `finetune_params.train_params`.** The search
  found the best value, and the final model was trained without it: `Ridge()` with
  `alpha=1` in one example, where the search had chosen 0.001. The winner now has this value,
  unless `train_params` or `refit_params` of the step give another one. A fixed value, such as
  fewer `epochs`, still acts on the trials only.
- **Recheck `ResidualModel` on data with repetitions.** Its inner folds
  separated the replicates of one sample, so its scores were too good: 1.41 on
  a target without any signal. They now keep them together: 13.15. With
  `group_by`, SDK 1.10.0 refused the run. It now works.
- **Recheck runs whose grouping column has empty cells.** Rows without a label
  form one group, but a fold can still separate them from labelled rows of
  the same sample. This happens if only the first scan of a sample has a
  label. `run` now gives a warning with the number of these rows.
- An empty sample name in the training data and one in the test data are no longer
  the same sample: the run works.
- **Recheck cross-validation scores with NaN labels in a numeric grouping
  column.** SDK 1.10.0 treated each of these rows as a group of its own with
  splitters such as `KFold`, so replicates of one sample could be in training
  and in validation. They now form one group. In an example with half of the
  labels missing, the CV error was 9.53. It is now 11.92, and 13.50 with all
  labels filled in. The same holds for `group_by` with two columns: 0.853 became
  1.333 in another example. If every label is missing, there is one group and the
  run stops with a message. The text `nan`, which NumPy writes for a missing value
  in a text array, is a missing label too.
- A fold file, or folds given with `set_folds`, with rows that have no sample name now
  gives the same warning as the other splitters.
- Sample names can be dates.
- **Recheck `ResidualModel` after `{"merge": "all"}`.** Its base and its
  learner were trained on branch predictions of rows that the branch models
  had already learned. They are now trained on out-of-fold predictions, from
  two inner folds, as after `{"merge": "predictions"}`. The scores were
  measured on unseen rows, but the model changes, and its scores can rise or
  fall. No step can stand between the merge and the `ResidualModel`.
- **Recheck runs without a splitter that use `{"merge": "all"}`.** The model
  after the merge had the same defect. The run is now refused with a message
  that asks for a splitter, as for `{"merge": "predictions"}`. Runs with a
  splitter were already correct.
- **Read the level of a score of a multimodal cohort with
  `independent_unit_ids`.** `cv_best_score` now counts each unit once, as
  `best_score`, `best_rmse`, `best_r2` and `best_accuracy` do. SDK 1.10.0
  counted each row in `cv_best_score` only. In one example with the same
  predictions, `cv_best_score` goes from 0.873 to 0.723 and `best_rmse` stays
  1.131. Do not compare `cv_best_score` between the two versions. The scores in a
  prediction row count each row: `result.best["test_score"]` is 1.386 here, and
  was 1.131 in 1.10.0.
- Any text names a sample, a group or an experimental unit: 1 to 128 characters, with
  spaces, accents, `/`, `|` or `:`, without a tab or a line break. A multimodal dataset
  with such names was refused. In a table, the rows got generated IDs; predictions now
  have the names.
- A multimodal cohort can have the same group in its training and in its test data,
  such as the same plants at a later date. The run was refused. It now gives a warning
  with the number of shared groups, as for a table: the folds keep each group together,
  and the test score measures new samples of known groups, not new groups. An
  independent unit in both stays refused.
- A multimodal cohort with independent units runs with an ordinary splitter,
  such as `KFold`. The rows of a unit stay in one fold. SDK 1.10.0 refused
  the run when a fold cut a unit.
- `run(tuning=...)` accepts `independent_unit_ids` with early fusion
  (`MultimodalRegressor`, `MultimodalClassifier`), as the run without tuning
  does. Each trial gives every unit the same weight and is scored on the units.
- When a dataset has a repetition column and the splitter has `group_by`, or a
  multimodal cohort declares units and groups, a fold keeps together the rows
  that share any of them, on every route.
- A run warns when groups of `group_by` are in both training and test, and
  gives their number. The test score then measures new samples of known
  groups. A repetition that is in both is still refused.
- **Recheck runs with `fit_on_all: True` on a step that learns from
  targets**, such as a supervised selector. The final model received the test
  targets, so its test score could be too good. Such a step now fits on the
  training rows only, and a warning says so once in a run.
  This includes your own class with `fit(self, X, y=None)` when its code reads
  `y`, also when it only checks `y` or passes it on. If the step does not learn
  from `y`, do not read `y` in `fit`: it then fits on all rows, without `y`.
  As in a scikit-learn `Pipeline`, `y` is the second argument of `fit`, whatever
  its name. The rule also holds for `*args`, for a `fit` under a decorator and for
  a member of `make_pipeline` or `FeatureUnion`.
- **Recheck recipes where a step in a branch changes `X` in place before
  `{"merge": "features"}`.** The next branches received the changed spectra. Each
  branch now gets its own copy. In one example the RMSECV goes from 5.088 to 1.466.
- **Recheck runs with your own model class that has no `get_params`.** `MyModel(50.0)`
  ran with the default of its argument, without a message. It now runs with 50.0 when the
  class keeps the argument under its name (`self.alpha = alpha`): the RMSECV of
  one example goes from 1.345 to 2.625. Such a class still runs with `fit` and
  `predict` only, with or without a splitter.
- **Recheck multi-target runs that combine a supervised transform with sample
  augmentation or `fit_on_all`.** The transform received the first target
  only. It now receives all of them, as on the other routes. A selector that
  accepts one target only now raises its own error.
- **Recheck branches with different `y_processing` and a model that depends on
  the scale of the target, such as an SVR.** SDK 1.10.0 used the first scaler in
  every branch. Each branch now uses its own. In one example the test RMSE
  changes from 82.1 to 76.6.
- **Recheck the training and test scores of the fold models of
  `SVC(probability=True)`.** SDK 1.10.0 took the class with the largest
  probability, which can differ from the prediction of an SVC. The scores now use
  the predictions, as in scikit-learn: 0.810 instead of 0.667 in one example.
  Validation scores do not change.
- **Recheck class scores of several targets computed with
  `nirs4all.core.metrics`.** With one column per target, `eval`, `eval_multi` and
  `eval_list` now give the mean of the scores of the targets, as they already did
  for regression. SDK 1.10.0 scored all entries of all targets together, and so did
  the old engine of earlier versions. That rewards the difference of prevalence
  between targets: with targets that are 1 in 9 % and in 90 % of the rows, a
  constant model had a balanced accuracy of 0.905, against 0.763 for a logistic
  regression. They now have 0.500 and 0.726, as with scikit-learn target by
  target. Accuracy, and all scores of a single target, do not change.
- `result.top(rank_metric="bias")` asks for `ascending=`. SDK 1.10.0 placed the
  most negative bias first.
- `eval(..., "specificity")` is right when all true rows are of one class: 0.75
  instead of 0.375 in one example. `consistency` and `nmse` of a constant target
  that is predicted exactly are always 0 and infinity. In SDK 1.10.0 they
  depended on the number of rows, by rounding.
- The R2 of a set whose true values are all equal is missing (`nan`). SDK 1.10.0
  gave 0 or 1, which means nothing there. This concerns folds with one constant
  target, such as the scans of one sample.
- `result.top()` and `plot_top_k` rank the final models by their test score with
  `score_scope="refit", rank_partition="test"`. The default still ranks them by
  validation. `top(by_repetition=...)` uses the aggregation method of the dataset
  when you do not pass `repetition_method`.
- On data without repetitions, `evaluation_scope="sample"` keeps the validation score of the
  final model.
- With a repetition column, `row["scores"]`, `branch_summary` and the branch charts
  hold the score of the scans, as `test_score` does. SDK 1.10.0 put the score of the
  sample averages there: 0.3246 beside a `test_score` of 0.6865 in one example.
- `plot_heatmap` shows the final models by default, and the confusion matrix shows
  your class names. `chart_2d` keeps the wavelengths after a preprocessing step.
- The confusion matrix chart shows every trained variant. Two variants with the same model
  name gave one matrix, the best one. Their titles now add the name of the branch or of the
  configuration. `k` still limits the number of matrices.
- A grid of `finetune_params` that is larger than `n_trials` gives a warning with
  both numbers.
- `refit={"ranking": "mean_val"}` and a list of several criteria are refused, as
  in SDK 1.10.0, whose documentation described them. Use
  `refit={"top_k": 3, "ranking": "rmsecv"}`.
- **Recheck the `_agg` rows of multi-target runs.** In SDK 1.10.0 they had no
  predictions and repeated the scores of the measurements. Each target is now
  aggregated per sample, then scored.
- **Recheck the `_agg` scores of a regression with whole-number predictions.** They
  are now the scores of the mean of the scans, as you asked. SDK 1.10.0 took a vote when
  the predictions held at most 20 distinct whole numbers, as with
  `KNeighborsRegressor(1)` on notes or counts. In one example the test RMSE goes from
  2 to 1.354.
- A `SpectroDataset` built in memory with `set_aggregate` now gets its `_agg`
  rows. SDK 1.10.0 ignored the setting, also with one target.
- `aggregate` accepts a text column with empty names, also from files. Each row
  without a name is one sample in the scores, with a warning that counts these rows.
- **Recheck runs of `DatasetConfigs.from_io` and `from_io_infer` on data with
  several scans for each `sample_id`.** SDK 1.10.0 put scans of one sample in
  several folds unless you gave `repetition`, so the scores were too good. The
  scans of a sample now stay together, as with `repetition="sample_id"`. The
  limits of a declared repetition hold too: a recipe with a branch or a merge is
  refused. The recipes can run one by one, each with one model.
- With `DatasetConfigs.from_io` and `from_io_infer`, the inner folds of a stack are
  drawn from the sample names, as in R, Octave and Node, and not from the positions of
  the rows. The validation score of a stack can move: 0.142 to 0.136 in one example,
  with the same test score.
- With `DatasetConfigs.from_io` and `from_io_infer`, sample names that are both in the
  training and in the test data give a warning, when each name has one scan in
  each of them. The run is right if the numbers restart in the test file, and its
  test score is too good if the samples are the same. A name with several scans is
  refused there, as for a declared repetition.
- **Recheck runs of `DatasetConfigs.from_io` with `sample_index.group_id`.** SDK
  1.10.0 ignored the group. Every splitter now keeps the rows of a group in one
  fold, and needs at least as many groups as folds. A warning gives the number of
  groups that are in both the training and the test data. Recipes with a branch or a
  merge give the same result as with this column in `group_by`. For a split by rows,
  leave `group_id` out. Rows of a declared validation partition are not used with
  `group_id`, as in SDK 1.10.0; a warning now says it.
- **Recheck runs of `DatasetConfigs.from_io` with an `aggregate` block.** SDK 1.10.0
  dropped the block of an IO specification, such as `"aggregate": {"by": "sample_id"}`,
  without a message: scores were per scan, and folds could separate the scans of one
  sample. It now does the same as `aggregate="sample_id"`. An `outlier_threshold`
  other than 0.95 is refused. A run refuses an `aggregate` or `repetition` that is
  no metadata column before it trains, and lists the columns. `aggregate="y"` means
  the target value, as `True` does; it stopped the run.
- **Recheck runs of `DatasetConfigs.from_io` with another name of `repetition` or
  `aggregate`, such as `repetition_column`, `repeat_by`, `aggregate_by` or `group_by`.**
  SDK 1.10.0 dropped the key without a message, and folds could separate the scans of
  one sample. `from_io` now does the same as `DatasetConfigs`.
- `aggregate_method: "median"` with class labels now reports the most frequent
  label of each sample, and gives a warning. SDK 1.10.0 took the median of the
  class numbers, so two scans with labels 0 and 1 gave 0.5, which is no class.
- **Recheck recipes that place a model between a branch and
  `{"merge": "features"}`.** The model after the merge was fitted on each
  branch alone, and the fold rows of one branch were lost. It is now fitted
  once, on the merged features: in one example the RMSECV changes from 0.700 to
  0.489. The model before the merge is an extra output, with
  one result per branch. Its scores do not change.
- `{"branch": {"by_source": True, ...}}` followed by `{"merge": "concat"}`
  now reports the class probabilities.

- A key that a step does not read stops the run. SDK 1.10.0 ran the recipe as if the
  key were absent, without a message. **Recheck the results of these recipes.** Frequent cases:
  - `feature_augmentation` reads `action`, not `mode`.
  - `fit_on_all` or `steps` beside `model`, `fill_value` without `na_policy`,
    and `parallel` or `n_jobs` beside `branch` have no effect.
  - Of two step keywords in one step, such as
    `{"y_processing": ..., "exclude": ...}`, only one ran. Write one step for
    each.
- **Run again the recipes with `params` beside a model object.**
  `{"model": Ridge(), "params": {"alpha": 10}}` now trains `Ridge(alpha=10)`. SDK 1.10.0
  trained the default model.
- **Read again the results of `finetune_params` after an `n4m.roles` step, and
  run these searches again.** The search scored its candidates on the spectra
  before that step, so the final model could get the wrong parameters. In an
  example with `SNV` and a `Ridge`, the search chose alpha 1.873, with an RMSECV
  of 1.698. On the SNV rows it chooses 4.754, with an RMSECV of 1.583, the values
  of scikit-learn. A search with a scikit-learn step before the `n4m` step was
  refused and now runs.
- After an `n4m.roles` step, `use_pipeline_folds_for_aom` uses the folds of the
  pipeline: `"required"` failed, and `"auto"` used the folds of the model without
  a message. The exported model also keeps the record of its search.
- With an AOM model of `n4m.roles`, which makes its own folds,
  `use_pipeline_folds_for_aom: "auto"` now runs with these folds. `"required"` is
  refused before the run, with the class to use instead. SDK 1.10.0 refused both.
- After `finetune_params`, `best_params` gives the selected values on the
  rows of the final model, where it was empty, and on the row of each fold, which has its own search.
- The searches of `finetune_params` can be read. `result.tuning_results` has one search
  for each model and fold and one for the final model, with the space, the best
  parameters and every trial (number, parameters, score, state). `result.tuning_result`
  and `tuning_best_params` give the search of the final model; they were empty. The
  workspace keeps the searches: `WorkspaceStore.list_tuning_results()` and
  `load_tuning_result(id)`.
- An `n4m.roles` model is refused before the run when a stack reads its
  predictions. The message names the model. SDK 1.10.0 failed during the first
  fit. Models in branches without a merge, or after `{"merge": "features"}`,
  still run.
- The splitter option `ignore_repetition` is deprecated and will be removed in
  a later version. It never changed a fold: replicates of one sample stay
  together. A run that sets it now says so.
- **`TestAggregation.WEIGHTED_MEAN` is refused when it averages the class
  predictions of three classes or more.** SDK 1.10.0 averaged class numbers: a
  mean of classes 0 and 2 became class 1. In one example, 169 of 300 test rows
  had a value that is no class, and exchanging the names of two classes changed
  31 of 300 predictions. Use `use_proba=True`, `MEAN` or `BEST_FOLD`. With
  `use_proba=True`, every base model that is read needs `predict_proba`. Two
  classes, regression and archives of earlier versions do not change.
- The documentation of `TestAggregation.MEAN` was wrong. The final
  meta-model reads base models refitted on all training rows, not the simple
  average of the fold models. Results do not change.
- **Recheck `MetaModel(use_proba=True)` with three classes or more.** Each base
  model now passes the probabilities of all its classes. SDK 1.10.0 passed the
  first class only, so the result changed with the order of the class names. In
  one example with three classes, the balanced accuracy on new samples rises
  from 0.53 to 0.78, the value of scikit-learn's `StackingClassifier`. Two
  classes do not change. An archive of an earlier version gives its former
  predictions; train the model again to correct it.
- **Recheck runs that place a supervised step before an `n4m` multi-block
  model**, if the step accepts a fit without targets. It received no target. It
  now receives the training targets, as before other models.
- **Recheck runs with your own step that reads `y` in a `by_source` branch before
  `{"merge": "concat"}`.** It received no target either, and now receives the
  training targets. In one example the RMSECV goes from 1.433 to 1.642.

- **Recheck `best_score` of `run(tuning=...)` with a `winner`.** SDK 1.10.0
  reported the number typed in `winner.score`, whatever the predictions were.
  With `y_true`, `best_score` is now the metric of the winner predictions. In
  one example, the typed 0.3 was reported and the RMSE is 0.688. A warning
  names a typed score that differs. The selected parameters and the
  predictions do not change.
- **Recheck `run(tuning=...)` with a regressor on a dataset with integer or
  text targets.** SDK 1.10.0 fitted and scored every trial on label numbers
  0, 1, 2... In one example on whole-number targets, the best RMSE was 0.771
  and is now 0.641. With decimals stored as text, the search chose `alpha=1`
  with RMSE 18.4. It now chooses `alpha=0.1` with 0.578. Arrays, decimal
  targets and classifiers keep their results.
- `run(tuning=...)` accepts sample identifiers and groups of the training data
  with every model. In SDK 1.10.0 each trial of a scikit-learn model failed,
  because its `fit` method does not take them. They now go only to models that
  accept them.
  The same holds for the identifiers of `score_data` and `winner`, and for
  `calibrate` on a dataset with `predictor=`: a scikit-learn `Pipeline`,
  `TransformedTargetRegressor`, bagging or stacking model stopped with an
  error, because its `predict` method does not take them.
- `run(tuning=...)` stops when no trial completed, and shows the first error and its
  trial. SDK 1.10.0 returned the best value 1e308 without a message.
- **Recheck scores read with `result.top(aggregate=...)`.** SDK 1.10.0 ignored
  `aggregate`, `aggregate_method` and `aggregate_exclude_outliers` in `top`
  and returned the score per scan. They now act as `by_repetition`,
  `repetition_method` and `repetition_exclude_outliers`, as in the charts. In
  one example with three scans per sample, the RMSE changes from 1.796 to
  1.770. The ranking uses the same score, so the order of the models can
  change.
- **Read again the table of `result.top(1)[0].summary()`.** Three of its values
  change. The stored scores and the choice of the model stay.
  - *Consistency* is now `1 - RMSE / SD`, as on the page of the metrics and in
    `top(display_metrics=["consistency"])`. SDK 1.10.0 showed the percentage of
    rows with an error below one SD: 93.8 in one example, where the consistency
    is 0.502. With several targets this passed 100. It is now the mean over the
    targets, and empty when a target is constant. In the CSV text of
    `TabReportManager`, the column is named `Consistency`, no longer
    `Consistency (%)`.
  - *AUC* of a classifier of two classes now comes from the probabilities. SDK
    1.10.0 computed it from the predicted classes: 0.808 in one example, where it
    is 0.909. It is empty for a model without probabilities.
  - *Nsample* counts the rows. With two targets, SDK 1.10.0 showed 32 for 16 rows.
- **Train again a stack with a step after a model in a branch.** In
  `{"branch": [[A, PCA(3), B], [PCA(3), C]]}` followed by
  `{"merge": "predictions"}` and a model, SDK 1.10.0 left A out without a
  message. The final model now receives A, B and C, in this order. A reads the
  spectra before the PCA, and B reads them after it. RMSE of an example: 2.453
  out of fold and 1.827 on the test rows, now 1.551 and 0.910, the values of
  scikit-learn. The selections `"best"`, `{"top_k": 2}` and
  `"aggregate": "mean"` also ignored A. With `save_artifacts=True`, these runs
  ended with an error. In a stack where a branch holds several models and has
  more than ten steps, the columns now follow the recipe too.
- **Read again the table of a run with several models after
  `sample_augmentation`.** One row was shown, with the name of the first model
  and the predictions and scores of the last one. Each model now has its own
  rows, and `export()` gives the model with the best validation score. The
  other models are scored but not kept. With a model before the augmentation and
  one after it, the rows `avg` and `w_avg` had no predictions; they have them now.
- An archive of a classifier per site (`by_metadata`, then
  `{"merge": "concat"}`) predicts when the classes are text. It stopped with
  `could not convert string to float`. With the classes 1 and 2 it gave 0 and 1,
  and now gives your values.
- **Read again the scores of `{"merge": "mean"}` after such a branch.** They left
  A out, while the exported model used it. Scores and exported model are now the
  mean of A, B and C. RMSE of an example: 0.822 out of fold and 0.958 on the
  test rows, now 0.670 and 0.719, the values of scikit-learn. The predictions of
  the exported model do not change.
- **Train again a recipe with `_grid_` or `_zip_` beside a step written as
  `{"class": ...}`, or beside `y_processing` with parameters.** SDK 1.10.0
  ignored the sweep without a message and trained one model. For example,
  `{"y_processing": MinMaxScaler(clip=True), "_grid_": {"feature_range": [(0, 2), (0, 5)]}}`
  now trains one model for each range, and the RMSE of an example with an SVR
  changes from 40.284 to 35.898. `_range_` beside a `{"class": ...}` step had
  the same defect. In a branch before a merge, such a sweep is refused.
- **Train again a recipe with `catboost.CatBoost({...})`.** scikit-learn cannot copy
  the settings of this class. In a scikit-learn `Pipeline` or a `PipelineConfigs`, the
  model trained with the default settings of CatBoost, without a message. Elsewhere the
  run stopped. The recipe is now refused, and the message names
  `CatBoostRegressor(**settings)` and `CatBoostClassifier(**settings)`, which keep them.
- **Recheck stacks of classifiers that keep the best models of a branch without
  a `metric`.** This concerns `{"branch": 0, "select": "best"}` and
  `{"top_k": 2}` in `{"merge": {"predictions": [...]}}`. SDK 1.10.0 ranked the
  models by the RMSE of the class numbers. It could keep a model that always
  gives the same class, and with three classes the choice depended on their
  order. The models are now ranked by balanced accuracy, the default for
  classification. In one example the balanced accuracy on 60 test samples was
  0.500 and is now 0.689. `"metric": "rmse"` gives the old choice.
  `"metric": "balanced_accuracy"` was refused and is now accepted.
- **Recheck and export again the best model of these recipes with a stack** (branches,
  `{"merge": "predictions"}` and a model). SDK 1.10.0 named another model in
  `result.best` and in the file of `result.export`, without a message. For a new
  sample of an example, the file predicted 1.060 where the best model gives 1.443.
  - *A stack without test rows, in a list of pipelines.* Another pipeline was
    exported, even with a worse validation score.
  - *A stack with named branches or `by_source` branches, without test rows.* The
    file held one of its base models. It now holds the stack, as with test rows.
  - *A stack with named branches and test rows, in a list of pipelines.* The stack
    was exported, even when another pipeline had a better validation score.
  - *What stays.* All scores, and a stack with test rows that is the only pipeline.
  - *New row.* A stack without test rows now has a `final` row with its predictions
    of the training rows, as any other model. With `N4A_DAGML_INPROCESS=0`, with an
    `aggregate` in the merge or with `use_proba=True`, this row is missing. `result.best`
    is then the validation row, and the file of `result.export` holds the stack.
- **Recheck `cv_best_score` and `cv_best` of a stack with named branches.** They are now
  those of the final model, as `best_score`. SDK 1.10.0 gave the best branch model when its
  validation score was better: in one example 0.753, where the stack has 1.386. The branch
  models stay in `result.predictions`.
- **Recheck an error that you compute from `result.best["y_pred"]` of a stack without
  test rows.** `result.best` is now the `final` row, as for any other model. Its
  predictions are those of the training rows and no longer the out-of-fold ones: in one
  example the error goes from 1.177 to 0.681. The out-of-fold predictions are in the row
  of the stack with `partition="val"` and `fold_id="avg"`, and `cv_best_score` stays the same.
- A merge with `aggregate: "weighted_mean"` and `proba: True` says in a warning
  that the models count equally, because class probabilities have no validation
  score. The result is the one of SDK 1.10.0.
- A scikit-learn estimator with its own `cv`, such as `StackingRegressor`,
  `GridSearchCV` or `RidgeCV`, gives a warning on a dataset with declared
  repetitions. Its inner folds are drawn by rows and can separate the scans of
  one sample. Its results do not change.
- **Recheck the validation scores of stacks of classifiers.** The inner folds
  that train the final classifier changed when any test row changed, or when
  the test rows were in another order. In one example the balanced accuracy of
  the same validation fold was 0.42 or 0.64. The inner folds now depend on the
  class and the ID of the training rows only.
  - *Who is affected.* Classification with `{"merge": "predictions"}` and a
    model, with a `MetaModel`, or with a `ResidualModel`. No test value reached
    a fit: the scores were valid, but not the same for the same training data.
  - *What to do.* Train again to get scores that do not depend on the test
    rows. The final model does not change.
- `finetune_params` runs with folds that you declare (`PredefinedSplit`, a fold
  file or `set_folds`): each search validates on the other declared folds. With
  two declared folds it holds out 20 % of the training rows once.
- `PredefinedSplit` runs on data with repetitions or `group_by`.
- **Breaking:** folds that you declare (`PredefinedSplit`, `set_folds` or a fold
  file) are refused when they put rows of one sample or group in both parts of
  a fold. The validation score was too good. The message names up to five
  samples. Put all rows of one sample in the same part of each fold, or use a
  splitter such as `KFold`, which keeps them together. R, Octave, JavaScript
  and Rust refuse such folds too. This concerns datasets with a `repetition`
  column. Rows without a name in it are not checked, and a warning gives their number.
- **Recheck a search with `finetune_params` on a fold file with `group_by`.** SDK 1.10.0
  dropped the `group_by` of a fold file without a message. When the search makes its own
  20 % holdout, it now keeps these groups together, so it can choose other values. The
  folds are used as you declared them, and the other scores do not change.
  - *New warning.* It gives the number of groups that are in both parts of a fold, for a
    fold file, a `PredefinedSplit` and the `groups` given with arrays.
  - *New refusal.* A `group_by` that is no metadata column is refused.
- `finetune_params` with Optuna and `pruner="hyperband"` gives the same result
  for the same `seed`. In SDK 1.10.0 each run could choose another value. With
  `storage`, also give a `study_name`.
- `finetune_params` with `storage`: `resume` runs the interrupted trial again,
  and a larger `n_trials` tries new values, the same as one longer search. A trial that stops
  the search twice, for example for lack of memory, counts as failed.
- `n_jobs` in `finetune_params` is refused: write it in `run`, whose workers share the folds. The trials of one search
  follow each other, and choose the same values with any number of workers. **Recheck the searches of SDK 1.10.0 with
  `n_jobs` other than 1 that you stopped and resumed**: it counted the trials that were running as failed and never tried
  their values. In one example the RMSECV was 0.490 instead of 0.166.
- **Breaking:** each phase of `phases` has its own seed, so any search with
  phases can choose other values. Before, a random phase tried the values of the
  random phase before it.
- `run(tuning=...)`: `resume` without a finished search says what to do.
- `TuningWinner` and `winner_x` no longer need a score when the true values are
  given: the result reports the metric of the winner predictions, by default the
  metric of the tuning.
- **Run again the recipes with `params` beside the path of a splitter class.**
  `{"split": "sklearn.model_selection.KFold", "params": {"n_splits": 3}}` now uses 3 folds. SDK
  1.10.0 used 5, the default, without a message. `split_params` works too. A list recipe with the
  class itself, `{"split": KFold}`, with or without `params`, stopped. It now runs in the same
  way. Beside an instance, `params` sets its other parameters, and a second value for one that
  the instance has, such as `n_splits` of `KFold(4)`, is refused.
- **Run again the searches with a tuple of two numbers in `finetune_params`.**
  `"n_components": (1, 6)` now tries the whole numbers from 1 to 6, as `("int", 1, 6)` and as
  documented. A recipe given as a list tried only 1 and 6, with both optimizers. In one example
  the search chose 1 component, and now chooses 2. The scores of such a search change, also the
  cross-validation score, because the search inside each fold now has the whole range to choose
  from. `(0.1, 10.0)` is the range of all numbers between them. Write a list, `[1, 6]`, to try
  two values only: it gives the same results as before. `(6, 1)` is refused.
- **Read again the tables of `top(by_repetition=...)`.** Every score of a row is now per
  sample. Only the score of the row's own partition was: in one example a fold showed a
  validation RMSE of 0.934 per sample beside a test RMSE of 1.375 per scan, which is 0.946 per
  sample. SDK 1.10.0 also wrote the score per sample over the stored score of the run, so a
  later table or chart could show another best row. The `val_score` of the final model is `None` there, because its validation score is the
  mean of the folds, per scan: a format such as `f"{row['val_score']:.3f}"` must accept it.
  The ranking does not change.
- **A comparison goes on when a variant fails.** A step or a model that gives an error, or a
  prediction that is not a finite number, in cross-validation leaves its whole variant out. One
  `FailedVariantWarning` names the variants that are left out, and `result.failed_variants` and
  the workspace keep their errors. The best variant is chosen among the others. A failed trial
  of `finetune_params` is in `result.tuning_results` with the state `FAIL`, and its search goes
  on. SDK 1.10.0 stopped at the first error. The run still stops when no variant works.

### Preview of steps on spectra

- **Recheck what you read in a preview (`preview_arrays`, `preview_spectro_dataset`) of a
  dataset with training and test rows.** A step that learns, such as `StandardScaler`,
  `MSC`, `PCA`, `OSC` or `SelectKBest`, now learns from the training rows, as in a run. SDK
  1.10.0 used the test rows too, with their targets, and did not say so. Steps that treat
  each spectrum alone, such as `SNV` or `SavitzkyGolay`, do not change, and `run` does not change.
- **Recheck a preview that had an error in a step.** The preview stops there and returns
  the data before that step. SDK 1.10.0 reported the error, then applied the next steps
  to data without the failed step.

### Filters and the order of steps

- **One `n4m` filter in `exclude` after a transform judges the transformed
  spectra in every form.** `{"exclude": filter}` did so already, but
  `{"exclude": [filter]}` and a filter with `mode` judged the spectra before the
  transform. RMSE of an example after SNV: 4.514 out of fold and 1.499 on the
  test rows, now 4.812 and 2.995, the values of scikit-learn. Four cases keep
  the result of 1.10.0, where the filter judges the original spectra: recipes
  with `feature_augmentation` or `concat_transform`, with a `_cartesian_` or an
  `_or_` with `pick` or `arrange` that DAG-ML expands, on several sources, or
  with `finetune_params`. `{"exclude": filter}` is still refused there. Several
  filters in one step and Python filters also judge the original spectra. In
  all these cases a warning now says so.
- **Train again after `by_filter` or `by_tag` with a step that learns.** A
  scaler in such a branch learned from all training rows. It now learns from
  the training rows of its branch, as in `by_metadata`. RMSE of an example:
  7.609 out of fold and 3.749 on the test rows, now 24.535 and 2.958, the
  values of scikit-learn. Row-wise steps such as SNV do not change. If a branch
  has no training row in a fold, its steps learn from all training rows, with a
  warning.
- `by_tag` accepts `values`, for example `{"clean": False, "flagged": True}`, to
  name its two groups.
- `y_processing` and `exclude` after the last model are refused, with the
  instruction to place them before the model. SDK 1.10.0 applied `y_processing`
  and `{"exclude": [filter]}` there as if they came first, and ignored
  `{"exclude": filter}`. A transform or a `tag` after the last model still has
  no effect, and now gives a warning.
- **Recheck recipes with two or more `y_processing` steps.** SDK 1.10.0 applied
  the first one only, without a message. Every step now applies, in the order of
  the recipe. This matters for models that depend on the scale of the target, such as
  `SVR`: with `StandardScaler()`, then `MinMaxScaler((0, 50))`, the RMSECV of an
  example goes from 1.933 to 2.578, the value of scikit-learn.
- `{"y_processing": [A, B]}` is accepted and applies `A`, then `B`.
- `sample_augmentation` refuses a `count` that is not a whole number of at least
  0, and a `selection` other than `"random"` or `"all"`. A negative count
  gave no augmentation, and an unknown selection acted as `"all"`.
- A chart after `exclude` no longer stops the run. After a transform it is drawn.
  Where the chart cannot know the excluded rows, for example after a single
  `n4m` filter, a warning says that it is not drawn.
- `XOutlierFilter` in `by_filter` or `by_tag`, with different steps for the two
  groups, is refused before training. SDK 1.10.0 trained the model, then stopped
  because the filter cannot be stored. Use `HighLeverageFilter` or
  `SpectralQualityFilter` there, or `{"exclude": filter}`.
- `XOutlierFilter` in `exclude` runs together with `sample_augmentation`.
- `CompositeFilter` works in `exclude` and `tag` with every filter of `n4m`, with
  `MetadataFilter` and with members written as dictionaries. It gives the same result as the
  list of its filters.

### Recipes that now run

SDK 1.10.0 refused these recipes before the first fit.

- `y_processing` accepts an n4m step that has an inverse, such as `roles.StandardScale()`, alone
  or in a list. The predictions are those of `StandardScaler()`.
- A `MultimodalDataset` with one source and an ordinary model. Numbers and spectra
  give the scores of the same data given as arrays. Words, images and uneven series
  need a step that turns them into numbers, such as `ColumnTransformer`, `TensorPCA`
  or `RaggedSeriesEncoder`. A `by_source` lane or a merge of the source changes nothing.
- Names of columns in a `ColumnTransformer` that is the first step of a source, such as
  `("soil", OneHotEncoder(), ["soil"])`. Only positions ran. An `n4m` step after it reads
  the numbers that pass beside encoded words.
- `roles.OnPLS` on a dataset with several sources. It reads each source as one block.
- `EdgeArtifactsConfig(enable_edge_curvature=True)` works with its default
  `curvature_type="concave"`, and with `"convex"`. SDK 1.10.0 documented both
  names and refused them. A concave baseline bends down at the edges, like
  `"frown"`, and a convex one bends up, like `"smile"`.
- `verbose` in the `train_params` of a search with a Torch model. It only changes
  the messages.
- `_grid_` beside a model with a fixed parameter, such as `Ridge(fit_intercept=False)`,
  with a splitter of one fold, such as `ShuffleSplit(1)`.
- Several models after a choice of preprocessing (`_or_`, `_cartesian_`) and a
  distance splitter such as `SPXYFold`: each choice gives its own folds.
- `sample_augmentation`, a transform and then a `mean` of branches, with an
  export that predicts like the run.
- Preprocessing steps and `y_processing` before the base models of a
  `MetaModel`, or between them. Each base model fits its own steps in every
  inner fold. `y_processing` applies to the base models; the meta-model learns
  in the units of the target.
- Names of base models (`{"model": ..., "name": "PLS_3"}`) in `source_models`,
  and `source_models="all"` at the second level and above.
- `y_processing` before the branches of a prediction merge.
- A random forest, extra trees or bagging in a branch with
  `missing_source_policy: "zero_with_indicator"`. SDK 1.10.0 stopped after the
  training with "late partial learned state [...] changed".
- `include_original` in a merge. The columns are the original features, the
  features of the branches, then the predictions.
- Branches chosen by position in a prediction merge or a mixed merge, such as
  `{"predictions": [0, 2]}`, and a merge that reads one branch only.
- Preprocessing or `y_processing` before the branches of a feature merge, and
  preprocessing between the merge and the model.
- `y_processing` before branches that share a later model.
- Preprocessing, `feature_augmentation` or `y_processing` before the branches of
  a mean merge.
- `_grid_`, `_cartesian_`, `_or_` between models, and choices in the `params` of a
  model, after `sample_augmentation`.
- `{"_or_": [n4m.roles.PLSRegression(3), n4m.roles.Ridge()]}` as the last step, without
  `model`.
- `_or_` before a PyTorch network with `train_params`. The network keeps its
  layers and its initial weights for each choice.
- A model after branches, without a merge, is trained once per branch. Each of
  these models can be exported: `result.export(path, source=row)`.
- Several models after a merge. Each one is trained and scored on the same
  folds.
- An `n4m.roles` step in these recipes, which ran with a scikit-learn step:
  merged feature branches, `feature_augmentation` or `concat_transform` with a
  `sample_augmentation` or a search on the parameters of the model; merged
  features of one branch only; an empty branch; and `feature_augmentation`
  before `auto_transfer_preproc`.
- An `n4m.roles` step after a learned step and `sample_augmentation`, before
  branches or a second augmentation; a learned `n4m.roles` step, such as `MSC()`,
  before a model with `finetune_params`; steps between a feature merge and the
  model; two `y_processing` steps; and several sources without a splitter.
- An `n4m.roles` model in branches, in a stack, under a `MetaModel`, on several
  sources, and with `y_processing`, `finetune_params` or `train_params`. A model
  that keeps its training rows, such as `KernelPLS`, is still refused there.
- A step given as a class without parentheses, such as `roles.MSC`, before a
  splitter that measures distances. `roles.SNV` and scikit-learn scalers already
  ran.
- One n4m filter in `exclude` with `finetune_params`, `feature_augmentation`,
  `concat_transform`, two `y_processing` steps, or `y_processing` or
  `train_params` on an `n4m.roles` model. A list with this filter already ran.
- `_or_` between a learned step and a row-wise step, such as `StandardScaler()`
  and `Normalizer()`, before `sample_augmentation`: the workspace stores the run.
- An `n4m.roles` model before `sample_augmentation` learns from the measured rows
  only. In 1.10.0 it also learned from the copies made after it.
- **Recheck a `MultimodalRegressor` or `MultimodalClassifier` after an `n4m` step
  on one table of numbers.** SDK 1.10.0 trained and scored the model on the values
  before the step. In one example with `SNV` the RMSECV was 0.137 and is now
  0.223, the value of scikit-learn.
- **Train again a recipe with `sample_augmentation`, then a learned step such as
  `PCA(4)`, then `_or_`.** SDK 1.10.0 left the learned step out of the model, and
  its file could not predict.
- `_zip_`, or a `_grid_` with keys in any order, beside a model with fixed
  `params`. The fixed values stay, and a swept value replaces a fixed one.
- `_or_` between steps with a single fold, given by a fold file or by a splitter
  such as `ShuffleSplit(1)`. The validation rows choose the candidate, and the
  final model learns from all rows of the fold. This also applies to the next
  three lines. A fold file of one fold without choices is still a holdout.
- `_range_`, `_log_range_` and `_grid_` on a model with a single fold.
- `_or_` with `pick`, and `_cartesian_`, with a single fold.
- `_chain_` with a single fold.
- `_or_` between whole `branch` blocks before `{"merge": "features"}`.
- The same with several steps in a branch.
- `run(PipelineConfigs(recipe), ...)` with a choice (`_or_`, `_range_`, `_grid_`) and an
  `n4m` step. It gives the scores of the same recipe written as a list.

The recipes with branches, `sample_augmentation` or choices that are still
refused now get a message that says what to write instead.

### Checking a recipe

- `nirs4all config validate` refuses an unknown step keyword, a class that does
  not exist and an unknown parameter, with the number of the step. SDK 1.10.0
  called all three valid. It now imports the classes by default:
  `--no-check-imports` checks the keywords only. A value that a model refuses
  during its fit is still found by the run only.
- The errors name the cause and what to write for a `MetaModel` on data with
  repetitions, `sample_augmentation` on a `MultimodalDataset`, new data with
  another number of columns than the training data, and `sampler="grid"` with
  `engine="n4m"`.
- It accepts steps that are a class path, a chart name, a list or `null`, as
  `run` does.
- `run` names an unknown step keyword and lists the known ones.
- `run` names a class that it cannot import, and an unknown parameter of an `n4m`
  class. SDK 1.10.0 said `does not yet serialize step keyword(s) ['class']` and
  `name 'ClassVar' is not defined`.
- `run` and `config validate` warn when a member of `_mutex_`, `_requires_` or
  `_exclude_` matches no choice of its generator, and list the choices.
- A run keeps the log file and the console format that you set with
  `nirs4all.core.logging.configure_logging`. It closed the file, which got no message of the
  run. The help of `run` no longer offers `log_file`, `log_format` and `show_spinner=True`,
  which it refuses. The refusal of a log option names `configure_logging`.
- Three errors are one sentence that says what to write, and a `ValueError`: a PyTorch
  classifier with one output and `CrossEntropyLoss`, a network with fewer outputs than classes,
  and a `study_name` that the storage already holds without `resume`. They ended a traceback.
- `nirs4all.visualization.chart_utils` can be the first import of a script.
- Clear messages for three mistakes: `export_native_archive` to a file that exists,
  `calibrate` with a selector that finds no sample, and `sample_augmentation` with a list in place
  of a dictionary. A class object under `"class"` is accepted, as in `{"class": StandardScaler}`.
- `nirs4all recipe-check` warns about a class without its module, such as `KFold` or `SNV`, which `run` refuses. A step
  that holds a note only, such as `{"_comment": "text"}`, or nothing (`null`) does nothing.

### Prediction intervals

- **`nirs4all.calibrate(...)` has a new form, and Nirs4all Core computes it.**
  Give the model and labelled rows that it never saw: `calibrate(model, data,
  coverages=0.9)`. The model is a run result, a `.n4a` file, a
  fitted estimator or a result of `nirs4all_core.run_pipeline`. The answer is
  a dictionary, which `predict_calibrated(calibration, y_pred, sample_ids)`
  applies to new samples. When you only have predictions, use
  `nirs4all.calibrate_predictions`. The [migration
  page](docs/source/migration/python_1_11.md#prediction-intervals) gives the
  old and new calls.
- **A larger independent unit than the sample.** `unit="plot"` gives one score
  to each plot. The rows of one plot resemble each other, and counting each of
  them made the intervals too narrow. A unit whose rows are in two groups of
  `group_by` is accepted. The coverage is then promised in each group.
- **The samples of the model are checked.** `training_overlap` says how many
  calibration samples trained or chose the model, and the guarantee is
  `invalidated` when there are some. When the names cannot be compared, for
  example for a run on rows without names and another dataset, it says
  `not checked`, with a warning. Give the names in a `sample_id` column of the
  metadata.
- Sets of classes for a classifier: `nirs4all_core.calibrate_predictions` with
  `classes=`.
- `predict(coverage=...)` and `predict(model, {"y_pred": ...})` are removed:
  call `predict_calibrated`. `conformal_metrics` gives a list of dictionaries.
  In a workspace, a calibration is saved with
  `save_workspace_calibrated_result`.
- One row has one name. `calibrate` refuses `sample_ids` that differ from the column `sample_id` of the metadata, and a
  `PredictResult` two lists of names: a row that trained the model could pass as a new one. `conformal_metrics` asks for
  the names of the prediction. A name with a space around it is refused.
- A fitted estimator that answers with a `PredictResult` can be calibrated, and the order of its rows is checked. A tuple
  of more than four values is refused, as is an empty `conformal_id`.
- Calibrations made by SDK 1.10 are not read: calibrate again.

### Robustness reports

- **`nirs4all.robustness(...)` has a new form, and Nirs4all Core computes it.**
  Give the model and labelled rows: `robustness(model, data, scenarios=...)`.
  The model is a run result, a `.n4a` file, a fitted estimator or
  a result of `nirs4all_core.run_pipeline`. The rows are `(X, y)`, a dictionary
  with `X`, `y`, `sample_ids` and `metadata`, or a dataset with a `selector`.
  The report is a dictionary, and `nirs4all.robustness_rows(report)` gives its
  scenarios and slices as a table that pandas writes in any format. The
  [migration page](docs/source/migration/python_1_11.md#robustness-reports)
  gives the old and new calls.
- **Two modes fit again.** `mode="matched_recalibration"` calibrates again on
  rows that have the same change, so that the intervals keep their coverage.
  `mode="structural_refit"` trains the recipe of a `run_pipeline` result again
  on training rows that have the same change. Before, both names were
  reserved and refused.
- **The changes of the spectra come from `n4m`.** `spectral_offset`,
  `spectral_slope`, `spectral_scale`, `spectral_shift` and `spectral_noise`
  stay, and `{"operator": {...}}` takes any augmentation of `n4m`.
  - *What moves.* The severity of `spectral_noise` is now a part of the
    standard deviation of each spectrum. It was an absolute value, so 0.02 was
    weak on some datasets and strong on others. A positive `spectral_shift`
    moves the spectrum to higher columns. It moved it to lower ones.
  - *What stops.* `prediction_noise` and `prediction_bias` are refused. They
    added a number to the predictions: the change of the RMSE followed from
    that number alone and said nothing about the model.
- Classifiers have a report too, with the accuracy and the other metrics of
  classes. Before, they were refused.
- Intervals are measured with the calibration given to `calibration=`, or with
  the one inside the `.n4a` file. For a fixed model on changed spectra their
  promise is marked `invalidated`.
- The commands `nirs4all robustness-report` and `nirs4all
  robustness-summary-schema` are removed. `nirs4all workspace robustness
  export` writes `json` or `csv`.

### Calibration and prediction

- `nirs4all.predict` gives the names of the classes, in `y_pred` and `class_names`, for a model
  of text classes that Core trained in any language. A `.n4a` file that Core wrote for a
  classifier now also gives `y_proba`.
- **Recheck conformal intervals calibrated on a dataset with integer or text
  targets.** `nirs4all.calibrate` measured the errors against label numbers
  0, 1, 2... In a test, the half width was 24.7 instead of 1.13. It now reads
  the measured values. Calibration data given as arrays were right. An archive
  that SDK 1.10.0 trained on such targets predicts label numbers: train it
  again before you calibrate it.
- **Test rows come back in the order of your test data.** SDK 1.10.0 sorted
  them by the text of their number, so row 100 came before row 99. If you
  compared `y_pred` with your own `y`, the accuracy or error you computed was
  wrong: 0.45 instead of 0.90 in a test with 40 test rows. `y_true`, `sample_indices` and the reported scores always followed the
  same order and were right.
  - *Who is affected.* Runs whose test rows cross a number such as 10, 100 or
    1000 in the dataset, training rows first. For Methods models: the final
    entry. For every model with folds: the test rows of each fold, `avg` and
    `w_avg`. The validation rows of a stack had the same defect.
  - *What stays.* Scores, and the value of each sample. `nirs4all.predict`
    always kept the given order.
- **Recheck grouped intervals** if a stored calibration artifact was
  assembled or edited outside the SDK. Previous versions accepted a
  group's scores under another group's key and gave the interval of the
  wrong group. In one example the half widths 7 and 2 were exchanged.
  A calibration in which the radius of a group is not that of its own
  scores is now refused. Calibrate again from the original observations.
- DAG-ML now computes split conformal scores, ranks, intervals and
  diagnostics for aligned regression arrays. An endpoint, a width or a
  penalty beyond the float range is infinite, as in 1.10.0. The mean width
  and the interval score are now finite when only their sum leaves that
  range. The last digit of a mean can change. A rank above the sample
  count still gives a fully unbounded interval. The standalone quantile
  function continues to accept signed scores.
- Stacking archives store the fitted input columns, members and weights of
  each estimator and fold. The exported file of a stack with
  `aggregate: "proba_mean"` now predicts. In SDK 1.10.0 it stopped on the number
  of features.
- `NIRSPipelineClassifier.classes_` returns the labels, for example `low` and
  `high`. SDK 1.10.0 returned the class numbers `0.0` and `1.0`. The order of the
  probability columns does not change.
- For a classifier without probabilities (`LinearSVC`, `RidgeClassifier`,
  `SGDClassifier`, `SVC()`), `predict_proba` returns 1 for the predicted class
  and 0 for the others. SDK 1.10.0 returned 0 everywhere.
- **Recheck intervals calibrated on samples that trained the model.** They
  cover fewer new samples than requested: 36 % instead of 90 % in one example.
  `nirs4all.calibrate` still accepts these samples. For a run result, a
  prediction row or a workspace chain, it now names them in a warning and
  marks the guarantee as `invalidated`. It cannot check an archive, an
  estimator or an array. With `predictor=` or `predictor_bundle=`, a warning
  says so, and `conformal_guarantee_status` has a `training_overlap` entry.
  The intervals do not change.
  - *Recipes with `sample_augmentation`.* Their training samples are recognized
    too. The original rows now keep the generated sample IDs of the dataset.
    These IDs changed when synthetic rows were added. Predictions do not change.
  - *`run(tuning=..., calibration=...)`.* The `winner` rows are compared with
    the training rows and with the rows that scored the trials, by sample ID,
    or by equal spectra without IDs. With training rows as `winner`, intervals
    asked for 90 % held 43 % of new samples, and nothing said so.
  - *One model without a splitter.* Its test rows remain valid calibration
    samples: they neither trained nor chose it. With several models, only the
    test scores can compare them, so the guarantee is `invalidated`.
- General archive, session and workspace predictions expose the ordered
  sample IDs on `PredictResult.sample_ids`. `data={"X": X, "sample_ids": ids}`
  names the rows. One name for two rows, or another number of names, is refused.
  SDK 1.10.0 ignored the names.
- `nirs4all.predict` returns the class probabilities of a classifier on new
  rows: `PredictResult.y_proba`, with the class of each column in
  `class_names`. This includes stacks and joined sources. Both are `None` for
  regressors, mean fusions and classifiers without `predict_proba`.
- A classifier with several targets, such as `MultiOutputClassifier`, returns
  classes without probabilities. With targets coded 0/1, the run says so in a
  warning. SDK 1.10.0 refused these runs with a splitter. The score is the mean of
  the scores of the targets in every fit, also with generators, `finetune_params`
  or no splitter. Each target can have its own classes, numbers or texts.
  A row without a class in one of the targets takes no part in the fits and the
  scores of all targets. `result.predictions` has its predicted classes, in the
  partition `prediction`, but the workspace does not store them.
- `PredictResult.to_dataframe()` starts with the column `sample_id` when your rows
  have names. SDK 1.10.0 did not show them. Select the predictions by the name
  `y_pred`, not by position.
- `NIRSPipelineClassifier.classes_` gives the training labels in the order of
  the `predict_proba` columns. SDK 1.10.0 gave internal class numbers.
  `predict_proba` now also works for a stack.

- Continuous targets cut into bins (`KBinsDiscretizer` in `y_processing`)
  followed by a classifier, without a splitter, now also store the class
  probabilities. A bin without any training sample has the probability zero.
  `nirs4all.predict` returns them from an archive too. Bins that each fold
  learns (`KBinsDiscretizer` with `KFold`) give no probabilities, and a
  warning says so.
- A stack on a target that `y_processing` cuts into classes stays refused. The
  message now gives this cause.
- **Train again after `retrain` of a recipe with `exclude`, in transfer mode, or in
  full mode from a result (`result.best`).** The model learned from all new rows,
  outliers included. The filters of the recipe,
  fitted on the new rows, and its `sample_augmentation` now apply. With an
  augmentation first, both stopped with an error. When a filter or an augmentation
  works on transformed spectra, the transfer mode is refused: use the full mode
  from an `.n4a` file. That mode was right, except for the file of a run with
  `_or_` or `finetune_params`, which also learned the outliers.
- **Train again after `retrain(mode="full")` from the file of a stack with named
  branches**, such as `{"branch": {"a": [...], "b": [...]}}` with
  `{"merge": "predictions"}`. SDK 1.10.0 trained the first branch only, without
  the meta-model and without a message. Branches written as a list were right.
- A full retrain from the file of a run with branches and no merge trains the
  exported branch, as it does for several models in a row. SDK 1.10.0 trained
  every branch and kept the best one on the new data.
- **Recheck models from `retrain` when the recipe declares `fit_inputs`**, such as
  the weight column of `{"model": roles.WeightedPLS(), "fit_inputs":
  {"sample_weight": "w"}}`. This concerns `mode="transfer"`, and `mode="full"`
  from `result.best`. SDK 1.10.0 forgot the declaration and trained with weights
  1, without a message. In one example the predictions move by up to 3.11, for
  targets with a standard deviation of 6.6. Both now read the column of the new data, as
  `mode="full"` from an `.n4a` file always did, and refuse data without it. A full
  retrain after a transfer reads it too, also for a preprocessing such as `EPO`.
- **Recheck a stack of PLS models with a final `Ridge` that you ran with
  `engine="native"`.** SDK 1.10.0 scaled the PLS predictions before the `Ridge`, which
  scikit-learn does not do: with `alpha=1` the predictions moved by about 5 % of their
  standard deviation, with `alpha=100` by 78 %. It also ignored `scale=False` and the
  other options of `PLSRegression` in the branches. The `Ridge` now equals
  scikit-learn, and these options are refused. Without `engine="native"` the stack was
  right.
- **Check the predictions of models with several sources, if the new data lists them in
  another order.** A saved model held the positions of its sources only. New data with `snp`
  before `nir` gave wrong predictions without a message when the widths fit: up to 25.0 away
  in one example. With `DatasetConfigs.from_io`, the model now stores the `id` of each source.
  `predict` and `retrain` find the sources by name, and refuse data that lacks one of them.
  Arrays and files without an `id` are read by position, as before.
- `predict` on another number of columns than the training data gives both numbers for every
  recipe, also after `feature_augmentation`, `concat_transform`, a stack or an `n4m` step.
- `retrain(mode="transfer")` runs for a model trained on `{"merge": "features"}`. It keeps the
  fitted branches and fits the model on their columns. It stopped with a traceback.
- A session loaded with `load_session` can `retrain`, and then predicts and saves with the new
  model. The history of a session no longer holds the text of arrays.
- **Check the file names in scripts that export models.** `result.export("model_v1.2")` writes
  `model_v1.2.n4a`. SDK 1.10.0 replaced everything after the last point: `model_v1.2` and
  `model_v1.3` both gave `model_v1.n4a`, and the second export replaced the first file. Names
  without a point and names with `.n4a` do not change. Use the path that `export` returns.
- `export` refuses a name with `.pkl`, `.joblib` or `.py`. It wrote an `.n4a` file under
  another name.
- `nirs4all.predict(result, X)` works, with the model of `result.best`. It was refused.
- `nirs4all.predict` and `nirs4all.load_session` accept the `.n4a` file of a stack that
  you ran with `engine="native"`. They refused it.

### Classifiers and networks

- **Run classifiers merged with `{"merge": "mean"}` again in another form.**
  This merge is now refused for classifiers. SDK 1.10.0 averaged the class
  numbers.
  - *Predictions.* The exported model returned that average, such as 0.5 for
    the classes 0 and 1, or 6.5 for the classes 5, 8 and 11. Text labels failed.
  - *Scores.* They described the average rounded to a class, not the values
    returned. With three classes and three branches, 9 of 60 test samples got a
    class that no branch chose.
  - *What to use.* `{"merge": "predictions"}` followed by a classifier, or one
    scikit-learn `VotingClassifier`. Regressors keep their results.
  - *Saved models.* An archive of such a merge no longer predicts. A mean of
    regressors still does, also when a regressor has an attribute `classes_`.
- **Run SHAP again for a classifier whose labels are not 0, 1, 2, ... or are bins.** With
  labels 10, 20 and 40, SDK 1.10.0 explained the label number of the predicted
  class: the values and the base summed to a number from 10 to 40. It refused
  `output_index` 1 and 2, and text labels failed. The values now sum to the
  probability of the class that you select, in the order of the sorted labels.
  This applies to both explainer backends. Labels 0, 1, 2, ... and regressors
  keep their values.
- A regressor such as `PLSRegression` on text labels gives a warning. It learns
  the numbers of the labels as quantities, and the run gave an RMSE without a
  message. The warning names the classifier to use. Results stay the same.
- SHAP of a classifier without `predict_proba`, such as `SVC` or
  `RidgeClassifier`, now gives a warning. The values explain the number of the
  predicted class, so classes 0, 1, 2 and 10, 20, 40 give different values for
  the same model. Text labels are refused with the same explanation. Wrap the
  classifier in scikit-learn's `CalibratedClassifierCV` to explain
  probabilities.
- `explain(..., explainer_type="kernel")` gives the same values at each call, and
  `explain` leaves the global NumPy generator as it was. In SDK 1.10.0 one value of
  an example was 0.056, then 0.000.
- **Draw the spectral SHAP figure again if the last bin did not end on the last
  channel.** SDK 1.10.0 left out the remaining channels: with 125 channels and
  the default bins, the last 5. A shorter last bin now shows them. The SHAP
  values and the complete bins stay the same.
- Classifiers that return `float32` probabilities, such as `GaussianNB` on
  `float32` spectra, run on any number of rows. SDK 1.10.0 refused the run as
  soon as one row missed a sum of one by more than 0.000001. The limit for
  these rows is now 0.000345, the value above which `log_loss` of scikit-learn
  warns.
- An AutoGluon classifier returns the labels of your dataset, as scikit-learn
  classifiers do. SDK 1.10.0 returned the values of AutoGluon, which can be class
  numbers.
- `patience` for a PyTorch or JAX model now gives a warning. It never had an
  effect: no training row is held out to monitor, so every declared epoch runs.
  The warning gives their number. Results stay the same.
- PyTorch networks such as `decon_Sep`, and `nicon` on 175 to 219 bands, train when the
  last batch has one row: this row joins the batch before it. SDK 1.10.0 stopped with
  "Expected more than 1 value per channel", for example with 65 training rows and
  `batch_size=32`. JAX classifiers with three classes or more stopped there too. Runs
  that worked keep their results.
- A PyTorch network that was trained before the run now gives a warning. Every
  fold starts from its weights, as in SDK 1.10.0, so the score is too good if it
  saw rows of the dataset: in one example an RMSE of 0.19 where a new network
  had 1.42. Give a new network or its factory. The page *Deep Learning* says
  which networks the run can recognize.
- A Keras network that was trained before the run gives the same warning. In one
  example the RMSE was 0.02 where a new network had 1.56.
- The rows of a classifier store the class probabilities in `y_proba`, for each
  fold and for the final model. In SDK 1.10.0 this array was empty for a
  classifier without other steps. The scores are the same, except in the rows
  `avg` and `w_avg` of a PyTorch, Keras or JAX classifier, and of every classifier
  after a join of sources. These rows now use the mean probability instead of a
  vote, as in every other recipe.
- A classifier whose `predict_proba` does not give one column for each class of
  `classes_`, with rows that sum to one, still runs without a splitter, and now also
  with one. A warning names the first fold, or the final model, and the reason.
  When a fold has no valid probabilities, no row of this model has them, and its rows
  `avg` and `w_avg` count votes. When only the final model has none, only its rows
  lack them, and all scores are those of SDK 1.10.0. A stack that learns from
  these probabilities stays refused.
- **Recheck classifications whose targets were added with several calls of
  `add_targets`.** Two classes that first appeared in two different later calls
  became one class. With a new class between the first ones, the workspace did
  not store the run. The classes are now those of all training rows, as with a
  single call.
- **Breaking:** networks that classify predict your labels and give class
  probabilities. A PyTorch classifier gave class numbers: 1, 0, 2 for the labels
  3, 1, 5. TensorFlow and JAX networks use the same decoder.
- A run is stored when a file of its code changes during the training, for example
  when you save your script. A warning names the file, and the stored run
  describes the file as it was at the start.
- **Train JAX models again if you wrote a `loss` or gave a seed.** SDK 1.10.0 ignored both. A
  regression always learned with the squared error, and the initial weights always came from
  seed 0. `loss` in `train_params` now accepts `mse` or `mae` for a regression, and
  `crossentropy` for a classification. Another name is refused. The weights and the order of
  the rows follow `random_state` of the run. In one example the RMSECV is 15.76 with seed 7,
  and stays 14.74 without a seed. Without both options the results stay the same.
- A chart that fails no longer stops the run after the training. A warning gives its name, and
  the run keeps its models and scores.
  `chart_2d` and `chart_3d` accept several targets: the first one gives the colours.
- The workspace stores the PyTorch networks `transformer`, `transformer_VG`,
  `transformer_model` and their `_classification` forms, and `export` writes them.
- **Breaking:** without `loss`, a PyTorch classifier uses the cross-entropy
  instead of `MSELoss`. In an example, the balanced accuracy goes from 0.52 to
  0.86. A written loss is obeyed, and `MSELoss` gives a warning. A network with
  several outputs, but fewer than classes, is refused: it could never predict
  the last classes.
- In a notebook on a machine without a display, such as a server, the figures of `explain`
  appear in the page. They were closed, with a warning in the log only.
- The class numbers of a PyTorch network with one output for three classes or more no longer
  hold `-0.0`.
- `branch_summary` and `plot_branch_comparison` also run on a stack with named branches with
  `score_scope="cv"` or `"all"`: the final model of the stack is the row `no_branch`. A chart
  of a partition without scores says so. Both stopped with an error, as in SDK 1.10.0.
- `result.top(1)[0].eval_score()` gives all scores of a classifier. Without arguments, it
  stopped with an error, as in SDK 1.10.0.

### Workspaces

- `nirs4all.workspace` has `open_workspace`, `create_workspace` and
  `import_workspace` of Core. An open workspace lists the runs with their
  status and dates, ranks their predictions, exports a model, keeps named
  recipes, merges another workspace, removes a run and makes a copy. The other
  languages and the command line have the same operations.
- Removed: `PipelineLibrary` (use the named recipes), `Predictions.merge_stores`
  with `MergeReport`, `query`, `store_stats`, `remove_run`, `remove_dataset`,
  `remove_bottom`, `from_parquet`, `save_predictions_to_csv`,
  `get_predictions_by_step`, `filter_by_branch`, `get_models_before_step`,
  `get_configs`, `get_similar`, `pred_long_string` and the argument `store`,
  `WorkspaceStore.delete_prediction`, `delete_dataset_predictions`,
  `list_projects`, `get_project`, `get_project_by_name`, `update_chain_summary` and
  `bulk_update_chain_summaries`, and `ArrayStore`, `prediction_export` and
  `model_catalogue` of `nirs4all.pipeline.storage`.
- **`nirs4all.run` writes a Core project. SDK 1.11 does not open the
  `store.sqlite` workspaces of SDK 1.10.0 and has no converter.** Use a new
  directory, and keep the old environment to read old results.
  `nirs4all workspace convert` and `copy-v5` are removed. So are
  `nirs4all.workspace.upgrade` (`upgrade_workspace_copy`) and
  `nirs4all.workspace.compat` (`inspect_workspace_format`, `WorkspaceFormatInfo`,
  `ConversionRequired`). `open_workspace(path)` and a run refuse a folder of 1.10
  with a message, and do not change it.
- `duration_ms` in `list_pipelines()` is the time of the variant: training and
  prediction of all its steps in every fold, and in the final fit if the variant is
  selected. It leaves out reading, scoring and storage. SDK 1.10.0 gave the time taken to
  write its rows, 0 or 1 ms. It is `None` where a variant is not timed, as for a recipe
  without folds, with a stack or with an augmentation. `created_at` and `completed_at` of
  `list_runs()` give the time of the whole run.
- `generator_choices` in `list_pipelines()` lists the choices that made the variant, for
  example `[{"_range_": 4}]`. SDK 1.10.0 left it empty.
- When one variant of a search fails, the message ends with its name and its parameters.
- Large searches need more memory at the end of the run, because the test rows of each
  fold are now stored: 3.3 GB for 1,000 variants, against 2.1 GB in SDK 1.10.0. Runs on
  large data are faster (PLS on 10,000 rows of 2,000 bands: 14 s of CPU, against 33 s).
- The stored reports of a regression (`score_set`) no longer hold `accuracy`,
  `balanced_accuracy` and `f1`, which had no meaning there. The other scores, the scores of a
  classifier and the chosen model are the same. Workspaces written before keep them.
  `result.best_accuracy` is therefore NaN for a regression.
- A default run keeps the fitted model of any pipeline that trains,
  including your own transforms, filters, estimators and Torch modules.
  A metadata branch with one model per partition and no merge keeps its
  scores and predictions, and the run warns that its models are not stored.
  Use `result.export("model.n4a")` to keep them.
- Three columns of the results tell more than in SDK 1.10.0. `model_name` of a final
  stacked model is the `name` that you wrote (it was `Ridge` or `MetaModel_Ridge`),
  and `preprocessings` names the steps of a plain recipe (it was empty). Each
  prediction of `by_source` branches joined by `concat` is stored once, not twice.
  The scores are the same.
- A run whose sample names are NumPy whole numbers in an object array is stored, as
  in SDK 1.10.0.
- A stored model still opens after an update of Python, nirs4all or another
  package. `predict`, `explain` and `retrain` then give one warning with the
  old and the new version of each changed package. They refuse a model when
  the source file of your own transform or estimator changed, and name the file.
  SDK 1.10.0 used the changed file without a message. For a class of the main
  script or of a notebook, they use the class of the present script or session
  and give a warning, because its code cannot be compared.
- Reopening a Python model from a workspace executes stored Python state.
  `predict`, `explain` and `retrain` therefore require
  `trust_host_state=True` for a project that you or someone you trust
  wrote. A result that comes back from another process or from a pickle file
  needs it too. A row of a run of the same session does not need it, nor does a
  file written with `result.export("model.n4a")`. For example,
  `nirs4all.retrain(result.best, (X, y))` also works after `result.close()`.
  A row read from the workspace, or a `chain_id`, needs it.
- `predict`, `explain` and `retrain` accept
  `{"chain_id": ..., "workspace_path": ...}` for a retained model.
- `predict` looks for a `chain_id` or a result row in the given
  `workspace_path`, then in the workspace of the `session`, then in the one
  that the row names, then in `./workspace`, as SDK 1.10.0 did.
  `all_predictions=True` gives a warning for these models, because a workspace
  keeps the final model only.
- A cross-validation row of the winning configuration still predicts with the
  final model. A warning now says so. A row of another configuration is refused.
- The `n4a.py` script export format is removed. `export` refuses other formats
  with a message that names `.n4a`.
- Runs without a splitter now report `n_features`.
- Branches without a merge are one run, as in SDK 1.10.0, with one chain for
  each branch. `WorkspaceStore.list_pipelines` now gives one pipeline for each
  branch, with the recipe of that branch. The recipe of the run has all of them.
- Several processes can train in one workspace at the same time, and every
  run is stored. A reader keeps the revision that it opened while another
  process writes.
- A workspace that also holds runs of a later version of nirs4all opens. A
  warning names these runs, and the lists leave them out.
- When a later model of a pipeline fails, the runs of its earlier models have
  the status `incomplete`, and `error` gives the reason. SDK 1.10.0 listed
  them as `completed`.
- A run that fails before its first result is in `list_runs()` with the status
  `failed`, its recipe and its error. The exception is raised as before.
- A pipeline shape that DAG-ML does not run raises an `RtError` that is also a
  `ValueError`. SDK 1.10.0 raised a `ValueError` in a workspace made with
  `nirs4all_core.native_workspace`, and an `RtError` elsewhere.
- `predict` and `explain` say when a model file does not exist. The error is a
  `FileNotFoundError`, and also the `RtError` or `ValueError` of SDK 1.10.0, so
  code that catches one of them still works.
- A run without folds has no `avg_val_score` in
  `query_aggregated_predictions(score_scope="final")` or `"all"`. SDK 1.10.0
  gave the test score there: in one example 0.718, the RMSE of the test rows.
- `nirs4all workspace query-best` ranks on validation scores and prints one line
  for each chain. SDK 1.10.0 printed one line for each stored prediction, ranked
  on the test score. It still does so for a test or training score when you ask
  for it.
- `result.export("model.n4a", chain_id=...)` for a configuration that lost the
  search raises a `ValueError`, because only the winner keeps its model. SDK
  1.10.0 raised a `NotImplementedError`.
- A prediction saved with `save_workspace_predict_result` is listed by
  `Predictions.from_workspace` and `WorkspaceStore.query_predictions`, as in SDK
  1.10.0. Its row has `refit_context="standalone_prediction"` and no run, chain
  or score, so no ranking returns it. SDK 1.10.0 made a run and a chain for it.
- In `Predictions.from_workspace`, the `config_name` of a final model ends with `_refit`, as in the
  result of the run. A filter on the name without it returns the fold rows only.
- `query_predictions(limit=...)` returns the rows of the newest run first. SDK 1.10.0
  sorted by partition and fold, so the same limit gave other rows.
- `WorkspaceStore` reads one run at a time, and a ranking reads the scores without
  the prediction rows. `query_predictions(limit=...)` stops when it has enough rows.
  After searches of 1,000 configurations, the first ranking or list still takes one to
  four seconds for each run that it reads, and `get_prediction` two to three. SDK
  1.10.0 took less than 0.3 seconds.
- `created_at` of a result row is in UTC and says so (`+00:00`). SDK 1.10.0 gave
  the local time without a zone. The tables of a workspace give UTC without a
  zone, as before.
- `created_at` is empty in `list_conformal_results`, `list_robustness_results` and
  `list_tuning_results`. The newest result still comes first.
- `predict` with a row of a run made with `save_artifacts=False` raises a
  `ValueError`. SDK 1.10.0 raised an `RtError`.
- A list with several datasets gives a warning, because their raw errors are
  not comparable. Filter the query to one dataset before you choose a model.
- The summary of a run with an `aggregate` column has the test score of the
  aggregated rows in `final_agg_test_score`. It was empty.
- `WorkspaceStore.list_runs()` always has the same ten columns with the same
  types, also in an empty workspace. In SDK 1.10.0 an empty workspace had no
  column, and a column without values had no type.
- A ranking over several metrics is refused: give one metric per call, for
  example `query_top_chains(metric="balanced_accuracy")`. SDK 1.10.0 sorted the
  metrics together and placed the worst classifier first.
- The Inspector confusion matrix counts each sample once for each run. SDK
  1.10.0 counted a validation row three times and a test row six times.
- The Inspector bias and variance view uses the test rows when you ask for a
  test score. SDK 1.10.0 showed the validation result under that name.
- Recipes with a transform of `n4m` now have the test predictions of each fold
  and of the averages, like other recipes: 17 rows instead of 12 for one model
  and three folds. `result.num_predictions` counts them. Scores do not change.
- A calibration, robustness report or tuning result that names a run, pipeline,
  chain or prediction is no longer listed or loaded once that is removed, as in
  SDK 1.10.0. Its record stays in the project files, also in a `backup`.
- An ID that the workspace does not have is refused with a `ValueError` when
  you save such a result. SDK 1.10.0 raised a `sqlite3.IntegrityError`.
- `predict`, `explain` and `retrain` name a `chain_id` that the workspace does
  not have. The error is an `RtError` and a `ValueError`, so code that catches
  the error of SDK 1.10.0 still works. It does not ask for
  `trust_host_state=True`, because no model would be loaded.
- `WorkspaceStore.replay_chain` requires `trust_host_state=True`. In SDK 1.10.0
  it stopped with an error on every run of `nirs4all.run`.
- `run(..., retain_inputs=True)` accepts `sample_augmentation` and keeps the
  inputs of the original rows. Training predictions with augmented rows have none.
- **The calls that wrote or maintained the store of SDK 1.10.0 piece by piece
  are retired.** They are `begin_pipeline`, `save_chain`, `save_prediction`,
  `save_artifact`, `load_artifact`, `create_project`, `gc_artifacts`, `vacuum`,
  `transaction` and similar methods of `WorkspaceStore`, and `flush`, `compact`
  and `clean_dead_links` of `Predictions`.
- `nirs4all.pipeline.storage` no longer has `ChainBuilder`, nor the functions
  `workspace_store_read_contract`, `workspace_store_results_summary_contract`
  and `studio_run_detail_http_contract` with their JSON files. They described
  the tables of the old store. `studio_run_detail_http_inputs_v1` stays.
- See [Artifacts and storage](docs/source/developer/artifacts.md) for every retired
  call and its replacement.
- `project=` of `nirs4all.run` is a text label. A `Path` object is refused before the run: use
  `workspace_path`.
- `plot_top_k` draws the models of the same name of each branch. The residual
  axis says predicted - true.
- On Windows, `export` and `session.save` can replace an `.n4a` file that a loaded
  session still reads. SDK 1.10.0 stopped with `PermissionError: [WinError 5]`.
- On Windows, `predictions.top(...).save(...)` writes UTF-8 as on Linux. SDK 1.10.0
  stopped on a name with a character outside the code page, such as a Greek letter.
- The commands `nirs4all workspace` and `nirs4all artifacts` print their results. In
  SDK 1.10.0, `list-runs`, `stats` and `query-best` printed nothing.
- A `.n4a` file saved by nirs4all Web is refused with a sentence that says it opens
  only there. The message of SDK 1.10.0 asked for data that cannot help.
- A recipe with several models whose process is killed before the last one is shown as
  `incomplete` in its workspace, with the reason in `error`. It was shown as `completed`,
  because only a Python exception was recorded. While such a recipe still runs, its first
  models show `incomplete` too. Runs stored before this version keep their status.

### Methods come from `n4m`

- **Breaking:** the SDK no longer has its own copy of a method that `n4m` has.
  `StandardNormalVariate`, `SavitzkyGolay`, `savgol` and `IdentityTransformer` of
  `nirs4all.operators.transforms`, `nirs4all.operators.methods` (`MethodsSNV`,
  `MethodsPLS`) and the AOM and POP models of `nirs4all.operators.models` are
  removed. The
  [migration guide](docs/source/migration/python_1_11.md#classes-that-moved-to-n4m)
  gives the class and the parameters that replace each name.
- A stored recipe (JSON, YAML, dict) that names a removed class still runs when
  `n4m` has the same method. The class of `n4m` is read, with the defaults of
  1.10.0, and one warning for each old name says what to write. Any other removed
  name is refused, and the message gives the replacement or says that there is
  none. The error of an import such as
  `from nirs4all.operators.models import AOMRidgeRegressor` says the same, also from
  a module that is gone, such as `nirs4all.operators.models.sklearn.aom_ridge`.
- **Deprecated:** scripts can still import `StandardNormalVariate`, `SNV`,
  `MethodsSNV`, `SavitzkyGolay`, `IdentityTransformer`, `AOMPLSRegressor` and
  `POPPLSRegressor` from their old place in 1.11, with a `FutureWarning` that says
  what to write. They take the arguments and defaults of 1.10 and give an object of
  the class that replaces them, so archives name that class. These imports stop in
  1.12. Six uses stop now: `transform` without `fit`, a class that inherits from
  an old name, `StandardNormalVariate(axis=0)`, which scales each band as
  `StandardScaler` does, `SavitzkyGolay` on a 3-D array, `set_params(axis=...)` or
  `set_params(copy=...)`, and the search key `standardnormalvariate__with_std` of
  scikit-learn's `make_pipeline`, which is `snv__with_std` now.
- `roles.SNV` and `roles.SavitzkyGolay` return float64. The removed classes
  returned the type of their input, so the predictions of a recipe move by
  rounding, also when it keeps the old names. A model that is sensitive to rounding
  moves more: up to 2 units, for targets up to 128, with `Ridge` and a very small
  `alpha`.
- **Use fewer components than bands after SNV.** `PLSRegression` finds only 4 components in
  5 bands after SNV. The fifth one is a rounding error, which is now smaller. In one example
  the RMSECV with 5 components is 42.3. It was 1.92 in SDK 1.10.0, and it is 1.91 with 4. A
  warning gives the number of components to use.
- **Recheck every model that uses one of these `n4m` methods with its default
  values.** They now have the default of the paper or of the reference package. An
  explicit value keeps its results, except with `RobustPLS`. The errors below are
  medians on simulated datasets, in standard deviations of the target.
  - `roles.REP`: `vip_threshold` is 0.5. The error of a PLS on the selected
    wavelengths goes from 0.40 to 0.18. `vip_threshold=1` gives the old result.
  - `roles.RandomSubspacePLS`: each model uses half of the wavelengths, not 10.
    The error goes from 0.271 to 0.144. `features_per_subspace=10` gives the old
    result.
  - `roles.LWPLS`: near samples now weigh more than distant ones. The error on a
    curved response goes from 0.375 to 0.317. `lambda_in_similarity=0` gives the
    old result. With the new default, `n_neighbors` has no effect in
    `mode="weighted"`.
  - `roles.CPPLS` with several targets: it follows the method of the R package `pls`. SDK 1.10.0
    used the direction of an ordinary PLS2, so its results change: in one example the RMSECV on
    two targets goes from 2.92 to 3.91. With one target and `gamma=0.5` nothing changes. The
    other values of `gamma` now have an effect.
  - `roles.SparsePLSDA`: a linear discriminant gives the class. The error rate goes
    from 27 % to 14 %. `classifier="indicator"` gives the old result.
  - `roles.YOutlierFilter`: `threshold` is 3 for `method="zscore"` and 3.5 for
    `"mad"`. The filter removed 12 % of ordinary rows and now removes 0.1 %.
    `threshold=1.5` gives the old result. `"iqr"`, the default method, does not
    change.
  - `roles.BiPLS` and `roles.SwpaPLS`: up to 10 components instead of 2.
    `n_components=2` gives the old result.
  - `roles.RobustPLS`: the constant, the number of iterations and the centre are
    those of the paper. With 10 % of wrong reference values the error goes from
    0.100 to 0.075. The old predictions depended on the order of the rows, so no
    setting gives them back. `preset="chemometrics_1_4_4"` gives the values of the
    R package `chemometrics`.
    The recipe name `n4m.RobustPLS` also does up to 30 iterations; it did 20.
  - The recipe names `n4m.RidgePLS` and `n4m.SparseSIMPLS` divide each band by its
    standard deviation, as `roles.RidgePLS`, `roles.SparseSIMPLS` and the portable runs do.
    Without a `ridge_lambda`, `n4m.RidgePLS` takes 0.1; it took 1. Predictions change: in
    an example of the tests, from 1.020 to 1.215 and from 0.991 to 1.214.
    `scale_x: false` and `ridge_lambda: 1` give the old `n4m.RidgePLS`; the class
    `pls4all.sklearn.SparseSimplsRegression` gives the old `n4m.SparseSIMPLS`. Archives of
    1.10 predict and train again as before.
  - `AOMPLSRegressor`, `POPPLSRegressor`, `roles.AOMPLS` and `roles.POPPLS`: up to 15
    components, 5 folds and the compact bank of the AOM paper, instead of 3
    components, 3 folds and other operators. The error of `AOMPLS` goes from 0.149 to
    0.133. The migration guide has the old settings. `scale_x` and `scale_y`, which
    had no effect, are refused. So are `center_x` and `center_y` of the POP classes,
    and all four in `roles.AOMOperatorPLSStack`. Remove them: the result is the same.
  - `roles.AOMRidgePLSSuperblock`, `roles.AOMPLSSuperblock` and
    `roles.AOMChainRidgePLS`: 1 to 15 components are tried, not 2 only.
    `pls_components=(2,)` gives the old choice.
- **Do not use the predictions of `POPPLSClassifier` of earlier versions.** Its
  classifier was trained on one set of scores and applied to another, so its
  classes could be wrong. The class is removed. Train again with
  `roles.AOMPLSDA(selection="per_component")`. `AOMPLSClassifier` did not have this
  defect.
- A recipe that names `n4m:preprocessing.derivatives.savitzky_golay` without
  `window_length`, `polyorder` or `mode` gives a warning: the defaults are those of
  Methods (5, 2, `mirror`).
- Archives and workspaces hold every parameter of an `n4m` step from now on, so a
  later change of a default does not change what they describe.
- An exported model with a transform of `n4m` before a sample augmentation now
  predicts exactly as its run. Its scores differed by about 1e-7.

### Minimum versions of the dependencies

- Use Core 0.11, DAG-ML 0.13, DAG-ML Data 0.4, IO 0.8, Formats 0.6 and Methods 1.11.
- The declared minimum versions are now versions that work with NumPy 2.0 and
  with nirs4all: polars 1.32.0, pyarrow 16.0.0, h5py 3.11.0, PyWavelets 1.6.0,
  optuna 3.1.0, joblib 1.3.2, referencing 0.31.0, pydantic 2.0.1, ikpls 1.2.5 and
  pyopls 20.2, and in the extras matplotlib 3.8.4, shap 0.46.0, jax 0.4.26,
  TensorFlow 2.18.0, PyTorch 2.4.1, Keras 3.5.0 and AutoGluon 1.3.0.

### The Python engine is removed

- The engine of 1.10 in Python is gone, with everything that only it used:
  `nirs4all.pipeline`, `nirs4all.controllers`, `nirs4all.synthesis`,
  `PipelineRunner`, `PipelineConfigs`, `PredictionAnalyzer`, `WorkspaceStore`,
  `BundleLoader` and the registry of controllers. The option `engine` and the
  variable `NIRS4ALL_ENGINE` are gone too. The
  [page of changes](docs/source/migration/python_1_11.md#what-left-the-package)
  gives the replacement of each name, or says that there is none.
- A recipe, a dataset or an option that Core does not run raises
  `nirs4all.UnsupportedRecipe`. No other engine tries it.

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
