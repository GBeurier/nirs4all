# Changelog

## [0.11.0] - Unreleased

- `results(run, "choices")` shows the choices and candidate scores Methods declares for each fitted step, including VSN settings and AOM operator and chain names. Recipes with `steps` and `candidates` now give these rows too.
- Fold charts show every row under “Missing target” when the first target is missing throughout a dataset with several targets.
- In a web page, `diagnostics.explain.model_agnostic` takes `n_permutations` again.
- `explain` gives VIP, selectivity ratios and coefficients of a fitted native regressor in every binding. The spectral chart labels model columns separately when preprocessing changes the bands.
- `explain` restores the target unit for coefficients after scaling, labels coefficients of a transformed target when the unit cannot be restored, and refuses a `group_ranges` entry that crosses sources.
- `chart("folds")` with a dataset and a pipeline shows the run’s fold assignments before fitting a model. Runs of transformations alone return held-out spectra and their band coordinates when known.

- JavaScript reads selected files and configurations on a page. Saved dataset records support row queries and edits on Node.js and in a browser.
- Web pages run JavaScript controllers, classes and ml.js models in recipes and can exchange saved JSON models with Node.js. The ml.js k-NN model now needs `allow_training_rows_in_artifact: true` on both hosts because it keeps training rows.

- `by_repetition: true` joins the scans of the declared `repetition` also when the dataset turned `aggregate` off. Classes vote.
- `exclude` works before a stack that reads predictions and columns. The run was refused as soon as the filter removed a row.
- `by_repetition: true` joins the scans of the declared `repetition` when `aggregate` names another column, and `fold_id: "fold0"`
  finds the joined row of this fold.
- Python reads a named step that holds a `MetaModel`, a `RaggedSeriesEncoder` or a residual model.
- The confusion matrix of a run without test rows counts the validation predictions of every fold. A matrix of one fold names it in its title. `dataset` and `add_samples` take `unit` for named columns too, and read the unit that the names write.
- `explain` checks figures before computing predictions. R, Octave and JavaScript can request chart descriptions with shared or per-figure settings.
- A calibration of named classes warns when new probabilities have no names. Measurements without names follow the order of the predictions beside them, also when these show numbers.
- `compare_preprocessings` computes `cka` and the explained variance on the kept components, and a pair of datasets keeps the order of the raw spectra.
- `chart` draws `spectral`, `beeswarm` and `waterfall` from explanations with input rows. Dataset charts keep the exact training and validation rows, including a single declared split.
- `procedure-charts-run` names unnamed matrix rows and joins paired samples by ID when `params.paired` is true.
- The Python capability table now lists the functions of `nirs4all`. Use `nirs4all.command` for portable runs and archive operations and `nirs4all.export_onnx_linear` to export a fitted estimator.
- The Core CLI retrains classifiers with text labels and names the missing host when a saved recipe needs another language. The release check exchanges fresh files between Python, R, Octave and Node.
- `compare_preprocessings` gives distances side by side in `pairs` and ranks mean improvements in `summary` in Python, R, Octave and JavaScript.

- Calibration, coverage and robustness match named targets and class probabilities across tables. Octave and Node.js can read partition tables in memory in a dataset configuration.
- The export of a model from a workspace writes over an older file and makes a missing folder, like the export of a run.
- Install and import `nirs4all` for all Python functions. The compiled wheel is internal and the `n4a` import is gone.

- Results and charts now join scans with `by_repetition`, `repetition_method` and `repetition_exclude_outliers` in every language. These replace `aggregate` in results and `by_sample` in charts. A chart without predictions, such as `targets` or `folds`, refuses them. `compare` joins the scans with the method that the dataset declares; it took the mean.
- After `rep_to_sources` or `rep_to_pp`, new data pairs its instruments and their bands by name in a prediction and a retraining. A renamed instrument or a missing band is refused, and an additional instrument is left out.
- A run reads a single recipe file in the same way as a list of files, including in Octave.
- Python workspace predictions accept NumPy sample IDs. After a failed archive read, even an empty read reports the failure.
- Saving a run writes its model once and shares the same experiment files between the workspace and the results folder.
- Removed unused Rust helpers for staged selection, PLS, tuning, file conversion and archive updates, along with unused Python and WebAssembly calls. The recipe and archive formats are unchanged.

- RESULT-CHANGES Bands and targets match by name, including explicit digits. Default pandas and R columns match training labels such as `1, 0`, `y1, y0` or `V2, V1` by number. If training columns had no names, these labels on new rows also match by number. Bare arrays and headerless files keep their positions.
- Octave keeps missing cells when adding or updating text metadata.
- A result row selects its own refitted model from the path or bytes of a run’s `.n4a` file. Without a row the winner still answers.
- Saved experiments and workspaces keep every refitted pipeline. Selecting a result row returns its own model or tells you how to refit it. Robustness also opens experiment folders.
- Direct scoring applies each learned cut to its named measurement, including reordered columns and a single target from a saved model.
- Saved models with learned class boundaries accept measurements written as numbers in text.
- Workspace operations check the opened revision. Results keep same-named models from different runs. A pipeline diagram of several recipes shows the winner on the requested dataset.
- Model loading reads the file contents or a saved experiment folder. A list uses the run selected by its scores. Prediction and transformation refuse a second set of sample names.
- With a host predictor, robustness calls the model on calibration rows first and again for each matched recalibration. Calibration and robustness refuse predictions that return sample IDs in a different order.
- Calibration requires one observed class per row. Calibrated predictions keep their units, groups and calibration for scoring. Octave now returns infinite bounds when a group has too few samples under `unbounded`.
- Each recipe gets the full tuning budget on each dataset. An empty `refit` list skips the final fit. Runs save charts only with artifacts.

- JavaScript and Octave preserve mixed target columns and logical values. Named matrices accept bands for each source. JavaScript matrix blocks can supply `columns`.
- JavaScript rejects target rows of different lengths. JavaScript and Octave keep the column names of added targets.
- Robustness and calibration apply the fitted target cuts of a run or its archive. Robustness includes classes seen only during evaluation when it computes specificity.
- Python SHAP and LIME use the same batches of masks and row labels as the built-in explainers. The Octave host starts with `nirs4all.serve_host()`.
- Python and JavaScript read execution profiles from Core. JavaScript initializes WebAssembly at import so `capability_manifest()` stays synchronous.

- Python reads and writes fitted Methods pipelines through Core. Core now chooses the Optuna phases, seeds and active parameters.
- Removed unused Python helpers for fold diagnostics, recipe warnings, workspace imports and Methods contracts. Use `diagnostics` for fold reports.

- Calibration and robustness use dataset selectors. Use `random_state` for draws. Full retraining keeps folds, repetitions and scores by sample. Core returns the same results and explanation options to all four SDKs.

- SHAP and LIME use the same background draw, row checks, feature order and output names as Methods. Predictions and explanations name the fitted model.
- A search accepts `n_jobs: 1` and refuses other values. Give the run its own `n_jobs` to train folds together.
- Rust and the command line use short names such as `run` and `predict`. JavaScript and Octave use snake_case for functions, arguments and fields. See `conformance/api.yaml`.

- JavaScript and Octave keep folds and other settings when renaming a dataset, align added spectra by source and band, and find integer sample IDs stored as text.
Python Core now uses recipes for Methods training, stacking, multimodal prediction and refitting. Use `run_pipeline`, `model.export` and `load_model`.
- Explanations send masks to user models in batches, keeping the name, group, unit and metadata of the explained row.
- Explanations compare contributions with the model's prediction.
- Robustness reads numeric text, keeps model class order and leaves R² undefined for one row. Calibration and robustness exclude training copies and report their count. Runs with different target columns cannot share a winner.
- Explanations keep the names, groups and metadata of masked rows and compare contributions with the model's prediction.
- Classification robustness scores use the rows with a measured label.
- Searches check parameter names before fitting, including ml.js options and the steps of a scikit-learn Pipeline. Python estimators can take extra constructor arguments through `**kwargs`.
Regression calibration accepts measured targets written as numeric text and names the first unreadable row.
Datasets in Octave and JavaScript now support row selection, tags, copies, metadata edits and declarations before training.
Predictions include class labels and their `raw_values`. Each dataset in a batch receives `prediction_names`.
Full retraining reads the supplied folds and refuses a replacement model, including for multimodal runs.
A page checks the experiment index, results and model together. Core saves and reads calibration and robustness records for all languages.
- The `diagnostics` command scores arrays and validation folds in Python, R, Octave and JavaScript.
- Python and JavaScript read workspace `dsl` documents and require nonnegative integer seeds.
  Use `await` with `loadPipelineDefinition` and `portableClassNames`. Display accepts host classes.
- Saving and opening Python experiments no longer requires the DAG-ML Python package.
- Python workspace writes refuse a stale handle. Selecting a model by row works across runs whose targets cannot be ranked together.
- Python expansion and variant descriptions both refuse negative global seeds. A sample cannot hide an invalid mixed choice.
- Python no longer exports the duplicate release topology manifest and facade lists. Use `__all__` for exports and `compat/upstreams.toml` for package names and roles.

Train with a recipe in every language. Search trials now use the mean of the fold scores.
Robustness reports include `sample_ids`, `point_predictions` and `intervals` for the reference and each scenario.

| Removed from Python Core | Use instead | Program commands |
| --- | --- | --- |
| `run`, `Workflow` | `run_pipeline`, `NativePipeline` | `workflow-run` → `pipeline-run` |
| `predict`, `retrain` | `model.predict`, `model.retrain` | `workflow-predict` → `pipeline-predict`, repeat `pipeline-run` to retrain |
| `export`, `load` | `model.export`, `load_model` | `workflow-load` → `pipeline-load`, write with `pipeline-export` |
| `tune`, `TuningResult` | `run_pipeline` with `tuning` in the recipe | `tuning-run` → `pipeline-run` |
| `resume_tuning`, `load_tuning` | `search_checkpoint` with `storage` and `resume` for trials, `load_model` for a saved model | `tuning-load` → `pipeline-load` for the model |
| `calibrate`, `CalibratedWorkflow`, `export_calibrated` | `calibrate_pipeline` with `archive` | `conformal-calibrate` → `conformal-pipeline` |
| `load_calibrated`, `predict_calibrated`, `conformal_metrics` | `predict_intervals` on the file with labelled rows, or `apply_calibration` | `conformal-load`, `conformal-predict`, `conformal-metrics` → `conformal-pipeline` or `conformal-predictions` |
| `robustness` | `pipeline_robustness` or `robustness_report` | `robustness` → `robustness-pipeline` or `robustness-predictions` |

- Python reads and writes fitted Methods pipelines through Core. Core now chooses the Optuna phases, seeds and active parameters.
- Removed unused Python helpers for fold diagnostics, recipe warnings, workspace imports and Methods contracts. Use `diagnostics` for fold reports.

- Calibration and robustness now select rows before prediction, including for transferred models. Octave and JavaScript also accept a function, and JavaScript accepts an object with `predict`.
- Use `n4a-inspect` and `n4a-read` in place of `inspect` and `read-member`, and `results-read` for run directories. Replay verified packages with the loaded replay functions. In Python, use `open_native_package(path).view()` for the package view and `predict_methods_archive_v2_matrix(experiment.model_archive, ...)` for matrix predictions.
- In R and Node.js, `role-apply` returns the class labels stored by a Python classifier.
- Corrected the workspace and transform examples and the options for explaining predictions in Octave.
- Chart steps and chart commands accept a host operator as `renderer`. Core calls it only when drawing the picture.
- Octave and Node.js controllers can split rows, filter them and make training copies. They receive row metadata and the spectral axis.
  Recipes can also name Octave functions and classes, JavaScript functions and models of ml.js.
- Workspace predictions and each target of a multimodal prediction now say which rows were numbered, so calibration can tell them from named samples.
- `best_params` returns NaN and infinities as numbers in Python, R, Octave and JavaScript.
- A search checks the parameter names declared by a host before the first fit, including those in `train_params`.
- The notice about an axis without a unit names only the selected source.
- A run hashes the Methods library once and checks the private copy against the original bytes.
- A search with extra rows computes the parent of unnamed training rows once.
- Robustness reports for an outside model compare row numbers only within the same dataset.

- A name given after a matrix prediction counts as a name in calibration, even when it is `predict:3`.
- An `exclude` on metadata leaves the rows of `score_data` and `calibration_data` intact.

- Model files and workspaces of earlier versions are refused, including native models from 1.10. Train again or predict with the version that wrote the file.
- The shared scenarios now check residual models and grouped topology searches in all five SDKs, and repeated
  cross-validation and aggregation of scans from arrays in Rust.

- **Two float64 targets with another value are two targets for `best`, `top`, `compare`, `score_summary` and `report`.** 99,999,992 beside
  99,999,995 gave a winner, because float32 has all values of the first target. A run now records the type of its target in
  `target_dtype`, and only a target that the user gave in float32 is compared as float32.
- `report` and `score_summary` say in `rank_notice` that a ranking mixes the errors of several datasets, as `best` and `top` do.
- `compare` on results that a workspace gives without arrays says to read them with their arrays. It said that the two rows
  have no common sample.
- **A run needs the rows of the sources that its recipe reads, and no others.** A row that another source lacks stopped the
  fit. An operator of a host that takes its sources apart can name them in `reads_sources`: its model then predicts
  from these sources alone, also after a search, whose sources are those that any of its models reads. `auto_transfer_preproc`
  compares these sources and no others, and a source of series that nothing reads needs no summary: none is computed.
- **`scoring_targets` cuts new measured values into the classes of the training**, for the score of a model that cuts its
  target: `nirs4all_scoring_targets` in R, `scoringTargets` in JavaScript and Octave. A missing or a masked value has no class.
  Every row needs one value for each predicted target, and a list inside a value is refused.
- **The answer of a prediction says which rows it has in `row_identity`**: the identity of their dataset and the names that nobody
  gave. The hosts give it back to a calibration, which then refuses its own rows without names, and takes new rows without
  names for no declared `s0`, `s1`. `rows` of `conformal-predictions` has this member.
- **The rows of a matrix have the names of the metadata column `sample_id`** when a prediction gives no `sample_ids`, as IO
  reads them in a dataset. A model that reads the names received `predict:1`.
- **Two rows of `dataset`, `score_data`, `calibration_data` and `test_data` are the same when they have one place in one dataset, or
  one name that the user gave.** They are refused, and the error says how many there are. The spectra and the targets tell a
  dataset, whatever its names, and `parent` of a record says which rows of which dataset it has. The same spectra with other
  targets are other rows. Rows that nobody named get another number when a new row has it as its name: `dataset:s0`.
- A search goes on with its trials when the recipe writes the default of a parameter of the searched model.
- **Declared sample names `s0`, `s1` are compared as any other name.** Core took them for the numbers of rows without a
  name: a calibration on the training samples kept its intervals `active`, a retrain on corrected targets replaced the
  listed folds, and `score_data` accepted training samples. A model and a calibration now keep the names that nobody gave
  (`numbered_rows`).
- **Python: the steps of a scikit-learn `Pipeline` receive the names of the samples, the groups and the metadata of their
  rows**, as a model alone does: a model with these arguments was fitted and asked without them inside a `Pipeline`. A
  `GridSearchCV` with `cv=GroupKFold(3)` works as a step too.
- **An operator receives only the groups and the metadata that the dataset has**, in every language. Core gave the name of each
  row as its group and in a metadata column `sample_id`. In Python, a column of the user with the names of the rows was then
  taken for this one: a transform inside a `Pipeline` lost it during the fit, without a message.
- **A model with an argument `groups` receives the groups of the dataset also when the splitter reads none**, such as `KFold`. It
  received nothing. The folds are the same, and a `GridSearchCV` with `cv=GroupKFold(3)` works there too. Where scikit-learn
  cannot bring the groups to the model, as in a stack, the fit is refused.
- **Groups, units or metadata that only `score_data`, `calibration_data` or `test_data` have no longer change the training.** Core
  filled them for the training rows, with a group for each row and empty cells, and gave them to `fit`: a model that reads groups
  had an RMSE of 0.980 in place of 0.389. A call to an operator of a host has the columns that all its rows were given.
- Python: a stack or another composition whose model has an optional argument `sample_ids` runs again on rows that nobody named.
  It was refused, because Core gave the numbers of the rows as names. A call to a host now says so in `numbered_rows`.
- Python: a stack of scikit-learn runs on a dataset without groups and metadata when a model in it can read them. With them, it is
  refused before the fit. Both stopped with an error of scikit-learn. A calibration leaves the metadata requests of a fitted
  scikit-learn model as they were.
- **Python: a transform reads the groups and the metadata of the rows that it transforms**, alone, in a `Pipeline`, a
  `ColumnTransformer` or a `FeatureUnion`: it had them during the fit only. A search of scikit-learn gives them to each
  fit inside it. When scikit-learn cannot bring them to an operator that names them, as to the predictions inside a
  `GridSearchCV`, the run is refused with what to write instead: this operator learned or predicted without them.
- **Too little memory stops a run in every language, whatever the type of the error is.** With a `ValueError("out of memory")`
  or the message of PyTorch for the CPU, the run went on without this model and another one could win.
  Only the class of an error or a clear text counts: "cannot allocate samples to three folds" is an error about the rows,
  and the run goes on. R gives its messages in English to Core, because the text in another language was not recognised.
- **`best`, `top`, `score_summary`, `report` and `workspace-best` give one order for the same runs.** `score_summary` put a
  recipe scored on held-out rows before the recipes with folds: it now ranks after them, and `report` gives `rank_notice` and
  `rank_warning` too. Groups with equal scores keep the order of the runs.
- Runs of a workspace that are read without arrays rank only when they have the same rows with the same true values. Two runs that
  miss different rows have the same number of rows, and could rank in the wrong order. The refusal says to read the arrays.
  `best` and `top` failed in Python on every such result.
- Whether two runs compare no longer depends on the order of the runs. A copy of the target in float32, or a regression beside
  two classifications, could hide that two others have different true values or classes.
- **Runs that do not predict the same rows are ranked on their common rows, whatever the reason.** With a target value missing
  for one run alone, `best` compared 23 rows with 24, and another model could win than in `compare`. `best`, `top`, `score_summary`, `report`,
  `workspace-best` and `compare` now have one rule for the rows and for the target, on each partition. A run that shares fewer than half of the rows
  is not ranked, and `rank_warning` names it. Results without their arrays are refused when their numbers of rows differ.
- **`best` compares the target on the partition that ranks.** Another value, or a missing one, in the test rows blocked it.
  The same target read as float32 and as float64 is one target, and a missing value is no other value.
- A record of results with a key twice, or with arrays of other lengths, is refused when it is read. The last value of the key
  chose the winner, and a mask of another length ended in a panic.
- `FittedModel.predict(dataset=record, partition="test")` predicts the rows of one partition.
- **A chart by specimen joins the scans with the method that the dataset declares**, and `by_repetition=True` finds the
  declared column. It used the mean, so a run with the median showed another RMSE.
- A chart of several runs shows the models of all of them: the `result` of a request can be a list. The option `dataset`
  keeps one dataset.
- `score_summary` leaves out the branches without rows in the partition that it is asked for. They had a rank and no score.
- The titles of `top_models` tell two models of one name apart by the name of their branch, and `pipeline_diagram` names
  the metadata column that separates the rows.
- Python: a recipe reads the short names of Methods, such as `n4m.RidgePLS`, as the classes of `n4m.roles`.
- **`auto_transfer_preproc` compares its candidates on each view of a `feature_augmentation` before it.** They were compared
  on all the views side by side, so SNV and MSC mixed the views and another candidate could win.
- **`auto_transfer_preproc` compares its candidates on the sources that reach the models.** A sensor that a later merge
  leaves out had a part in the choice of the steps for the others.
- **A short name of Methods, as `n4m.SNV`, is an operator only where the recipe names one.** The same text in `model_params`,
  `train_params` or `group_by` became `n4m:preprocessing.scatter.snv`, and so did the name of a class of a host.
- `auto_transfer_preproc` reads a dataset with several sources again, as in nirs4all 1.10: it makes one choice for all of
  them, and the chosen steps learn from each source alone. It asked for a `source_id` that a recipe does not have.
- **A model that ends with a `RuntimeError`, as those of PyTorch, no longer stops the other models of a run.** Its error is in
  the warnings, as for a `ValueError`. A lack of memory still stops the run.
- The list of the runs of a workspace has `failed_variants` and `warnings`: a run without one of its models looked complete.
- `workspace-best` has `final_test_score`, the test score of the final model. `test_score` is that of the mean of the folds.
- `workspace-records` gives the name and the metadata of each record.
- A command that reads a workspace of nirs4all 1.10 or before says that this version cannot read it, and writes nothing there.
- **Runs whose target differs have no common best model**: other classes, a cut in one run only, or other true values for the
  same samples of one dataset name. `best` and `compare` refuse and say why, and `top` and `score_summary` list the rows with
  a `rank_notice`. A cut in two classes won against three classes of the dataset without a message, and the notice of other
  true values depended on the order of the rows.
- Python: `print(result)` works for runs without a common best model. It raised the refusal of `best`.
- `compare` accepts two runs whose targets have 0.0 and -0.0, and `score_summary` reads the metric of the rows that its
  filters keep. Both were refused.
- **Two outputs of one model keep their own scores and probabilities**, in a ranking on common rows, in `models` and for test
  rows without a target. The first output gave its score to both, so another model could win, and a residual chart could join them. The field `output` of a
  row names it.
- **`top(score_scope="refit", rank_partition="train")` gives the training rows of the final models.** It gave their test rows
  beside the training score.
- The variants that are not chosen have their predictions for test rows without a target, and the `weights` of their `w_avg`
  rows. Only the chosen one had them.
- `spectral_distribution` in a recipe describes the measured spectra. It counted the copies of an augmentation too.
- `y_chart` takes `highlight_excluded`, which shows the removed targets in their own colour. It was refused.
- A chart before the splitter of a recipe shows no fold. It showed those that the splitter makes later.
- An `exclude` that removes every training row says so with the name of its filter.
- Python: `result.export(path, source=...)` with a mapping that is no row of the result is a `ValueError`. It was a `KeyError`.
- **No common best model among recipes that cut the target into other classes**, as two and three quantiles, on one dataset: `best`
  refuses, as for recipes with other metrics, and a notice says it. It compared their accuracies. `top` lists them all.
- `y_processing` with more classes in `n_bins` than the repeated values of the target leave is refused. A recipe that asked for three
  classes gave a model of two.
- A workspace keeps the trials of `tuning` when all of them or the final fit fail: `trials` of the failed run in `find_runs`.
- Python: a search with Optuna leaves the logging level of Optuna as it was.
- `refit_context` of a row of the cross-validation is null, as in 1.10, and not an empty text.
- **`top(rank_partition="train")` and `"test"` rank the rows of this partition**, and give them, for the averages and for
  the single folds. They gave the rows of the validation with the score of the other partition. A model without a score there
  is left out, as in 1.10.
- **`KeyboardInterrupt` and `SystemExit` raised by an operator reach the caller**, with one worker or several, as a stop of
  the run. They became a `ValueError`, and the workspace kept a failed run. The error of a step has the exception of its
  operator as `__cause__`.
- Python: `Workspace.session(run_id).predict(X)` reads a matrix without names. An operator that cannot be imported because of
  a missing package of its own gives this error. It was refused as an unknown operator.
- Python: `top(group_by=None)` and `rank_metric=""` are the default ranking.
- The title of a chart of spectra in a recipe names the steps before it, such as `spectra after snv`, without the augmentations: they leave
  the measured spectra as they are.
- **`predict` accepts one matrix with the columns of all the sources of a model side by side**, in the order of its
  sources. Core cuts it when the matrix has no source name and has exactly the columns of the training.
- **Every variant has the training and test rows of its folds**, with their scores, as `train_score` and `test_score`. Only
  the chosen one had them. They are information: no selection reads them.
- **A run with many variants takes much less memory**: 0.4 GB in place of 1.2 GB for 20 variants of 5 folds on 500 rows,
  1.4 GB in place of 10 GB for 200. The variants share the rows that they read, and Python gets the memory of the
  finished run back.
- The final model shows the values of its own fit in `params` when `refit_params` changes them.
- `retrain` takes `random_state`, the seed of the new run. A transfer draws nothing and refuses it.
- A name of n4m in a recipe, as `n4m.SNV` or `n4m.GroupSparsePLS`, stands for its method in every language: one table of Core
  has the names. An unknown name is refused with the form `n4m:<method id>`.
- A trial that its model ends with `optuna.TrialPruned` counts as pruned. It stopped the run.
- **`storage`, `study_name` and `resume` of `finetune_params`** keep the trials of the search of each fold and of the final
  model in a folder, for every engine, as those of `tuning` do. Optuna databases are refused.
- A search with the `study_name` of a study that exists and without `resume` is refused, for `tuning` too. It deleted the
  trials of the study. `resume` of a study that does not exist starts it, with a notice. In a call with several
  recipes or datasets, each pair has its own trials.
- `verbose` of `train_params` and `finetune_params` reaches a network again. The other models have no such option.
- The predictions of a host operator with the capability `labelled_rows` receive the groups and the metadata of their
  rows. In Python it is a model whose `predict` has an argument `groups` or `metadata`, one mapping for each row.
- Python: a dictionary in the parameters of an object keeps its written order. A recipe sorts the keys of an object, so the
  blocks of a fusion of sources reached its model in the order of their names.
- **The RMSECV of a report on several targets counts all their values together**, as in 1.10: `cv_score` was the mean of
  the RMSECV of each target, 3.56 in place of 4.79 in one example. The rank of the models still uses the mean over the
  targets, `cv_best_score`.
- The test and ensemble scores of a report are those of the same output as its RMSECV, in any order of the rows.
- The probabilities of a prediction follow the names of its samples: a test row could lose its probabilities and their
  scores when a model gave the samples in another order.
- New command `workspace-searches`: the parameter searches of the runs, with the best parameters and the trials.
- `filter_predictions(task_type=...)` keeps the rows of a task: `regression`, `classification`, `binary` or `multiclass`.
- `recipe-check` warns about a name in `_mutex_`, `_requires_` or `_exclude_` that no choice has. It no longer says that
  a choice with `pick` cannot run.
- A command answers to `--help`, and makes the folder of the file `--output`.
- A workspace also opens by the path of its file `catalog.sqlite`.
- **A resampler whose grid lies wholly outside the axis of the spectra is refused**, with both ranges. It gave spectra of
  zeros, for example for a grid in cm-1 on spectra in nm. Give the unit of the grid in `axis_unit`.
- An augmenter that reads the wavelengths takes them in any order, as in nirs4all 1.10, and gives the copies of the ordered
  spectra. It took a rising or a falling order only.
- `predict_rows`, and `FittedModel.predict` in Python, read the `.n4a` files of `engine="native"` of the Python package
  1.10 too.
- The library of Methods is hashed once for each process and file.
- A complete retraining with declared folds compares the names of the samples first, then the groups, then the origins.
  Two samples that changed places kept the folds of each other when the groups had the same places.
- **The rows of a calibration and of a robustness report are those that you ask for.** `partition` takes a name, several
  names or `{"partition": ..., "samples": ...}`, and refuses other keys. The name of a row selects this row alone: it also
  selected the scans of a sample with the same name.
- `balance: y` puts a numeric target that is exactly on a cut in the interval below it, as release 1.10 of `nirs4all` did.
  It was in the interval above, so the groups and their copies were others.
- `min_samples` of a branch by metadata counts the rows that an `exclude` on the metadata leaves. A group that became
  too small stopped the run; its rows now take no part, with a warning.
- A run in a folder of the first versions, with `store.duckdb` or `runs/<run>/<pipeline>/manifest.yaml`, stops and leaves
  the folder as it was, as in a folder with `store.sqlite`.
- A folder without a workspace is refused with `holds no workspace`. In Python, `open_workspace` raises
  `FileNotFoundError`.
- The rows of a residual model have the name that the user gave it. They had the identifier of a node.
- Python: a splitter of your own with `split(X, y=None)` alone runs in a recipe, without `get_n_splits` and `groups`.
- **`target_partition` of a transfer method refuses a partition that holds samples of the run**, also when the scans have
  other row names: the `repetition` or the `sample_id` of the dataset names the samples. The model had read scans of its
  test samples. A sample of the run can have the name `other:0`, which is a row of the reference `other` there.
- Python: what `calibrate`, `robustness` and the other commands refuse is a `ValueError` too, as the refusals of a run. It
  was only a `RuntimeError`.
- The scenario `spectral_scale` refuses a severity of -1 or less, which made each spectrum zero or upside down.
- Python: a transformer with a sparse result of more than 2^27 numbers is refused with its shape and its size in bytes.
  Writing its zeros could fill the memory and stop the process.
- A transfer method without its reference says to give `target_source` or `target_partition` in `fit_inputs`.
- A model asked with the row of one fold of several (`fold0`) is refused, in the four languages: a run keeps no model of
  a single fold, and the final model answered in its place. The rows `final`, `avg` and `w_avg`, and the row of the only
  fold, give the final model, as before.
- `by_repetition=True` groups the rows by the `repetition` that the dataset declares, also after a reopening. It
  was refused.
- **Seeded searches with `engine: optuna` and the pruner `hyperband` give the same trials each time.** The study had a
  random name, which decides the bracket of each trial.
- A search accepts the type `sorted_tuple`, a `grid` on whole numbers or with a `step`, a phase with a `grid`, and a
  dictionary of parameters that is `None` in the model.
- `pick` in `auto_transfer_preproc` evaluates its steps side by side, on the spectra of the dataset. They were applied
  one after the other.
- `compare_preprocessings` gives in `components` the number of components that each comparison used.
- A branch can have the name `metadata`, `params` or `name`, a splitter of Methods a short name (`splitters.spxy`), and a
  `Selector` the identifier of its method.
- The charts `observed_predicted` and `residuals` show the test rows of the refitted models with `scope="refit"`.
- A `y_chart` after `y_processing` shows the targets that the model learns, as in nirs4all 1.10. It showed the raw ones.
  A `spectral_distribution` in a recipe has a panel for each fold: its validation rows were among the training rows.
- The summary of a series names the unit of its duration (`duration:s`). A model that learned seconds read milliseconds, or
  a number of observations, without a word: such rows are refused now. New rows of which none has a series are predicted
  by a model that accepts missing sources, and `include_presence` works with `zero_with_indicator`.
- A stored calibration has a `fingerprint` of its content, and one that was changed by hand is refused, also when only the names of its groups
  moved. `sample_ids` gives the calibration rows in the order of the data, each name once.
- An export makes the folder of its file when it is missing, as in nirs4all 1.10. It failed after the training.
- Python: `result.searches` lists the searches of every recipe of the run, with their `run_id`. It had those of the best recipe only.
  `sample_ids` of a prediction can be numbers: they are read as texts, as in the training.
- **Each step of a scikit-learn `Pipeline` that learns gets the weights of the independent units.** Only the last
  one did, or none: the mean of a `StandardScaler` counted a unit of three scans three times. A step that takes no
  weights is refused by its name, unless all units have the same number of rows.
- An operator of a host gets the names of the groups (`group_names` beside the numbers in `groups`), and the metadata of
  its rows, one mapping for each row, when its `fit` has the argument `metadata`.
- The answer of a prediction has `cut_points` when the training cut its target into classes.
- A second calibration of a `.n4a` file replaces the first one.
- A search of Python sets an attribute of an object without `set_params`, and a recipe can have NaN and infinite
  parameters.
- **The repeated scans that a dataset declares are one unit of a calibration**, in the four languages: `repetition` is the
  default `unit` of `calibrate` and of the `calibration` of `robustness`. Only Python had this rule. The
  `independent_unit_ids` of the dataset come first. When the dataset holds all the training rows, Core also knows the
  units that trained the model. Commands `conformal-pipeline` and `robustness-pipeline`: `repetition` beside `dataset`.
- The rows that validate a single candidate chose nothing: a calibration with the `.n4a` file of the model now accepts
  them, as one with the run did.
- **One rule says whether a model has seen the rows of a calibration**, for a run and for its `.n4a` file. The number of
  a row without a name says nothing outside its dataset. A file trained on named rows answered `none` for its own
  training rows given without names, and a file trained on rows without names answered `invalidated` for new ones: both
  are `not checked` now. A calibration keeps the content identity of its dataset (`dataset`) when its rows have no
  names, so new rows without names are no longer refused as rows that calibrated.
- `partition` of `calibrate_pipeline` and `pipeline_robustness` can be `{"samples": names}`, the names of the rows to
  use: Core then sees the whole dataset and compares it. `same_names`, which only Python gave, is removed.
- A calibration refuses a sample, a unit or a group whose name has a space before or after it, when it is made and when
  it is applied: `"c1 "` passed as a new sample beside the calibration sample `c1`.
- `explain` refuses an option that its method does not read: `n_permutations` is for `permutation` (and `auto`),
  `n_coalitions` for `kernel` and `lime`. It refuses an empty `group_ranges`, and a `seed` of 2^53 or more, which
  JavaScript and R cannot write.
- `RunResult.searches` and `tuning_best_params` give copies: a change of the answer changed the result itself.
- A calibration pairs targets without names, `y0` and `y1`, by their place with those of a file.
- **The JavaScript and MATLAB/Octave packages are thin forms of Core.** They have the functions of Python and
  R under the same names. They give the data to Core, and run your own models. In JavaScript the recipe now
  comes first, `run(recipe, data, options)`, columns and targets count from 0, and settings such as the
  program of Core come from environment variables only. A function that left has its new form here. "Node.js"
  marks a form that a page does not have.

| Before | Now |
| --- | --- |
| `runPipeline`, `runPipelines`, `runBrowserPipeline`, `runStagedSelectionPipeline`, `Workflow`, `PipelineRuns` | `run`: one recipe or several, on one dataset or several. On a page, call `useWasm()` once |
| `runPortablePipeline`, `runBrowserPortablePipeline` | `command('portable-pipeline-run', ...)` |
| `NativePipeline`, `BrowserNativePipeline`, `FittedModel` and their methods | the result of `run` or `loadModel`, for `predict`, `retrain`, `export`, `transform`, `explain` |
| `NativeMultimodal`, `MultimodalPredictor`, `PublicDataset` | `runMultimodal`, then the functions of every model; `dataset`. A file that `MultimodalPredictor` wrote opens in Python |
| `load`, `loadWorkflow`, `loadBrowserPipeline`, `n4aRead` | `loadModel`; `command('n4a-read', ...)` for the members of a file |
| `exportWorkflow`, `exportBundle`, `n4aWrite`, `writeNativePredictorPackage`, `writeNativeRefitPackage` | `export`; `command('n4a-write', ...)`. The two package writers stay in Rust and Python |
| `n4aInspect`, `n4aProduce`, `n4aPredict`, `n4aRetrain` of Octave | `inspectN4a`; `command('n4a-produce', ...)`, `command('n4a-predict', ...)` and `command('n4a-retrain', ...)` for the files that `n4a-produce` writes; `predict` and `retrain` for those of `export` |
| `predictBrowserPipeline`, `predictMultimodalArchive` | `predict` |
| `transfer`, `pipelineTransform`, `pipelineExplain` | `retrain` with `mode: 'transfer'`, `transform`, `explain` |
| `pipelineResults`, `pipelineModel`, `pipelineSave` | `results`, `model`, `saveExperiment` (Node.js) |
| `resultView`, `resultCompare`, `resultPredictions` of Octave | `openExperiment`, `results(run, 'compare')`, `results(run, 'query')` |
| `calibratePipeline`, `calibrateNativePackage`, `CalibratedWorkflow`, `predictIntervals` | `calibrate`, `predictCalibrated` |
| `loadCalibrated`, `exportCalibrated` | `command('conformal-load', ...)`; `command('conformal-calibrate', ...)`, which writes the file (Node.js) |
| `pipelineRobustness` | `robustness` |
| `tune`, `resumeTuning`, `loadTuning`, `exportTuning`, `NativeTuningResult` | `run` with `tuning` or `finetune_params`; `command('tuning-run', ...)`, `command('tuning-load', ...)` (Node.js) |
| `tuneBrowser`, `loadBrowserTuning`, `BrowserTuningResult` | `run` with `tuning` or `finetune_params`, and `progressCallback` for the finished trials. A page saves no search |
| `generate`, `recipeKeywords` | `generateVariants`, `getKeywordRegistry` |
| `loadPipelineDefinition`, `portableClassNames`, `portableOperatorClasses` of Octave | `expandRecipe`, which reads every recipe. JavaScript keeps the first two |
| `nativeWorkspace`, `Workspace`, `openWorkspaceExperiment`, `nativeWorkspaceCapabilities` | `workspace(folder, 'query', ...)`, `openWorkspace`, `command('workspace-capabilities')` (Node.js) |
| `openWorkspace` of JavaScript with the bytes of a snapshot, `WorkspaceSnapshot` | `importWorkspace` (Node.js). On a page, `openExperiment` reads one experiment: Core has no reader of a whole snapshot in WebAssembly |
| `WorkspaceSession` | `session`, `loadSession` (Node.js) |
| `runNumericalProcedure`, `runBrowserNumericalProcedure` | `command('numerical-procedure-run', ...)` |
| `runProcedureCharts` | `command('procedure-charts-run', ...)`, or `chart` for a drawing |
| `replayProcedureCharts`, `reproduceProcedureChartResults`, `sealProcedureChartResults`, `openProcedureChartResults`, `validateProcedureChartRecord` | none in JavaScript: Rust has them, and no command of Core |
| `roleOperation`, `N4mRolePipeline`, `n4mRoleCapabilities` and the `N4M_` constants | `command('role-fit', ...)`, `command('role-apply', ...)` (Node.js), or `RolePipeline` of `@nirs4all/methods` |
| `createN4mModelController`, `createRandomForestController` | `nirs4all/methods/n4m-controller`; `createMlJsEstimator` of `nirs4all/classic-ml` |
| `localImplementationRegistry` | `LocalImplementationRegistry` of `dag-ml-wasm`, or `dagml.LocalImplementationRegistry` in Octave |
| `executionProfiles`, `runtimeSurfaces`, `capabilityManifest` | `capabilityManifest` in JavaScript. Octave has none: nothing read it |
| `upstreams`, `requireUpstream`, `upstream`, `importUpstream`, `loadPortableStack`, `formats`, `io`, `datasets`, `methods`, `dagMl`, `dagMlData` and their `load` functions | `upstreams` and `loadDagMlWasm`, `loadDagMlDataWasm`, `loadDataIoWasm`, `loadDatasetsWasm`, `loadMethodsWasm` in JavaScript, or an `import` of the package. Octave has none: `+dagml` and `+n4m` are packages of their own |
| the other functions of `+nirs4all`, as `nativeCli`, `workflowCli`, `matrixJSON` | none: they were parts of the functions above |

- The command `pipeline-columns` gives the number of columns that each step of a recipe receives and gives, without a
  fit, from a dataset or from the numbers of columns alone. Each number is exact, the largest possible one, or unknown.
  Methods answers for its methods, and a host for its operators with `columns` in the answer to `describe`. The
  function is `pipeline_columns` in Python, `pipelineColumns` in JavaScript and Octave, and a controller of these
  languages declares `columns`. An exact number is a promise for every fit, and what a host declares is passed as it
  is. `SklearnHost` promises it for a short list of classes, as `PCA`; `KernelPCA`, `Nystroem`, `TruncatedSVD` and
  `SelectKBest` give at most their number, and `FastICA` is unknown. From numbers of columns alone, the targets, the
  classes and the rows are unknown, and nothing is refused for them. No table is made: 200,000 columns take no memory.
- A recipe whose pipelines all ask for more than their columns can give, such as 50 components of 20 columns, is
  refused before the first fit. The text names the step, the number asked and the columns that it receives. When one
  pipeline of a comparison can be fitted, the run goes on without the others, as before.
- Charts of a run whose recipe has `steps`, or of `run_multimodal`, work when some targets are missing. They show the
  measured values only. They were refused: "dense result projection cannot represent masked targets".
- A workspace gives the scores of a stack with a single split. They were refused: "primary metric must cover the same
  folds in every partition".
- `load_browser_tuning` and `BrowserTuningResult` leave Python with the file that they read: `tuneBrowser` of
  JavaScript wrote it.
- `merge: all` after branches that hold only a model gives the next step the columns of each branch, then the
  predictions, as nirs4all 1.10.0 does. The columns came once, or three times with a step between the
  merge and the model. These recipes give other numbers.
- Python: `finetune_params` searches a model that a recipe names by its class when only `get_params` names its
  parameters, as `xgboost.XGBRegressor`. It was refused: "no model of the recipe has this parameter".
- A recipe names the usual folds by a word: `{"split": "kfold", "params": {"n_splits": 5}}`. The words are
  `kfold`, `stratified_kfold`, `group_kfold`, `leave_one_out`, `leave_one_group_out` and `shuffle_split`. They need
  no library and work in every language. See `docs/datasets_and_folds.md`.
- The command `dataset-read` gives the dataset of a run from a file, a folder, a configuration, or the
  arrays of a host with what it says about their rows. `dataset`, `run` and `predict` of JavaScript and Octave
  use it: they read files too (Node.js), take the rows of each partition, and join the rows without a group
  in one block with a warning, where they refused them before. On a page, the same command takes arrays.
  It reads the numbers and texts of `.npy`, `.npz` and `.mat` files in every language, and the shared scenario
  `dataset.arrays` compares the languages on them.
- `dataset-read` reads one table with names, a target and spectra from its `target` alone: a column of texts is
  metadata, with a warning. `metadata` beside `target`, or `metadata_columns` of a configuration, names the
  columns that are no spectra. The shared scenario `dataset.one_table` shows it, with the new route `dataset`.
- `pipeline-run` takes `--trials stderr`, which writes the finished trials of a search after each new one, and
  `--stop FILE`, which stops the run when this file exists. JavaScript and Octave have the function `progress`
  for the finished tasks, also on a page, and `progressCallback` (`progress_callback` in Octave) of `tuning` for the
  trials, whose `false` stops the search. MATLAB has none of them.
- The end to end scripts `consume_repository_descriptor.py` and `run_multimodal_roundtrip.py` no longer
  run R: the scenarios `portable.*` compare R with the other languages.
- The execution profiles name the functions of the R SDK 0.12, which calls the command line for
  everything. `generate_capability_profiles.py` no longer writes a file in `nirs4all-r`, and its options
  `--r-root`, `--no-r` and `--require-r` are gone.
- `recipe-read` of the command line shows a recipe file in JSON or YAML as JSON. The R SDK reads YAML
  recipes with it.
- New rows after the fitted steps of a model, up to the model or after one step, with the names and the
  wavelengths of the columns, for each branch, source and model of a stack: `transform` in Python,
  `transform` in JavaScript and Octave, and the command `pipeline-transform`. The request `steps` of
  `results-read` describes the steps, and `fitted_step` of Python gives the fitted object of a step that
  Python runs.
- `explain` warns when the hidden columns make spectra that no row looks like, as after SNV or a
  derivative: it gives the range of the predictions there and on the rows. The values are the same.
- The notice of `auto_transfer_preproc` names the chosen steps, also when the choice is no step.
- A warning gives each class that only test rows have, with the number of these rows. A notice counts
  the copies of `sample_augmentation` and of `copy_of`, which train and are not scored.
- Python: `save_recipe` writes the objects of a recipe in words, as a run does, or names the step
  that has no words. `{"model": {"_or_": [...]}}` takes operators that stand for several steps.
- A dataset whose sources measured a sample another number of times has `repetitions`, which says how IO joins the scans:
  `mean`, `median`, `combinations`, `columns` or `rows`. A run, a prediction and a new training take it, in every language.
- New samples after a stack over `repetitions: {join: rows}` get the values of the run: the final model reads the mean
  prediction of each source over the rows of a sample. `predict`, `transform`, the intervals and a model that is
  trained again read each row alone, and gave other numbers. Rows without `independent_unit_ids` are refused there, and
  so is `explain`, which changes one row alone. A model of one source needs no unit.
- `predict` of a file takes a dataset that declares folds: every row is new.
- A method without sample weights, such as a PLS, learns from a dataset with `independent_unit_ids` when every unit
  has the same number of training rows. It was always refused.
- A stack of one model for each source runs when some samples lack a source, with
  `missing_source_policy: zero_with_indicator`. Each model learns from the samples that have its source.
- `exclude`, `tag` and a branch by filter, tag or metadata can follow an augmentation: a copy follows the
  row that it comes from. A mix of two rows, as Mixup makes, is refused there.
- The request `classes` of `results-read` gives the classes of the final model in the order of its
  probabilities. Every language reads them there.
- `group_features` and `group_target` beside `group_by` say what one row for each group is.
- `sample_indices` count the rows of the dataset when a run leaves rows out. They counted the rows that remain.
- `row_numbers` of a run gives the numbers of the rows of its record, when the user left rows out before.
  `sample_indices` count with them. Python sends it for rows of a partition with a name of the user.
- A record can have rows without a group. Those of one partition are one block, and a warning gives their number.
- A model that cannot learn from the few rows of an inner fold says to write `inner_cv`.
- `Resampler` and `SpliceCorrection` run on spectra whose axis has no declared unit: they read the
  positions in the names of the columns, and a notice says that their parameters are in the same
  unit. A method that needs a physical unit, such as `ToATR`, is refused as before.
- `preprocessings` of a row shows what is parallel: `detrend>[passthrough | snv | msc]>scale` for
  the views of `feature_augmentation`, and the same for the sides of a branch. A step that is
  copied for each view comes once, and a step on the target reads `y:scale`.
- An error of Methods on a row names its sample: `row 592 (sample lot3-12)`. For MSC and EMSC it
  also says what makes a flat spectrum, and what to change.
- A search can choose the steps of a scikit-learn `Pipeline`, and the parameters of the chosen
  ones with `when`: `est` as `PLSRegression()` or `Ridge()`, and `est__alpha` for `Ridge` only. A
  parameter whose condition is not met keeps the default of its operator.
- A run of one pipeline with one holdout fold, whose final model learns from the training rows of the
  fold, fits its model once: the model of the fold is the final model. This holds when both fits read
  the same rows, parameters and seed, and `run.final_model_of_fold` of the manifest names the fold and
  the models. A model that uses the seed of its fit has a second fit, as before.
- `score_data` of a request, in Python, JavaScript and MATLAB, is a dataset with the rows that score
  the trials of `tuning`, and `test_data` is one with test rows. IO joins them to the dataset.
- The steps of a host receive wavelengths and wavenumbers in nm. IO converts the units of an axis and
  edits the rows and the target of a dataset record.
- An explanation can use `lime` and `occlusion`, with `lime_kernel_width` and `lime_ridge`, in every
  language. Before, a recipe had the SHAP methods only.
- Each model that a recipe writes has a final model and a test score: models one after the other,
  in the branches of a branch without a merge, or in each source. They are the `other_refits` of a
  run. The variants of a choice have one for the best variant, or for the `top_k` best pipelines.
  `predict` and the file of the run use the model with the best validation score.
- One model for each group trains when a fold has no training row of a group: the other rows give
  the scores, the group has its final model, and a warning gives the number of rows that no fold
  predicts.
- Recipes that do not predict the same training rows are compared on the rows that all of them
  predict, in the choice of a run and in the ranking of several runs. Each score still counts every
  row of its recipe, and a notice gives the number of compared rows. A recipe leaves the comparison
  when fewer than half of the rows of the fullest recipe are common: `rank_warning` names it.
  `rank_score_common` of a result row is the score on the common rows, which gave the order.
- Recipes for several targets with missing values are ranked on these rows too. Each target counts its own
  known values, and the score is the mean of those of the targets, as in a run. `rank_notice` says it. The
  ranking stopped with `a target value is missing`.
- The session of a workspace predicts with the model of `workflow-run`. It stopped with `canonical
  linear pipeline recipe required`.
- A source of series of different lengths is read by `n4m:utilities.ragged_summary`, as the first
  step of a recipe or of the steps of this source. New rows and the model file go through the same
  summary. Another first step is refused with its name.
- `pipeline-model` gives a base model of a stack too. It keeps the complete recipe, predicts as the
  base model does inside the run, and has its own `.n4a` file, which trains the complete recipe again.
- `models` of a result gives the final model of each model name, not only that of the best one.
- `repetition` beside a dataset names the metadata column with the sample of each row. The training
  rows without a name in it can be scans of one sample: they stay together in each fold, and a
  warning counts them.
- A classifier of several targets gives one list of class names for each target: `class_names` of
  the rows, `classes` of a model, and `class_labels` beside the names in `labels` of a prediction.
  With text classes, it gave numbers without their names.
- `n_features` of a row is the number of columns that its model read, not that of the dataset. It is
  null for a join of models, and for an average of folds that read different numbers of columns.
- A PLS of scikit-learn that is asked for more components than its rows have gives a warning with the
  number found and the fits. Its predictions can be very wrong, and nothing said so.
- Programs that start at the same moment and name the same new workspace all get it. One of them failed.
- The command line has what the other languages need to do what Python does: `pipeline-model` gives
  the final model of a row, `model-file`, `model-predict` and `model-retrain` read the `.n4a` file
  of a run or of one fit, and the request `notes` of `results-read` gives the warnings, the notices
  and the failed recipes. Python reads its notes there too.
- JavaScript also runs on a page, in the WebAssembly engine, with the bytes of a `.n4a` file in
  place of its path. A page refuses `saveExperiment`, `workspace`, `checkpoint`, `nJobs` and the `storage` of a
  search, and says why.
- `tuning`, `finetune_params`, `explain` and `chart` run on a page with the numbers of the other languages. Methods
  draws the trials and computes the explanations in its own WebAssembly module, which must be the one of this
  release. `chart` has the option `format: 'svg'`, which gives the text of the picture, also in Node.js; a page
  draws no PNG. The page also reads the calibration that a `.n4a` file holds.
- With `archive: true`, `calibrate` and `calibratePredictions` of JavaScript answer the bytes of a copy of the `.n4a`
  file of the model with its calibration, also on a page.
- `docs/SDK_API_PARITY.md` has a line for each of these functions. A test refuses a name that a language
  does not export.
- A calibration request can leave out its options: coverage 0.9, `marginal` targets, and `error` for a
  sample that is too small. Every language then has the values of Python.
- A fitted model of one fit predicts a source of any name, and reads every row of a dataset as a new
  row. Only a source named `spectra` worked, and the rows had to be in the partition `predict`.
- **Core reads the outside of a recipe, for every language.** A recipe is a list of steps, or an object with this list
  under `pipeline` or `steps` and, beside it, `name`, `description`, `random_state`, `refit`, `selection`, `tuning` and
  `generation`. `pipeline-run` takes it as it was written, and `name`, `random_state`, `refit`, `selection` and `tuning`
  beside it, in the place of those of the recipe; `tuning` replaces the options that it names. `run_pipelines` of Python has `options` for them.
- `resume` and `study_name` of `tuning` need `storage`, in every language. A `study_name` alone was dropped in Python.
- New rows without names are `predict:1`, `predict:2`, ... in every answer. Python counted from 0.
- `retrain_model(model, data, mode, new_model)` of Python replaces `transfer`.
- With `join: rows`, the warning on a source without rows counts the samples and not their scans, names them, and
  says when every training sample had this source.
- **A full retrain keeps the folds that the recipe lists for the same samples only**: the same dataset, or rows whose
  names or groups are those of the first training at every listed place, training and validation. One new sample, a
  training sample that changed place with a test sample, or other rows without names give folds of their own, with a
  warning: a listed fold holds numbers of rows.
- `aggregate` and `repetition` take rows without a target value: the score of a sample reads its rows with a value.
- **Changed order.** `predict` and `predictCalibrated` of the JavaScript workflow give the rows in the
  order of your query, as every other language. They sorted them by sample name. The field
  `point_predictions` of a calibrated prediction is removed: read `point_prediction.values`.
- A model of the user in Octave or in a JavaScript module gives a warning when its code changed since
  the training, as a Python one. An operator of R is in a package, whose version is recorded.
- `run_pipelines` of Python reads the only source of a dataset without its name, as `run_pipeline`.
- A model in each list of a branch by source, without a merge or with `merge: auto` as the last
  step, is one candidate for each source. The file of the winner reads its source alone: new rows
  need neither the other sources nor a dataset record, and one matrix is enough.
- Each group of a branch by metadata, and each source of a branch by source, has its own choice.
  The choices are combined, and a notice gives the number of variants when it is large.
- Rows with groups, repetitions, origins or independent units need no splitter. One model learns
  from all training rows, and candidates are compared on two folds that alternate over the groups.
- A recipe can have two splitters before its models. The first one chooses the test rows, when the
  dataset has none, and the second one makes the folds of the others. The only fold of a file
  gives the test rows of a recipe without choices. See "Which rows validate" in the
  [contract](docs/native_pipeline_contract.md).
- A model of several blocks, such as MB-PLS, reads one block for each source of the dataset, after
  the steps of this source.
- A model after a branch is copied into each branch, whatever the steps of the branches, also with
  several sources. Before, only transforms of one source could precede it.
- `finetune_params` can be in any model that reads features: in a branch, below a stack or a mean,
  in a branch by metadata, or before another model. Each fit of this model has its own search, on
  its own training rows, also inside the folds of a stack.
- Steps can stand between `merge: predictions` and the final model: a scaler, a projection, several
  models or a residual model read the predictions as features. They learn from predictions of rows
  that the branch models did not see.
- The `train_params` of a residual model and of the final model of a stack are used. Before, the fit
  took the parameters of the model without a word.
- A branch can be empty, `[[], [snv]]`: it gives the features that enter the branches. The model of
  each group of a branch by metadata can follow a step on the target.
- `merge: mean` counts every model of its branches once. A branch can have several models and can
  `exclude` rows that its models do not learn from.
- The reader of results gives every metric of nirs4all 1.10, computed from the stored predictions, and
  ranks and selects with each of them. A metric that needs probabilities is absent without them.
- A run that has recipes with folds and recipes without ranks those with folds first. `rank_notice` says
  why: the scores come from different rows.
- `group_by` joins the groups that share a sample, and a warning counts them. A row of a sample never
  validates a model that learned from another row of it.
- `fit_inputs: {"target_partition": "<name>"}` gives the rows of a partition with a name of the user to a
  transfer method. They are in no fold and in no score.
- A DSL recipe with `fit_inputs: {"target_source": 1}` on a dataset of two sources reads the other source,
  without `source_id`. It was refused, and `nirs4all.run` has no option for `source_id`.
- `models.neural.multibranch_regressor` has one branch for each source of the dataset. It read all of them as one
  block, without a word. `fit_inputs: {"blocks": [...]}` still gives other blocks.
- `variation_scope` of `sample_augmentation` applies to every augmenter, also to one without this parameter, such as
  a linear drift, and to an operator of a host library. The step was refused, even with `sample`.
- An operator of a host library that writes its own `variation_scope` keeps it. The step decided, or its absence: a
  Python `Shift(variation_scope="sample")` made one draw for all the rows.
- A model with a step fitted against a second source (`target_source`) no longer predicts from this source. A dataset
  that held it alone was read as the predictors, without a word. The refusal names the source that the model reads and
  those of the dataset. One source without a name is still accepted. `reference` of the configuration, also in the
  `.n4a` file, is the name of the second source.
- A transform of several blocks, such as OnPLS, that reads each source alone now says to write
  `{"merge": {"sources": "concat"}}` before it.
- A transfer on a file of several sources predicts. It stopped with `facet mismatch`.
- A classifier whose probabilities are not finite in one partition keeps none, with a warning.
- A merge of sources can stack them: a host operator reads an array of sources x columns.
- A regressor on the numbers of classes says in a notice what its scores are.
- `pipeline-export` writes `.n4a`, or the JSON record in a `.json` file. A name without a suffix gets
  `.n4a`, and `.pkl`, `.joblib`, `.onnx` and `.n4a.py` are refused. The command `pipeline-archive` is
  removed. The MATLAB and JavaScript `export` give the written path.
- `NativePipeline.classes` has the classes of a trained or loaded model, names or numbers.
- A member of an `Enum` is written by its name in a recipe, so a search tries it.
- `allow_training_rows_in_artifact` beside a model that does not read it is refused.
- A recipe can name operators of several languages, as `python:sklearn.linear_model.Ridge` and
  `r:mixOmics::pls`, whatever the language that starts the run. Core starts the program that
  `NIRS4ALL_HOST_PYTHON`, `NIRS4ALL_HOST_R`, `NIRS4ALL_HOST_OCTAVE` or `NIRS4ALL_HOST_JAVASCRIPT`
  names, or the `HostProgram` of the call in Rust and Python, and sends it binary frames. A
  language without a program is refused before any fit. The fitted models go in the `.n4a`, and
  `manifest.run.operators` of the results names the library, the program and the versions of each
  step. See "Operators of several languages in one recipe" in `docs/host_programs.md`.
- A chart step can stand after any step. It shows the rows and columns that the next step receives in
  the final fit, with one panel for each source and each open branch, and the winner of a choice before
  it. `include_excluded` and `highlight_excluded` show the rows that `exclude` removed. The record of
  a run has the pictures in `charts`. They never change a fit, a fold or a score.
- `charts::compare_preprocessings` in Rust and `compare_preprocessings` in Python compare datasets
  before and after some preprocessings: explained variance, CKA, trustworthiness, Procrustes and
  Grassmann measures of Methods, and the distances between the datasets. The charts
  `preprocessing_planes`, `preprocessing_measures` and `dataset_distances` draw the answer.
- New charts: `spectral_distribution`, `exclusion_chart`, `candlestick`, `branch_summary` and
  `pipeline_diagram`, and the steps `augment_chart` and `augment_details_chart`. The manifest of a run
  has the rows and columns that leave each step in the final fit, in `run.shapes`.
- A chart with `scope: cv` leaves out the folds inside a fold, which only prepare the inputs of a
  stack. It joined their scores with those of the outer folds.
- New commands: `dataset-diff` lists the places where two dataset files are read differently, and
  `robustness-report` writes a robustness report as a page in Markdown or HTML. `workspace-predictions`
  takes `--min-score` and `--max-score`. Python: `robustness_rows` gives the rows of a report.
- A fitted state stays bytes from the controller to the archive. The record of a run has version 2:
  its field `states` has each state once, in base64, where the outcome and the package repeated it
  as lists of numbers. Rust and Python keep the bytes beside the JSON (`run_states::beside`, the
  parameter `states` of the native functions of Python), and a `.n4a` file has them only as binary
  members. Runs, exports, saves and predictions with a large model take a fraction of the time, of
  the memory and of the disk. See "The fitted states of a
  record" in `docs/native_pipeline_contract.md`.
- A stack can read new rows with the models of the folds: `"test_aggregation"` in its merge is
  `mean`, `weighted_mean` or `best_fold`. The `.n4a` file holds these models, predicts with them,
  and names the fold of each one in its inventory. See "Stacks and final models" in
  `docs/native_pipeline_contract.md`.
- A fitted model records the code of the operators that are in no library, such as a class of your
  script. When this code changed since the training, a prediction gives a warning that names the
  operator. Before, only another major version of a library gave one.
- `copy.deepcopy` of the results of a run works in Python after they were read. It stopped with
  "cannot pickle 'builtins.ResultsReader' object".
- The refusal of a step that gives a value that is not finite names the operator and the step.
- A dataset record can have rows that are copies of other rows, named in `copy_of`. A recipe of the
  DSL trains with them where their row trains, in the folds and in the final model, and no fold,
  score, filter or splitter reads them. See "Copies of training rows" in the
  [contract](docs/native_pipeline_contract.md).
- The features can have missing values, as `null` or NaN. Host operators receive NaN. A method of
  Methods that does not take them is refused, with its name, its source and the number of cells.
  `"na_policy": "replace"` beside a step fills them with `fill_value`. See "Missing values in the
  features" in the [contract](docs/native_pipeline_contract.md).
- The scikit-learn host gives the target to a transformer whatever name its `fit` has for it, the
  names of the samples to a `fit` or a `predict` with the argument `sample_ids`, and the groups to
  a `fit` with the argument `groups` or a search that keeps them together in its own folds, such as
  `GridSearchCV(cv=GroupKFold(3))`. Probabilities
  computed in single precision are kept: their sum misses one by a rounding.
- A model is explained on rows with missing values: a missing cell moves as the others do and
  reaches the model as missing. Only the baseline `background` takes them.
- `force_layout: 2d` beside a network is an option of its host, which then gives the rows as a
  table. Every other operator receives a table without it.
- `balance` accepts a transformer as its augmenter. A method that reads the target does not mix it.
- The numbers of a fold file count every row of the dataset, not the training rows. Up to one row in
  ten that the dataset does not have is left out with a warning; more are refused.
- A classifier runs when its training rows have one class, and a warning says so.
- A model now learns from what `fit_transform` gives for the training rows, when the
  `fit_transform` of a transformer of the host differs from `fit` and `transform`. This is the
  case of `TargetEncoder`, whose training values come from folds of its own. Before, the model
  learned from values that had seen the target of their own row. The rows to validate, to test
  and to predict still go through `transform`. In the host protocol, the answer of `fit` can
  hold these rows.
- A stack or another predictor of scikit-learn with a `transform` is a model when it stands bare
  in a recipe. A parameter whose default is infinite no longer stops the run.
- An object of the host without `get_params`, whose attribute is not its argument, as
  `self.alpha = 2 * alpha`, is kept whole. Before, its copy received the attribute as the argument.
- A model of the host whose `fit` or `predict` names `sample_ids` or `groups` receives those of
  its rows, and a search of scikit-learn whose `cv` reads groups receives them too.
- A warning gives the number of samples or groups that have rows on the two sides of the inner
  folds of an operator, such as `StackingRegressor(cv=5)`. Another one counts the groups that
  have rows in the training part and in the test part.
- When an operator of one recipe fails in the cross-validation of a call with several recipes or
  datasets, the others go on. The answer lists the failed ones in `failed`, and `warnings` says
  so. In Python, see `failed_recipes` of `RunResult`. The call fails when no recipe worked. The
  run IDs now have the number of the pair in the call.
- A ranking by sample uses the method that the run declares in `aggregate`, or the mean. Before,
  it always used the mean.
- A ranking of recipes that were validated on different numbers of rows has a `rank_notice`.
- Each row of a result has `params`, the parameters of its model, and `best_params`, those that
  the search of its fold, or of the final model, chose.
- `independent_unit_ids` of a dataset now counts each unit once, in every kind of recipe. The
  n rows of a unit weigh 1/n in the fits, and the scores, the selection and the search take
  the mean prediction of each unit. Before, a unit with seven rows counted seven times without
  a word. A step that learns from the rows and takes no weights is refused by its name, with
  what to do instead: see "Independent units" in `docs/native_pipeline_contract.md`.
- New rows are read by their wavelengths or names, and no longer by the place of their columns.
  Predictions, explanations, calibrations, robustness reports and transfers accept bands in
  another order. They leave out the bands that the training does not have, with a warning, and
  refuse a band that is absent, by its name. Before, some of them refused another order and others
  read the wrong bands without a word. A matrix has no names: it is read by position, with a
  warning when the model knows its bands. `training_columns` in Python, or the command
  `training-columns`, gives the columns that a model reads. The robustness report and the
  intervals of a dataset have a list `warnings`.
- A dataset record can keep rows for the validation, with the partition `val`. Without a splitter
  they are one holdout, which the final model does not learn from. A splitter in the recipe wins
  over them and over the folds of the dataset, which was refused, and a warning gives the number of
  rows and of folds that are not used. Each recipe of a run is read apart. See "Which rows
  validate" in the [contract](docs/native_pipeline_contract.md).
- `pipeline-trained-on`, `trained_on` in Rust and `NativePipeline.trained_on` in Python say whether
  a dataset is the one that trained a model, also for a model read from its file.
  `recipe_makes_folds` leaves.
- `exclude` with a filter that reads only the metadata removes its rows before the folds, from
  the validation too, and a warning counts them. The test rows stay. A filter that reads the
  spectra or the target still removes training rows in each fold only.
- `kbins_discretizer` in `y_processing` learns its points once, from the training rows of the
  run, before the folds. The bins then have one meaning in every fold, and a notice gives the
  points. A host transformer with the capability `discretizer` does the same.
- `"refit_params": {"warm_start": true, "warm_start_fold": "fold1"}` starts the final model from
  the weights of this fold. The operator of a host needs the capability `warm_start`; another
  model is refused before any fit.
- A list parameter, such as `target_wavelengths` of the resampler, can have one list for each
  source.
- `tag` takes a list of filters, or a name for each one. A tag that no branch reads stores no
  state, so a filter that cannot be stored can tag.
- `trials` of `run_pipeline` and `run_pipelines` receives the finished trials of `tuning` after
  each new one, and an error that it raises stops the search. In Rust it is
  `RunWatcher::on_trial`.
- A file of folds can be written in YAML.
- `aggregate` takes a dataset where some rows name no sample: each of them is one sample in the
  scores, and a warning counts them. It is still refused when no row names one.
- A stored model is checked and opened once, and then predicts any number of batches.
  `predict_pipeline`, `explain_pipeline`, the robustness modes and the calibration of a
  model use this one path, so an explanation no longer opens the model for each batch. The
  numbers are the same. The answer of `predict_pipeline` and `pipeline-predict` holds
  `phase`, `run_id`, `source_training_outcome`, `outputs`, `lineage`, `warnings` and, when
  the model has them, the intervals, probabilities and class names. It is no longer a signed
  record, so it has no identities, counts and fingerprint of its rows, and
  `calibrate_workflow_replay_json` refuses it. `conformal_pipeline`,
  or `calibrate_pipeline` in Python, calibrates a pipeline. The prediction of a saved
  experiment is still signed.
- `NativePipeline.predict` gives a NumPy matrix to Core as it is, without JSON text. In Rust,
  `predict_pipeline_matrix` takes a matrix that is already in memory.
- A recipe reads images, series of one length and tables with words. An operator of the host
  gets each one in its form, as the first step of its source, or as a model with the capability
  `reads_sources`, which takes all the sources apart. `HostRows.sources` gives their columns,
  shapes and words. The steps of Methods refuse them by name.
- A sample can lack a source when the recipe says what this gives:
  `missing_source_policy: zero_with_indicator` in the merge of the sources or in a branch by
  source. A step learns from the samples that have its source. A missing row then gives zeros,
  and one column for each source tells the model which rows are real. A warning counts them.
  Without the setting, the refusal names the source and the samples.
- A `.n4a` file with its training record reads this record as the training did: without the rows
  that the recipe left out, with the task that the models decided, and with the classes that
  `range_discretizer` cut. Such a file was refused. A transfer of a recipe with a branch by
  metadata runs too.
- `retrain_model`, `predict_model` and `ModelFile` in Rust, `load_model`, `retrain_model` and
  `FittedModel` in Python: say what a `.n4a` file holds, fit the last model again on other data
  with the steps of a run, and predict. `new_model` can be an operator alone. The number of
  each class stands beside the probabilities in `class_labels` when the classes are numbers.
- `RunResult.export_model` in Python writes the fitted model of the host language alone, with
  joblib, and refuses a model of Methods, which `export` writes.
- The results answer `models`, each model name with its best scores, and `validate`. `best`
  and `top` over several datasets say that their errors have no common scale, and
  `group_by: ["dataset"]` ranks inside each one. A mean of models has the name of its models,
  as `mean of Ridge, PLSRegression`.
- `results_path` beside a recipe names a folder that gets the scores, the predictions and the
  model of each run.
- `validation_split` and `patience` of a network use training rows that DAG-ML draws: with the
  seed of the fit, by class for a classifier, and with the rows of one sample or group on the
  same side. The host receives them with the fit, as `watch`.
- `calibrate` and `robustness` compare the numbers of rows without names in one dataset only. On another dataset whose
  rows have no names, R, Octave, JavaScript and Rust said that every calibration row trained the model. The overlap is now
  "not checked", and names of the user are still compared. `same_names` says that the rows are those of the training.
- A file that keeps the rows of its training, as `n4a-retrain` writes it, says why `predict` does not open it: the
  message names `n4a-predict` and `embed_training_record`.
- Python: an object inside the parameters of an operator, written as `{"class": ..., "params": ...}`, refuses another
  key beside them. It had no effect.
- The notice of the seeds is one sentence, and the only one: a draw of the recipe without a seed has no notice of its
  own any more. `random_state.fits` has the seeds of the steps and of the operators of a host.
- An operator that a recipe writes alone in a list of steps has the step of its role:
  `split` for a splitter, `model` for a regressor or a classifier, also when it can
  transform. This holds for the methods of Methods and for the operators of a host.
- `charts: true` beside a recipe writes its chart steps in the results
  (`manifest.run.charts`), for the host to draw. The other runs leave them out. The second
  dataset of one name has another name in the results: `corn_2`.
- `tuning` takes the names that a user writes, as `ridge__alpha`, and its results and the
  workspace keep them. `score_sample_ids` names the training rows that score the trials and
  that no model learns from. A `conformal_...` metric chooses the parameters by the width or the
  coverage of the intervals, with `calibration_data`, from which no model learns. The width needs no
  `score_data`. Notices and warnings say which rows chose the parameters, that they cannot calibrate the final
  intervals, and that a metric of the coverage ranks the draw of the score rows.
- `n_units` of the request `compare` is the count of DAG-ML: rows joined by a group, a repeated sample or a
  unit are one, also through other rows. A row with a group did not look at its repeated sample.
- `recipe-variants` lists the variants of a recipe without a run, with what each one changes from the
  first one in words. `recipe-expand` gives these words with `changes: true`.
- `results-read` has two more questions: `compare` scores pairs of rows on the samples that both
  predict, and `summary` gives the mean and the spread of the scores of each branch. `weights` of a
  `w_avg` row gives the part of each fold.
- `search_checkpoint` also takes the folder and the name of a study:
  `{"storage": ..., "study_name": ..., "resume": true}`.
- `explain_pipeline`, the command `pipeline-explain` and `NativePipeline.explain` in Python,
  Octave and Node.js give the SHAP values of the predictions of any model, native or of a host
  language, or of a `.n4a` file. Methods computes them. A pipeline whose steps are all affine
  gets exact values for each column, and another one gets sampled values for groups of columns.
- A recipe accepts `auto_transfer_preproc`: it compares steps by how close they bring the
  spectra of the test rows, from another instrument, to those of the training rows, and the
  folds of the recipe compare the three best (`top_k`). The ranking is made once and reads no
  target. The command
  `transfer-choice` makes the same comparison without a run.
- The models of a recipe decide its task when the dataset declares none: a regressor learns
  whole numbers as measured values and a classifier learns them as classes. A declared
  task wins, and a recipe that contradicts it is refused. In a choice between regressors and
  classifiers without a declared task, a regressor predicts the nearest class.
- A splitter that reads the spectra, such as `kennard_stone`, reads them after the steps
  before it. A splitter of a host that reads them does the same.
- `{"split": {"folds": [{"train": [...], "val": [...]}]}}` lists the folds in the recipe, as
  numbers of training rows. Folds that separate the scans of one sample are refused. Folds
  that separate a group run with a warning that gives the numbers.
- A metadata cell can be a text, a number, a truth value or null. The training rows that no
  branch by metadata takes, without a value or of a group without a branch, take no part in
  the run, and the test rows without a trained group have no prediction. A warning gives the
  numbers. A prediction for such a row is refused.
- A step with an `axis_unit` reads the axis of the dataset in that unit, between `nm`, `um` and
  `cm-1`. A second `resampler` reads the axis that the first one wrote.
- A filter of a host that judges the spectra alone can choose a branch, and it receives the
  metadata of the rows when it asks for them. A transformer of Python with
  `_requires_wavelengths` receives the wavelengths in `nm`.
- A parameter of Python such as `class_weight={0: 1, 1: 40}` keeps its number keys in the
  recipe, so its model can be trained again from an archive.
- A training row without a target takes no part in a run with a splitter, and one without a
  value for each target in no run with several targets. A warning counts these rows. In
  Python, `y_true` of a test row without a target is NaN and no longer 0.
- In Python, `RFE` or `KMeans` in `preprocessing`, or as a choice beside a transformer, is a
  step; before a model it is a second model, and a warning says so. The target gives the task
  of an own class that does not declare one.
- The refusal of a parameter of Methods says what it must be, or lists the parameters of the
  method when the name is unknown.
- Core describes and draws charts: `observed_predicted`, `residuals`, `top_models`,
  `confusion_matrix`, `score_heatmap`, `score_distribution`, `spectra`, `folds` and `targets`.
  A description (`nirs4all.chart.v1`) holds the numbers, axes, units and colours, so a host can
  draw it with its own library. By default Core draws it as SVG or PNG with kuva. Use the
  command `chart --format svg`, `nirs4all::charts` in Rust, or `chart` and `draw_chart` in
  Python. The variants of a sweep and the branches of a pipeline that share the name of their
  model are shown one by one, with the dataset, steps, configuration or node that tells them
  apart in their title. A heatmap can have the steps before the model as its axis.
- One call runs several recipes on several datasets: `{"datasets": [...], "pipelines": [...]}`
  in place of `dataset` and `pipeline`, in `run_pipeline`, the command `pipeline-run` and every
  binding. Each pair is a complete run, and `read_results` ranks the rows of all of them. The
  request `best` gives the refitted model that cross-validation selected over all the runs.
  In Python, `run_pipelines` returns the runs and `RunResult` accepts them.
- `n_jobs` computes the folds of a run with several workers: threads for the methods of
  Methods, and one Python process for each worker for the operators of Python. `checkpoint`
  names a file that keeps the finished folds, and the same call goes on from there after a
  stop. Another recipe, seed, dataset or library version is refused. The scores, the
  selection and the signed result are those of one worker without a stop. `progress` in
  Python and JavaScript, `runs::watch` in Rust and `--progress stderr` on the command line
  give each finished task. An error of this function, or Ctrl-C in Python, stops the run,
  which then has no result. A host implements `Host::worker` to give each worker its own.
- `workspace` in the record of a run names a folder. Core creates the workspace and keeps each
  run with its results and its model, or with its error when it fails. The results of a run
  have its recipe and the dates `started_at` and `completed_at`. `find_runs` and the command
  `workspace-runs` show the name, the status and the dates, and list a failed run as `failed`.
- A workspace keeps named recipes. `save_recipe` takes any recipe of the DSL, or the recipe of
  a stored run with `from_run`, with a category, a description and tags. `find_recipes`,
  `read_recipe` and `remove_recipe` complete it. New operations of a workspace: `merge` copies
  what another workspace has, `export_model` writes the `.n4a` file of a run, and
  `record_failed_run` lists a run that ended with an error. `remove_run` takes a failed run
  too. Each one has a command `workspace-...`, beside `workspace-import` and
  `workspace-backup`.
- `run_pipeline` in Rust returns `RunError`: `unsupported` tells a recipe that this version does
  not run yet from a recipe that is wrong. Python raises `UnsupportedRecipe`, a `ValueError`,
  for the first kind.
- A run without a seed takes the default seed of DAG-ML, 91, for the draws of a recipe too.
  They took 0. `random_state.fits` of the results gives the seed that each operator of the host
  received in each fold and refit. `notices` of the results names them in one text. A recipe
  without a splitter gets a notice about its two folds.
- In `fold_id` of the results, a fold that a splitter made is its number, `0`, `1` and so on.
  A fold that the user declared keeps its name.
- A method that requires the axis of the spectra, such as `resampler`, reads the axis of the
  dataset when `fit_inputs` does not name another one.
- The steps after `feature_augmentation` change each view alone, and `action` has its three
  meanings: `add` gives new views of every view, `extend` of the first one, and `replace`
  leaves the earlier views as they are. They read all views as one long spectrum, so an SNV
  after it gave other numbers, and the three actions gave the same model.
- An augmenter of Methods that can use the wavelengths, such as `linear_drift`,
  `wavelength_shift` or `local_warp`, reads those of the spectra. They took the channel
  numbers, so a drift of 0.01 per nm became a drift of 0.01 per channel. Core gives every
  augmenter rising wavelengths in nm: it converts cm-1 and turns spectra whose wavelengths
  fall, which several augmenters refused or changed wrongly.
- In Python, a scikit-learn model that also transforms, such as `RFE`, is a transformer in
  `{"preprocessing": ...}`, and in an `_or_` beside a transformer. The first form was refused,
  and the second one trained the object as one more final model.
- In Python, a list for a parameter of scikit-learn that is a tuple, such as `feature_range`,
  is a tuple. JSON has no tuple, and a sweep over such a parameter was refused.
- The average rows of a model with one fold have the training and test scores of that fold.
  Without them, `best_rmse` of a run with `refit: false` was empty.
- Groups named by whole numbers sort as numbers, 2 before 10, for the splitters and the methods
  that read them. `GroupKFold` then gives the folds of scikit-learn for the same numbers.
- A splitter of a host that reads no feature, such as those of scikit-learn, can follow other
  steps of a recipe.
- `RunResult` in Python reads the results once and has `per_dataset`, `summary`, `validate`,
  `run_id`, `artifacts_path` and `close`.
- Core makes every operator of every variant before the first fit. A class that does not exist,
  or that refuses its parameters, stops the run there, also in one choice of `_or_`.
- `refit_scope` beside `folds` says which rows the final model learns when the list has one fold.
- `aggregate` in the requests `query` and `top` of `read_results`, and `by_sample` in the options
  of a chart, give the scores by sample of a finished run. In Python: `by_repetition`.
- A row of the results has `branch_name`, `preprocessings`, `n_samples` and `n_features`.
  `RunResult` in Python has `filter`, `runs`, `get_datasets` and `get_models`, and the values of
  one target are a vector. Its `export(path, source=row)` writes the refitted model of a row.
- `pipeline-save` keeps the scores of a run without a final model, and a run with several of them.
- In Python, `run_pipelines` takes the matrix of a source as a NumPy array, which crosses to the
  native library without a text.
- The command line of all languages is in Core. New commands check a recipe
  (`recipe-check`) or a dataset (`dataset-check`) before a run, create and read a workspace
  (`workspace-create`, `-inspect`, `-runs`, `-best`, `-predictions`, `-statistics`,
  `-records`, `-record`), and `help` lists them. `run_command` starts them in Python.
- A recipe run returns `results`, in the results format of DAG-ML: one row for each
  variant, model, fold and partition (`train`, `val`, `test`), the averages over folds and
  the refitted model, with samples, targets, predictions, class probabilities and the
  scores of DAG-ML. The rows of the `test` partition are now predicted and scored in the
  run; no fit and no selection reads them. `read_results` answers three requests, also
  from the command line and every binding with `results-read`: `query` with filters, `top`
  (by the validation score unless the request names another partition) and `report`, the
  rows of the report table, with the title of each score in `names` (RMSECV, RMSEP, or the
  words of machine learning with `naming: ml`). In Python, `RunResult` names them.
- A recipe in the DAG-ML DSL reads every source of the dataset. Each step prepares each source
  alone, with a fit of its own, until a merge of sources, a merge of features or the model
  joins them, in the order of the dataset. `{"branch": {"by_source": ...}}` gives each source
  its own steps, and `{"merge": {"sources": "concat"}}` joins the sources before a step.
  `source_id` is now optional and names the one source to read. A prediction with several
  sources takes a `dataset`, and compares names, widths, units and coordinates with those of
  the training.
- `rep_to_sources` and `rep_to_pp` put the repetitions of each sample side by side before the
  folds, so no repetition can be on both sides. The number of repetitions comes from the
  training rows. A prediction takes a `dataset` with one row for each repetition and
  answers one row for each sample.
- `aggregate` adds scores by sample to a run whose rows are repetitions: `column` names the
  sample, `method` is `mean`, `median` or `vote`, and `exclude_outliers` leaves out the far
  predictions. `results` has them in rows whose `fold_id` ends in `_agg`, and the ranking
  `top` reads them with `aggregated`.
- A metadata column can hold numbers and booleans, which name their group by their text, and
  can have the name `sample_id`.
- A branch by metadata runs on a dataset with test rows. It failed with "has no relation for
  the row".
- A training augmentation runs on several sources, with the same draws for each, and its
  copies can go through a branch on all rows.
- A recipe run records its random state in the signed plan of its model and in `results`:
  the seed, who set it (`user` or `core`) and the seed of each step. When the recipe gives
  none, Core sets one and a notice says so.
- `pipeline-save` stores a recipe run and its model as an experiment, which a workspace
  imports. `predict_matrix` predicts with this model, and takes `metadata`, or a `dataset` in
  place of `x` and `sample_ids`.
- The model of a recipe run is a `.n4a` file: `pipeline-archive` writes it, `pipeline-load
  --archive` reads it back, and `n4a-inspect`, `n4a-predict` and `n4a-retrain` take it. The
  fitted objects of a host, such as scikit-learn, are members with their digest, language,
  library and version. They predict and retrain with a host of this language; without it,
  the refusal names the operator and its library. Another major version of the library gives
  a warning. A model that reads several sources, or the repetitions of a sample, keeps what
  its rows must have in the file: new rows with other sources are refused by name, for a
  prediction and for a new training. In Python: `export("model.n4a")` of a run, `NativePipeline.load(path, host=...)`,
  and `host=` in `predict_n4a_native`, `retrain_n4a_native` and `Workspace.session`.
- In Python, a step that is an object of `n4m` with `predict` is a model, as in
  `[KFold(3), PLSRegression(3)]`. `chart` takes a `RunResult`, and
  the charts of a run show its test rows. A transfer also replaces a
  last model that is written without the key `model`.
- `retrain_n4a_native` of Python has `mode` and `new_model`. A transfer also takes the model
  of a recipe run, with the operators of a host: it keeps the transformers and the steps on
  the target of the winner. In Rust, `RetrainMode::Transfer` holds `new_model` as JSON, a
  step in the language of the stored recipe.
- An operator of a host may be a regressor and a classifier, as a neural network: the task of
  the dataset chooses, and each call of the host says the `role` of its step. With the
  capability `open_params`, a search may name a parameter that the operator does not list.
- `SklearnHost` keeps every setting of an object: the parameters that its class takes through
  `**kwargs` (LightGBM), those that it passes to its parent class, and the members of an `Enum`.
  They were lost without a message, and the run used the defaults.
- `SklearnHost` writes tuples and nested operators in the recipe, so a new session retrains
  `make_pipeline(PCA(2), Ridge())`.
- `refit: false` ends a recipe run after the cross-validation: `results` holds the scores
  and predictions of the folds, and the run has no model to predict with or to save.
  `refit: {"top_k": 3}` refits the three best pipelines. The record holds the other two in
  `other_refits`; in Python, `run.refits` lists the three.
- A model step accepts `refit_params`, which change the final fit only, and `train_params`,
  which change every fit; `train_params` had no effect before. Every step accepts
  `fit_inputs` beside its operator, and a text there names a metadata column:
  `"fit_inputs": {"sample_weight": "weight"}`. An operator that needs the wavelengths, such as
  `n4m:preprocessing.resampling.resampler`, reads those of the spectra without an option.
- `group_by` beside `split` names one or several metadata columns, and no fold separates a
  group. Every splitter can be used: one that reads no groups, such as Kennard-Stone or the
  `KFold` of scikit-learn, receives the mean spectrum and the mean target of each group, or its
  most frequent class. Such a splitter was refused for data with groups. The name `groups` is
  that of the groups of the dataset. The rows without a value are one group, with a warning.
- When a dataset has groups and the recipe has no `group_by`, a splitter that reads no groups
  shares out the rows, and a warning says that the folds do not use the groups.
- A splitter of scikit-learn can come after other steps: it reads no spectra, so the folds
  are the same. A splitter that reads them, such as Kennard-Stone, is written first.
- `split` accepts a file of folds, such as `{"split": "folds.csv"}`, which IO reads. The
  numbers are those of the training rows, from 0.
- `y_processing` accepts `n4m:preprocessing.resampling.range_discretizer`, which cuts a measured
  target into classes at the points that the recipe gives. The run is then a classification.
  Intervals that are learned from the rows differ in each fold: they stay refused, with a
  message that names the operator to use.
- A splitter can leave training rows out of all its folds: the final model does not learn
  from them either, as with folds given in a list, and a warning gives their number.
- A test row without a target is predicted and left out of the test score. Before, one such
  row removed all the test rows. A test row that a step cannot compute, such as the
  logarithm of a negative value, does not stop the run any more: it has no prediction, and
  the scores leave it out. A warning gives the number and the names, and `results` lists
  the rows and the reasons in `test_rows_without_prediction`. A search with a checkpoint
  continues with such a row. When the test rows have no value for one target, the other
  targets keep their scores.
- After a transfer, the model learns from the same rows as the final model of a run: with a
  splitter of one fold and `refit_scope: holdout_train`, the training rows of this fold. When the
  new rows are too few for the splitter, it learns from all rows. A warning says which.
- `approach: individual`, `refit` as a list and `ranking: rmsecv` are refused: they had the
  meaning of `approach: single`, of `refit` without a list and of the default.

- A classification target may hold text: `"y": {"dtype": "<U6", "values": ["low", "high"]}`.
  The class numbers follow the names of the training rows in code point order. The model
  file keeps the names in `class_labels` of its output binding. A prediction adds `labels`,
  one name for each row, and `class_labels`, the name of each probability column. Integer
  classes give the same numbers, files and answers as before. A conformal calibration of
  such a model is refused.
  In Python, `predict_n4a_native` returns these names in `class_labels`, and accepts a model
  without a score, such as a survival model, as the other languages do.
- Conformal calibration takes the predictions of any model, with the name of the sample of
  each row: `conformal::calibrate_predictions` in Rust, `calibrate_predictions` and
  `apply_calibration` in Python, `calibratePredictions` and `applyCalibration` in Octave and
  Node.js. Repeated scans of a sample, or the samples of a plot or another named unit, give
  one score. `group_by` gives each group its own intervals. A model with classes gives sets
  of classes. Calibration samples that trained the model give a warning with their number,
  and the guarantee is marked `invalidated`. The calibration can be written in the `.n4a`
  of its model, which gives the training samples that it records. See
  [prediction intervals](docs/SCIENTIFIC_GUARANTEES.md#prediction-intervals).

- The model of a recipe run is calibrated on a labelled dataset, with the operators of Methods
  or of a host: `calibrate_pipeline` and `predict_intervals` in Python, the command
  `conformal-pipeline` elsewhere. `unit` and `group_by` name metadata columns, a classifier
  gives sets of classes, and a partition of the dataset can calibrate alone. Core knows the
  samples that fitted the model or chose it among several, and names them when they calibrate.
  The calibration goes in the `.n4a` file of the model.
  A file whose training rows had no name says that the overlap is not checked: `s12` is the
  number of a row, and another dataset has a row with this number too.
- `pipeline_robustness` in Python, and the command `robustness-pipeline`, measure the model of
  a recipe run on a labelled dataset after a change of its spectra: noise, offset, slope,
  scale, shift, or any augmentation of Methods. The model and its calibration stay as they are
  (`clean_frozen`), or the calibration is made again on changed spectra
  (`matched_recalibration`), or the recipe is fitted again on changed training spectra and
  then calibrated (`structural_refit`). It accepts the operators of Methods and of a host. The
  report has the metrics of Methods, the coverage and width of the intervals, and the same for
  each value of the metadata columns in `slice_by`. A model outside a recipe has the same report
  with `change_spectra` and `robustness_report`, without `structural_refit`. Without `training_ids`, that
  report says that nobody could check whether the model has seen the rows.
- A calibration unit can have rows in several groups, such as a plot measured in two seasons.
  It has one score in each group, and the coverage is promised in each group alone; a warning
  says so. `apply_calibration` counts such a unit once in each group, and gives the coverage of
  each group in `groups`.
- A calibration whose radii are not those of its scores is refused.
- The generators of a recipe have one expansion, that of DAG-ML, for every caller.
  `nirs4all_core.generator` in Python gives `expand_spec`, `expand_spec_iter`,
  `count_combinations`, `resolve_presets` and `recipe_keywords`. A class or an instance in
  the recipe comes back as it is. Rust has the same functions in `nirs4all::generation`,
  and the archive command has `recipe-expand` and `recipe-keywords`, the words of the
  recipe language with a text for each.
- A generator that draws at random without a seed uses the `root_seed` of the recipe, or
  else the default seed. The training request records the seed, and the run says so in its
  `warnings`. Such a recipe was refused. The `warnings` also name each member of `_mutex_`,
  `_requires_` or `_exclude_` that matches no choice of its generator.
- Native projects can publish and reopen complete snapshots across hosts.
  Inspection of run history, scores and typed records does not load fitted
  host objects. See [native workspaces](docs/native_workspace.md) for
  revision checks and the requirements for prediction.
- A recipe in the DAG-ML DSL takes operators of the libraries of a host language, beside
  those of Methods: transforms, regressors, classifiers, splitters and steps on the target.
  Core keeps the folds, the selection, the refit and the scores, and calls the host for each
  fit, transform and prediction. In Python, `run_pipeline(data, steps, host=SklearnHost())`
  accepts scikit-learn classes and objects in `steps`. In Rust, implement
  `nirs4all::methods::host::Host` and run inside `with_hosts`. A run takes one host for each
  language, and `python:` or `r:` before the name of an operator chooses its host. An
  operator with an empty `random_state` receives a seed made from the seed of the run, the
  step and the fold, so a second run gives the same numbers; the warnings of the outcome give
  this seed. Prediction and retraining need the same hosts. An operator without a host is
  refused, as before, before any fit.
- A recipe in the DAG-ML DSL accepts `tuning`: one search over the generated pipelines
  and the numeric parameters of their models, in Python, R, Octave, Node.js and Rust,
  with the trials and the winner that the Python SDK gives. The outcome holds each
  trial with its score. See
  [Search pipelines and parameters](docs/native_pipeline_contract.md#search-pipelines-and-parameters).
- A search without `engine` uses the optimiser of Methods, in every language. A search
  takes `sampler: grid`, the operators of the host language, and `engine: optuna` when a
  Python host runs: Optuna proposes, and Core fits and scores each trial. `tuning` also
  searches the steps that have a `name` and their parameters. `results.manifest.run.searches`
  gives the engine, the seed, the best parameters and every trial of each search, and
  `RunResult.searches` reads it in Python. `search_checkpoint` beside `pipeline` names a file
  of the finished trials of `tuning`, with which a run that stopped continues.
- A model step of a recipe in the DAG-ML DSL accepts `finetune_params`: a search of its parameters inside each fold, on the training rows of this
  fold only, and one for the final model. The outcome holds each search in
  `fold_searches`. See
  [Search the parameters inside each fold](docs/native_pipeline_contract.md#search-the-parameters-inside-each-fold).
- A recipe in the DAG-ML DSL accepts `tag`, and branches `by_filter` and `by_tag` before
  `merge: features` or `concat`: the rows that a Methods filter keeps and the rows that it
  flags take their own steps, in every language. The filter learns again in each fold, and
  marks new rows from their spectra. See
  [Rows of a filter in their own branch](docs/native_pipeline_contract.md#rows-of-a-filter-in-their-own-branch)
  for the refusals and for a branch without training rows.
- A recipe in the DAG-ML DSL accepts a branch `by_metadata` before `merge: features` or
  `concat`: the rows of each group of a metadata column take their own steps, then one
  model learns from all rows. The dataset record accepts text columns in `metadata`, and
  `pipeline-predict` the same key for new rows: the argument `metadata` of `predict` in
  Python, Octave and JavaScript. See
  [Rows of a metadata group in their own branch](docs/native_pipeline_contract.md#rows-of-a-metadata-group-in-their-own-branch).
- A branch `by_metadata` whose steps end with a model, followed by `merge: concat`, fits
  one model for each group, in every language. The scores are those of the joined
  predictions, and new rows get the model of their group. See
  [One model for each group](docs/native_pipeline_contract.md#one-model-for-each-group).
- A recipe in the DAG-ML DSL accepts a stack of regressors: `branch`, `merge: predictions`,
  then one model that learns from the predictions of the models in the branches. Every
  Methods regressor can be this model. In each fold, two inner folds give it one prediction
  for each training row, by models that did not see the row, and groups stay whole. The
  final model learns from the held-out predictions of the folds. Refused before any fit: a
  branch by filter, tag or metadata in the same recipe, and a step between the merge and the
  model.
- `merge: {"predictions": [...]}` chooses the models that a stack reads: by branch, by name,
  the best ones on the inner folds, or their mean. `merge: all` and `include_original: true`
  give the final model the features beside the predictions. See
  [Stacks and final models](docs/native_pipeline_contract.md#stacks-and-final-models).
- Several models in one recipe are several final models. Each one has its scores and its rank,
  and the best one is refitted.
- A branch `by_metadata` that ends in models needs no merge after it. It accepts
  classifiers, and one list of steps for each group.
- `merge: features` accepts a branch with one list.
- In Python, `MetaModel` and `ResidualModel` of `nirs4all` write their steps in the recipe, and
  run in Core with the models of scikit-learn.
- A stack in the DAG-ML DSL accepts classifiers, in every language. The final model learns
  from the class probabilities of the models in the branches, never from class numbers: the
  probability of the second class for two classes, those of all the classes for more. Every
  Methods classifier can be this model, and its labels, probabilities and class names are
  those of one classifier. Refused before any fit: a model without probabilities in a branch,
  such as `pls_lda`, a training row without a class, and a fold or one of its two inner folds
  that trains without a class.
- A stack in the DAG-ML DSL can be a model in a branch of another stack.
- A recipe in the DAG-ML DSL accepts `merge: mean` as its last step, after a `branch` with
  one model in each branch: the prediction is the mean of the models, and for classifiers the
  class with the highest mean probability (`proba_mean` is the same). `weighted_mean` is
  refused before any fit.
- A recipe in the DAG-ML DSL accepts `y_processing`, in every language: the model learns the
  transformed target, and every prediction is in the original unit before it is scored.
  Example: with `n4m:preprocessing.scaling.standard_scale`, a PLS with `scale_y: false` and
  two targets of different size gives both the same weight. Needs Methods ABI 2.32. See
  [Steps on the target](docs/native_pipeline_contract.md#steps-on-the-target).
- `sample_augmentation` in the DAG-ML DSL takes several augmenters, several copies of each
  row, and a balance on the classes, on intervals of a numeric target or on a metadata
  column, in every language. A recipe can
  have several steps. The order of the rows does not change a copy. A step with one
  augmenter follows the same rule, so its numbers change. See
  [Copies of training rows](docs/native_pipeline_contract.md#copies-of-training-rows).
- A transform of a host library can make the copies of `sample_augmentation`, and a filter
  written in the host language can be used in `exclude`, `tag` and `by_filter`. In Python, a
  filter is a class with `fit` and `get_mask`. The operators of `n4m.roles` run in Core,
  without the Python host.
- A recipe in the DAG-ML DSL accepts several filters in `exclude`, with `mode: any` or `all`.
  See [Several filters in one `exclude`](docs/native_pipeline_contract.md#several-filters-in-one-exclude).
- A recipe in the DAG-ML DSL accepts `feature_augmentation`: the next step reads the
  entering columns, then those of each view, with the numbers of the Python SDK. A view of
  `concat_transform` can be `null`, which gives the entering columns. See
  [Several views of the spectra](docs/native_pipeline_contract.md#several-views-of-the-spectra).
- A saved `.n4a` model can be retrained in mode transfer from Rust, R, Octave, JavaScript
  and the command line, with the same numbers as `nirs4all.retrain(mode="transfer")` in
  Python. The fitted transformers and selectors are kept, and only the model is fitted on
  the new rows, or another one: `n4a-retrain --mode transfer --new-model step.json`.
  Example: keep the scaler of instrument A and fit the Ridge on 8 samples of instrument B.
  A transfer has no folds and no score. In Rust, `NativeRetrainRequest` has the new field
  `mode`, and `retrain_n4a_native` returns `NativeRetrained`, whose `outcome` is empty
  after a transfer. A `.n4a` model without a score can be retrained too. See
  [native n4a actions](docs/n4a_native_actions.md).
- **The stored form of a run has changed.** An experiment held its scores and
  predictions twice, in the files of DAG-ML and in `result_view.json`. It now
  holds only the files of DAG-ML, and every reader takes the rows from them. The
  format is `nirs4all.experiment.v2`. Projects and experiment directories
  written by Core 0.10 (`nirs4all.experiment.v1`) must be read with Core 0.10.
- **Removed:** the Python module `nirs4all_core.workspace_cli`. It opened the
  workspaces of the Python SDK for other programs, with
  `python -m nirs4all_core.workspace_cli --input request.json --output result.json`.
  Use `nirs4all_core.open_workspace` in Python, `nirs4all.openWorkspace` in Octave,
  or `nirs4all-core-archive workspace --workspace DIR --input request.json`. See
  [native workspaces](docs/native_workspace.md).
- **Breaking:** `open_workspace` (Python), `openWorkspace` (Octave, JavaScript) and
  `nirs4all_open_workspace` (R) open Core projects, which the Python SDK writes since 1.11.
  They no longer open its former `store.sqlite` workspaces.
  - A run has the key `run_id`; `native_run_id` is gone.
  - In Octave, the second argument of `openWorkspace` and the third of
    `importWorkspace` are the Core command (`cli`), not `python`.
    `NIRS4ALL_WORKSPACE_PYTHON` is not read.
  - In Python, `Workspace.session(run_id)` no longer has `engine` nor the options of
    `nirs4all.load_session`. It takes `methods_library_path`, and its `predict` needs
    `sample_ids`. For a session of the SDK, call `nirs4all.load_session` on the archive
    of the run.
  - In JavaScript, a snapshot no longer has `sdkRunId` and `sdkSchemaVersion`: use
    `runId`. Its `validationLevel` is `hashed_native_snapshot_and_native_experiments`.
- **Removed:** `Workspace.copy_run_to_native`, and the operations `copy_sdk_v5`,
  `verify_sdk_v5` and `restore_sdk_v5` of `native_workspace`. Use Core 0.10 to restore a
  store that `copy_sdk_v5` kept.
- A comparison goes on without a variant that its method cannot fit, for example a
  `_range_` of components beyond the number of bands. It stopped the run. The variant
  is left out as a whole: `score_set.failed_variants` gives its choices and its error.
  A problem of the library or of the machine, a refit that fails and a comparison
  without any fitted variant still stop the run. A Python host operator reports its
  own failure with `dag_ml.OperatorFailure`. The JavaScript estimator controllers
  report the error of `fit` or `predict` and predictions that are not finite.
- The `warnings` of a native pipeline are shown when it is trained: by the command on
  its error stream, by Octave as a warning, by JavaScript with `console.warn`.
- Recorded draws (`fit_inputs_v1`) match a recipe that writes a `double` parameter as
  an integer, as R and JavaScript do. The run stopped with "missing draws".
- The final Ridge node of a training plan (`controller:methods.ridge`) reads `scale_x`.
  Without it, the node scales the predictions of the base models, as before. The Python
  SDK writes `false` for a final scikit-learn `Ridge` with `engine="native"`, which does
  not scale: its changelog says what to recheck. The `stack` of `NativePipeline` keeps
  its numbers in every language.
- An experiment whose `predictions.parquet` is compressed is refused, on import
  and on reading. The browser module could not read it.
- **Changed results.** A portable recipe that names Savitzky-Golay by an owner ID
  (`n4m.SavitzkyGolay`, `preprocessing.savgol`,
  `preprocessing.derivatives.savitzky_golay`) and omits a value now gets the
  default of Methods: window 5, order 2, mode `mirror`. It got 11, 3, `interp`,
  which the class paths of the Python SDK keep. To keep the old numbers, write
  these three values in the recipe. Trained `.n4a` models predict as before.
  Rust portable sessions are written as `nirs4all-core.portable-session.v2`;
  stored v1 sessions load and predict as before.
- **Breaking:** a portable recipe that names its model `n4m.Ridge` gives the numbers of
  scikit-learn's `Ridge`, of `nirs4all.run` in Python and of the local fit of R. The
  features are no longer scaled by default. To keep the old numbers, write
  `scale_x: true`. Recipes that write this value, and the ID `models.regularized.ridge`,
  do not change. Saved models predict, and are trained again, as before. `n4m.RidgePLS`
  and `n4m.SparseSIMPLS` keep their numbers. `nirs4all.run` and the local fit of R now
  give these numbers too.
- **Breaking:** the name of a sample, observation, group or repetition is any text of 1 to
  128 characters, not blank, without control characters: `Blé dur 12`, `Lot 1 é/1`. It
  comes back unchanged in results, archives and predictions, in every language. Names
  with other characters than ASCII letters, digits, `_`, `-` and `.` were refused. Core
  0.10 refuses an archive with a new name.
- **Changed results.** In a classification, a selector, a sample filter or a
  splitter that reads the target gets the numbers 0 to K-1, in the order of the
  labels, as with `nirs4all.run`. It got the labels, so naming the same classes
  1, 2, 10 or 0, 1, 2 gave other wavelengths. You are affected when your labels
  are not 0, 1, 2, ... The predicted classes keep your labels, and saved models
  predict as before.
- In Python, `classification_diagnostics` and `validation_diagnostics` give the mean
  of the scores of the targets for classes with one column per target, as a run
  does. A score of all cells together, as `nirs4all.core.metrics` of SDK 1.10.0
  gave, rewards the difference of prevalence between targets.
- `query` accepts `arrays: false`, to list scores without the values of each
  sample. A write returns after its files and their folder are on the disk.
- In Node, `runPipeline`, `runMultimodal` and `retrain` refuse a recipe or operand with an
  integer above 2^53 given as a number, which JavaScript has already rounded. Supply a `BigInt`.
- `nirs4all.export` in Octave writes the `workflow.json` of Python and R, so each of the
  three loads the folder of the others. A folder that Octave wrote with 0.10 still loads
  in Octave.
- In Octave, rows predicted by a native pipeline without `sampleIds` are named `predict:0`,
  `predict:1`, ... as in Python and JavaScript. The names started at `predict:1`.
- In Python, a role envelope (`nirs4all.n4m.trained_pipeline.v8`) whose state lacks a
  field is refused with the name of the field. It stopped with a `KeyError`.
- Python, R, Octave and JavaScript warn about the runs of a project that
  another version of nirs4all wrote. The other runs stay readable.
- Octave opens the results of a search whose reports include one without a
  variant. It stopped with ``unique: X must be an array or cell array of strings``.
- Native pipelines accept a recipe written in the DAG-ML DSL, with branches,
  feature merges, choices and ranges. Send it to the same functions in the place
  of `steps` and `candidates`. The trained model is saved with the new schema
  `nirs4all.native-pipeline.v2`, which older versions cannot read. Recipes with
  `steps` still give `nirs4all.native-pipeline.v1`. A `.n4a` archive cannot be
  written from a DSL recipe yet. The final model learns from every row of the folds, also
  with a splitter that gives one fold, such as Kennard–Stone. `refit_scope: holdout_train`
  keeps the held-out rows of that fold out of it. See the
  [native pipeline contract](docs/native_pipeline_contract.md).
- A Methods model that receives the residual targets of another model, and that cannot
  learn them, is refused with its name. It learned the observed target without a message.
- A native pipeline trains a residual model:
  `{"residual": {"base": ..., "learner": ..., "gate": "auto"}}` as its last step. The
  learner fits what the base misses on rows that the base did not fit, and `gate`
  sets the weight of its correction. The archive holds both models and the gate.
  The models are regressors of Methods; the steps before them prepare the spectra
  or the target.
- Native pipelines accept `folds`, a list of one or more folds by sample ID, for
  repeated K-folds and shuffle splits. See the
  [native pipeline contract](docs/native_pipeline_contract.md#folds-as-a-list).
- A `.n4a` archive can hold a model whose response is not what it predicts, such
  as `models.heads.pls_cox`: the response is (time, event) and the prediction is
  one risk. Name the outputs with `--prediction-names '["risk"]'` in
  `n4a-produce`, `predictionNames` in JavaScript and Octave, or
  `prediction_names` in R. The model is fitted once on all training rows. It has
  no score, and it cannot be calibrated or retrained from the archive.
- **Changed results.** The `random_state` of a portable recipe is now the seed of
  `n4m.BaggingPLS` and `n4m.RandomSubspacePLS` when the model has no `seed`. It
  was recorded without effect, and the seed was 0. Declare `seed: 0` in the model
  to keep the earlier result. The seed used is written in the model parameters.
- **Changed results in JavaScript.** With `createJsEstimatorController` and the
  controllers built on it, the final model no longer learns training rows that no
  fold names, and a warning gives their number. The Python SDK already did this.
  Use folds that name every training row to keep them.
- Workspace reads accept the new request field `at_revision` (`atRevision` in
  JavaScript). They return the project as it was at that revision, also after
  later writes, and fail with `revision_conflict` once a run was removed since.
  In Python, `open_workspace(path, snapshot=True)` uses it for every read.
  Without it, a handle still refuses to read after another process wrote.
- `import_host_experiment` no longer needs `expected_revision`: a new run does not depend
  on the other runs. Without it, a commit of another process during the copy of a
  large model does not refuse the run.
- Workspaces and `.n4a` files can be written on disks without hard links (exFAT, FAT and
  some network folders). Core 0.10 refused an `.n4a` file there with
  `Operation not permitted`.
- `verify_installations` accepts `report_changes` and lists what differs from
  the installation that trained a run. A host can then open a model after an
  update. `import_host_experiment` accepts `inventories` for this. See
  [native workspaces](docs/native_workspace.md).
- A project stores the training of a stack when a target is missing. It refused
  the prediction of that row with `unscored_prediction_producer_mismatch`.
- Native Methods estimators and mixed host operators now predict separately
  attested test rows with each fold model, including after feature joins.
  Rust integrations must update `FeatureStore::invoke_host` and
  `HostTransform` for the separate validation and test matrices.
  [Methods runtime](docs/METHODS_RUNTIME.md) describes the callback contract.
  Rust code that matches every `N4aError` needs the new variant `Request`. Code that
  writes these structures field by field needs their new fields:
  `NativeLinearPipelineFacts::declared_fold_ids`, `MethodsDatasetOperands::classes` and
  `FitDeclarations::target_source`.
- `sample_indices` in native pipeline and stack results number the training
  rows in the order of your dataset. They named the wrong row when the sample
  IDs were not in sorted order. The request fingerprint of such a dataset
  changes.
- **Changed results.** Python, Rust, R, Octave and JavaScript now give the rows
  to the default folds, to splitters and to fits in the order of your dataset,
  as `nirs4all.run` does. They sorted the sample IDs as text first, so renaming
  the samples changed the folds and the scores. You are affected when your IDs
  are not in sorted order and you do not declare `fold_ids`. Example: with rows
  named `s0, s1, s2, ..., s11`, a splitter read `s0, s1, s10, s11, s2, ...`. In
  one test dataset of 24 rows, shuffling the names moved the default-fold RMSE
  from 0.593 to 0.703; it now stays at 0.593. Sorted IDs keep every result.
  Folds that a dataset record declares stay the same; with unsorted IDs, their
  scores can change in the last digits, and more for a seeded augmenter, because
  fits read the rows in another order. Saved models load and predict as before.
  `retrain` plans new folds in dataset order, so it can select another candidate
  than 0.10.0. A browser tuning checkpoint with unsorted IDs cannot be resumed.
  The inner folds of a stack still follow the sorted IDs.
- **Wrong folds in Core 0.10.0 (Rust).** `native_pipeline_training_request` used
  other rows than the file declares when the package was read from files, the
  file declares folds and its observation IDs (the sample IDs if there are none)
  are not sorted as text, as in `s1, s2, ..., s10`. Example with 8 rows: the file
  declares `s7, s2, s5` as one validation fold, and 0.10.0 used `s1, s10, s3`;
  the RMSE of PLS was 0.814 in place of 0.729. Train such models again.
  Dataset records, which Python, R, Octave and JavaScript use, were not affected.
- `canonical_pls_training_request` (Rust) refuses a package with declared folds.
  It used its own two folds in place of them, without a message.
- A dataset package whose sample IDs do not name each row exactly once is
  refused. This covers an audit without a row or with a row twice.
- Rows of one independent unit or origin stay together in every fold, also when
  you declare `groups`. Only the groups were kept together, so replicates of
  one specimen in two groups could be in training and in validation, and the
  validation scores were too good. Native pipelines, stacks and multimodal
  pipelines now need `fold_ids` or a group splitter that keep the specimens
  together, and refuse other folds. `run` and `tune` take no folds and refuse
  such data. If your dataset declares `groups` together with
  `independent_unit_ids` or repeated `origin_ids`, run it again.
- Native pipelines and stacks report inputs that they do not use, in the
  `warnings` of the result: the number of `test` and `predict` rows, and the
  operands that no step reads, such as a weight column without `fit_inputs`.
- A group can be in both the training and the test data, such as the same plants at a
  later date. It was refused. `warnings` gives the number of such groups: the test score
  measures new samples of known groups. `warnings` also has the messages of nirs4all-io
  about the dataset, for example rows left out by a join.
- In Python, `run_portable_pipeline` and `parse_execution_plan` warn when you
  edited a loaded definition. As before, they run the original document.
- Python `validation_diagnostics` aligns fold probabilities by class label
  when folds saw different classes. It paired them by position before.
- Replaying a classifier on new rows without labels now returns its class
  probabilities, with the class labels and sample IDs, in
  `classification_probabilities`. The replayed result held only the predicted
  label. In a Rust host that replays labelled rows, `regression_targets` holds
  the labels and there are no probabilities, as in 0.10.0.
- `produceN4aNative` and `retrainN4aNative` return `warnings` that count the
  `test` and `predict` rows left out of the training results.
- `produceN4aNative`, `retrainN4aNative` and `predictN4aNative` run the same
  controllers as the native hosts. They now accept classifiers, augmenters,
  splitters, sample filters, declared `fit_inputs`, models that keep training
  rows when the step allows it, `native_target_index` and partly masked
  targets. Archives keep their format. The option `dagMl` is still accepted,
  but the actions no longer use it.
- A native recipe can name a paired reference source with
  `fit_inputs: {"target_source": 1}`, the position of the second source of the
  dataset. Instrument-transfer steps then read their reference spectra from the
  dataset, so `n4a-produce` and `n4a-retrain` accept them. The source is read by
  the fit only: predict with the feature source alone.
- The JavaScript `run` workflow now smooths with `interp` edges in
  Savitzky–Golay, like Python, R and MATLAB/Octave. It used the Methods default,
  `mirror`. Its scores, predictions and calibrated intervals change, and it can
  select another number of components. In the shared calibration example, the
  interval half-width at coverage 0.8 is 1.375 in place of 1.7455. Runs with
  `preprocessing: 'raw'` and browser tuning do not change. An archive of an
  earlier version still predicts and retrains with `mirror`. Call `run` to train
  with `interp`. JavaScript 0.10.0 cannot load an archive that uses `interp`.
- Python, R, Octave, Rust and the command line predict with the `.n4a` that `run` writes in
  JavaScript, also when JavaScript calibrated it, and with those of earlier versions. They
  refused it with "N4MM declarations do not exactly cover". Only JavaScript calibrates and
  retrains such a model.
- `predictCalibrated` in JavaScript also returns the fields of the native
  hosts: `point_prediction`, `dimensions`, `target_names` and `guarantee`.
- `runBrowserPortablePipeline` also evaluates classification recipes and
  recipes with a feature branch and merge. In TypeScript, `rmse` of a candidate
  is therefore optional: a classification gives `accuracy`.
- `produceN4aNative` and `retrainN4aNative` read parameters by their declared
  Methods type, as the native routes do. `4` and `4.0` give the same recipe
  for a float parameter.
- JavaScript results from a dataset with a target mask can be compared.
  `predictions()` still refuses them, because its dense rows have no mask.
  Results of a classifier are labelled as classification.
- JavaScript calls refuse the matrix cells that are not a number: `null`,
  `undefined`, empty or blank text, and other text without a number. `null` and
  empty text were read as 0. Numeric text such as `"1.5"`, booleans and `BigInt`
  cells are still accepted. A `BigInt` that a double cannot hold exactly becomes
  the nearest double. A target that no step reads can still hold text labels.
- `run` and `retrain` of a workflow in JavaScript refuse an option that they do not
  know, and list the options. `run(dataset, { component: [2, 3] })` trained the
  default components without a message.
- In JavaScript, `robustness` takes the truth in the row order of the data, as Python, R
  and Octave do. It stopped unless the sample IDs were sorted.
- JavaScript calls refuse a non-finite parameter, which was replaced by its
  default. Refusals of the WASM module are `Error` objects.
- Typed-array rows and integers beyond 2^53 keep their exact values in the
  JavaScript calls that use the native command.
- Adopt DAG-ML 0.13, DAG-ML Data 0.4, IO 0.8, Formats 0.6 and Methods 1.11. Formats 0.6 opens a file
  with several signals on a spectrum of the sample.
- **Changed results.** Methods 1.11 corrects 15 methods or gives them other defaults, so
  a recipe that names one gets other scores: `aom_pls`, `pop_pls`, `aom_chain_ridge_pls`,
  `aom_pls_superblock`, `aom_ridge_pls_superblock`, `ridge_blender`,
  `random_subspace_pls`, `lw_pls`, `robust_pls`, `sparse_pls_da`, `cppls`, `mir_pls`,
  `selection.bipls`, `selection.rep` and `selection.swpa_pls`. The changelog of Methods
  1.11.0 gives each reason. Saved models predict as before, except `lw_pls` with a
  `lambda_in_similarity` of 0.1 or less.
- **Recheck Octave results on spectra with very small or very large values.** Octave
  wrote numbers below 2.2e-16 as 0 and numbers from 9.2e18 on as -9.2e18, without a
  message: with spectra multiplied by 1e-17, a model with SNV predicted the same value
  for every row. Numbers now keep their value. JSON files were not affected.
- A model fitted under a preset beside a parameter that names the default of its method, such as
  `missing_aware_nipals` with `preset: mixomics` and `max_iter: 10000`, is read again. It was refused as
  the model of another recipe. Methods reads such a value as absent, so the preset decides.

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
[native multimodal](docs/native_multimodal_contract.md),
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
