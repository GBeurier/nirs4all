# Move from 1.10 to 1.11 (Python)

This page is for people with scripts written for nirs4all 1.10. For a script of 1.6, start with {doc}`python_1_6`. It says what to change, which results move, and what
to do with saved work. The [changelog](https://github.com/GBeurier/nirs4all/blob/main/CHANGELOG.md) has the full list,
with the rare cases and the reasons.

The names of the results on this page, such as `RunResult`, `result.best_score` or `top`, are those of 1.11. Then read
{doc}`from_1_11`: it has the names of this version.

**Before you upgrade**, keep the environment you used for your [saved work](#saved-work).

## Shared function names

The 1.11.0 release exports linear ONNX regressors. Starting with 1.11.1,
`export_onnx_neural` can also share a fitted dense regression pipeline.
Pass its named input rows and the profile `onnx-neural-regression@1` to
`predict`. See {doc}`../api/module_api`.

Install and import only `nirs4all`. The compiled wheel is internal. These changes also apply to examples written during the development of 1.11.
The dataset operations take their dataset as the receiver. For example, `data.rows(selector)` is
`nirs4all_rows(data, selector)` in R and `rows(data, selector)` in JavaScript.

| Former call | New call |
| --- | --- |
| `run_pipeline`, `run_pipelines` | `nirs4all.run(recipe, data)` |
| `retrain_model` | `nirs4all.retrain(model, data)` |
| `calibrate_pipeline` | `nirs4all.calibrate(model, data)` |
| `pipeline_robustness` | `nirs4all.robustness(model, data, scenarios)` |
| `run_command` | `nirs4all.command(name, options, record)` |
| `draw_chart`, `nirs4all.visualization.chart(...)` | `nirs4all.chart(...)` |
| `nirs4all.workspace.open_workspace(path)` | `nirs4all.open_workspace(path)` |
| `nirs4all.workspace.create_workspace(path)` | `nirs4all.create_workspace(path)` |
| `nirs4all.workspace.import_workspace(archive, path)` | `nirs4all.import_workspace(archive, path)` |
| `nirs4all.workspace.get_active_workspace()` | `nirs4all.get_active_workspace()` |
| `nirs4all.workspace.set_active_workspace(path)` | `nirs4all.set_active_workspace(path)` |
| `nirs4all.workspace.reset_active_workspace()` | `nirs4all.set_active_workspace()` |
| `nirs4all.workspace.Workspace` | `nirs4all.Workspace` |
| `native_workspace(path, operation)["result"]` | `nirs4all.workspace(path, operation)` |
| `pipeline_columns(data, recipe)` | `nirs4all.pipeline_columns(recipe, data)` |
| `training_columns(data, trained)` | `nirs4all.training_columns(trained, data)` |
| `scoring_targets(y, cuts, mask, predicted)` | `nirs4all.scoring_targets(prediction, y, mask)` |
| `load_model(path)` | `nirs4all.load_model(path)` |
| `apply_calibration(...)` | `nirs4all.apply_calibration(...)` |
| `change_spectra(...)` | `nirs4all.change_spectra(...)` |
| `robustness_report(...)` | `nirs4all.robustness_report(...)` |
| `nirs4all.generate_variants(choices, strategy=...)` | `nirs4all.generate(choices, strategy=...)` for lists of choices. Use `generate_variants(recipe)` for generators such as `_or_`. |
| `nirs4all.predict_calibrated(calibration, y_pred=p)` | `nirs4all.predict_calibrated(calibration, prediction=p)` |
| `nirs4all.explain(model, data, explainer_type=..., n_samples=...)` | `nirs4all.explain(model, data, method=..., n_background=...)` |
| `explain(..., explainer_type="tree")` or `"deep"` | Removed: they explained the last model after its preprocessing. `method="auto"` explains your columns through all steps. `method="exact"` is exact for at most 16 groups of columns |
| `explain(..., explainer_backend="methods")`, `explainer_backend="shap"` | `engine="n4m"`, the default, or `engine="shap"` |
| `explain(..., background_samples=10)`, `output_index=0`, `workspace_path=folder` | `n_background=10`, `output=0`, `output_dir=folder` |
| `explanation.explainer_type` | `explanation.kind` |
| `data.float_headers(src)` | `data.bands(src=src)` |
| `data.wavelengths_nm(src)`, `data.wavelengths_cm1(src)` | `data.bands("nm", src)`, `data.bands("cm-1", src)` |
| `data.add_samples(data=X, indexes=rows)` | `data.add_samples(X, rows)` |
| `data.add_samples(X, rows, headers=bands, header_unit="cm-1")` | `data.add_samples(X, rows, wavelengths=bands, unit="cm-1")` |
| `data.add_samples(X, rows, headers=names)` | `data.add_samples(X, rows, feature_names=names)` |
| `data.augment_samples(X, ["raw"], augmentation_id, selector)` | `data.augment_samples(X, augmentation, selector)` |
| `data.add_metadata(data=table)`, `data.add_targets(y=y)` | `data.add_metadata(metadata=table)`, `data.add_targets(values=y)` |
| `data.x_rows(sample_ints=ids)`, `data.set_tag(name, indices=ids, values=v)` | Use `sample_ids=ids` in both calls. |
| `data.set_folds(folds_iterable=pairs)` | `data.set_folds(folds=pairs)` |
| `data.x(sel, layout, concat, copies)` | `data.x(sel, copies, layout=layout, concat_source=concat)` |
| `data.metadata(sel, columns, copies)` | `data.metadata(sel, copies, columns=columns)` |
| `data.x(sel, "2d")`, `data.metadata(sel, ["site"])` | `data.x(sel, layout="2d")`, `data.metadata(sel, columns=["site"])`. The second argument is now the boolean `include_augmented`. |
| `partition="test"` in calibration or robustness | `selector={"partition": "test"}`. As in `rows`, use `{"sample": ["a", "b"]}` for names or `{"site": "north"}` for metadata. |
| `seed=7` in `explain`, `generate`, `expand_recipe`, `generate_variants` or `robustness` | `random_state=7`, as in `run` and `retrain`. Keep `_seed_`, `finetune_params.seed` and `tuning.seed` inside recipes. |

IO takes column names from file headers, explicit DataFrame labels and the name of a Series. Digits count too.
Headerless files, lists and NumPy arrays have no column names. A default pandas DataFrame displays its column numbers.
Use `feature_names` or `wavelengths` for bands and `target_names` for targets to supply your own.
Numeric band labels have no unit, in a file and in a pandas table: 1.10 took them for cm⁻¹. Declare `unit="nm"` or `"cm-1"` in `nirs4all.dataset`, or `header_unit` in a configuration. Labels such as `5000 cm-1` give their own unit, also in `feature_names` and in the header of a file. Whole numbers from 0 or 1, also one in four such as `1, 5, 9`, are names unless you declare a unit. After a training in cm⁻¹, a table with the same numbers and no unit is read in cm⁻¹, with a warning.

| Names on the new rows | Names in training | How bands and targets match |
|---|---|---|
| Yes | Yes | IO looks up each training name. A missing name raises an error listing both sets, even for one target. |
| Yes | No | A complete set of numbers from 0, `y0` or `V1`, in any order, matches by number. Other labels keep their positions. |
| Default DataFrame | Reordered column numbers | IO matches by number. After training on `df[[1, 0]]`, passing `df` now reads column 1 first. |
| None, or any other default DataFrame | Either | Columns keep their positions. |

Matching by position requires the same number of columns. IO warns when it pairs equally wide files by position because their band names differ.
It also warns when target files in one dataset configuration have no names in common and the same number of columns.
A transfer keeps fitted steps, so its bands follow the same rules. A full retraining learns from the new data alone and takes its bands. Both take the targets of the new data. Scoring uses the names on a validity mask to match it to the measured values.
Give `sample_ids` to name rows. The DataFrame row index is ignored.
For sample IDs at or above 2⁵³, use integers or text so that no digits are lost.

`dataset` accepts step inputs in `operands`. Pass a data frame or a mapping of column names to values to `metadata` or `add_metadata`.
Full retraining uses the folds, repeated scans and aggregation declared by the new data. With `aggregate`, read the scores by sample as after `run`.

## What left the package

Version 1.11 runs every recipe with Core. The Python engine of 1.10 is gone, with everything that only it used. A
recipe, a dataset or an option that Core does not run raises `nirs4all.UnsupportedRecipe`, and the message says what
to change. No other engine tries it.

| 1.10 | 1.11 |
| --- | --- |
| `engine="legacy"`, `"native"` or `"dag-ml"`, `allow_fallback`, and `NIRS4ALL_ENGINE` | Remove them. There is one engine |
| `cache`, `project`, `max_generation_count`, `continue_on_error`, `report_naming`, `keep_datasets`, `gpu_devices` in `run` | Remove them. `workspace_path` is the folder of the workspace |
| `should_stop=function` in `run` | `progress=function`: Core calls it after each fold, and an error that it raises stops the run |
| `store_run_id` in `run` | Remove it. Each run is an entry of its own in the workspace, and `open_workspace(path).predictions(run_1, run_2)` reads several |
| A run that was killed: its finished models were in the workspace | `run(..., checkpoint="run.checkpoint")` keeps each finished fold. The same call goes on after a stop. The workspace gets the run when it ends |
| `n_jobs` in `finetune_params` or `tuning`, `cpu_threads` | `run(..., n_jobs=4)`: the folds run at the same time, and the trials follow each other |
| `"engine": "native"`, `"methods"` or `"libn4m"` in `finetune_params` | `"engine": "n4m"`, which is the default |
| `model.alpha` in the `space` of `tuning`, for the model inside a `MultimodalRegressor` | `model__alpha`. `model.alpha` names a parameter of the `MultimodalRegressor` itself, and is refused |
| `tuning` over a choice between one model and a stack | The same, with a name for each model, `("meta", Ridge())` or `{"name": "meta", "model": Ridge()}`, and its parameters under this name: `"space": {"meta.alpha": [0.1, 1.0], "single.alpha": [0.1, 1.0]}`. One budget of trials serves all the choices |
| `tuning` in `run` with `finetune_params` in the recipe | One of them. `tuning` searches the parameters of all the steps: `"space": {"scale__with_std": [True, False], "model__alpha": [0.1, 1.0]}` for the steps `("scale", StandardScaler())` and `("model", Ridge())` |
| `PipelineRunner`, `PipelineOrchestrator`, `PipelineConfigs`, `nirs4all.pipeline` | `nirs4all.run(recipe, dataset)` |
| `OperatorController`, `nirs4all.controllers` | `nirs4all.register_controller` takes a class with `matches(operator)` and `make(operator)`. An object with `fit` and `transform` or `predict` needs nothing: see {doc}`/developer/architecture` |
| `nirs4all.pipeline.config.generator` | `nirs4all.generate_variants(spec)` returns values. `nirs4all.expand_recipe(recipe, changes=True)` includes choices and changes |
| `nirs4all.core.metrics`: `eval`, `eval_multi`, `eval_list` | `nirs4all.diagnostics({"task": "regression", "truth": y, "predicted": predicted})` returns the scores. For classes, use `"classification"`. `balanced_precision` and `balanced_recall` are `precision_macro` and `recall_macro` |
| `eval_multi(y, probabilities, "binary_classification")` on rows of one class | Name the two classes: `nirs4all.diagnostics({"task": "classification", "truth": y, "predicted": probabilities, "prediction_kind": "probabilities", "class_labels": [0, 1]})` |
| `eval(y, predicted, "r2")` with one value in all of `y`: -5e27 for ten times 39.1 predicted as 39.6 | 0, as scikit-learn defines it, and 1 for an exact prediction. A validation fold with such targets has no `r2` |
| `get_default_metrics("regression")` of `nirs4all.core.metrics` | Each row has all the scores of its task: `list(result.best["scores"]["test"])`. {doc}`/reference/metrics` lists them |
| `is_higher_better("r2")`, `infer_ascending("r2")` | `any(word["name"] == "r2" and word["place"] == "metric" and "highest" in word["text"] for word in nirs4all.get_keyword_registry())`. It is `False` for a name that nirs4all does not know |
| `nirs4all.optimization`: `OptunaManager`, `FinetuneResult`, `TrialSummary` | `finetune_params` in a recipe. `result.searches` has one mapping for each search, with `params`, `score` and `trials`. A trial has `params`, `score` and `status`: `Counter(trial["status"] for trial in result.searches[-1]["trials"])` counts the trials that are `scored` or `pruned` |
| `stack_params(final_estimator_params={"alpha": [1, 2]}, cv=3)` | The mapping that it gave: `"model_params": {"final_estimator__alpha": [1, 2], "cv": 3}` |
| `MergeConfig(...).to_dict()`, `BranchPredictionConfig` | The step of the recipe is this mapping: `{"merge": {"predictions": [{"branch": 0, "select": "best"}]}}` |
| `BranchScope.SPECIFIED` | The branches in the merge: `{"merge": {"predictions": [0, 2]}}`, then the model |
| `nirs4all.workspace.compat`: `inspect_workspace_format`, `WorkspaceFormatInfo` | Removed: a folder of 1.10 is no workspace of this version |
| `sources` in a selection of `{"merge": {"predictions": [...]}}` | 1.10 read the word and did not use it. Give the source to the branch: `{"branch": {"by_source": True, "steps": {...}}}` |
| `top(display_metrics=..., display_partition=...)`, `row["rmse"]` | `row["scores"]["val"]["rmse"]`, `row["val_score"]` |
| `result.failed_variants` | `result.warnings` |
| `BundleLoader`, `BundleGenerator`, `WorkspaceStore` | `nirs4all.predict("model.n4a", X)` and `nirs4all.open_workspace(path)` |
| `NIRSPipeline.from_result(result)`, `.from_bundle(path)` | The same names. They have `predict`, `score` and, for classifiers, `predict_proba` |
| `PredictionAnalyzer`, `chart_2d`, `y_chart` as functions | `nirs4all.chart(name, result)` |
| `MultimodalRegressor(target_policy=..., backend=...)`, `source_schemas` and `target_mask` in its `fit`, its `close()` | Remove them. `fusion`, `source_weights` and `missing_source_policy` stay, and the `MultimodalDataset` has the mask of the targets. In place of `target_policy="per_target"`, fit one model for each target, on the rows that have it |
| `repetition_spec`, `relations` and `representations` in a configuration, `RawMultiSourceDataset`, `{"rep_fusion": ...}` | `repetitions: {sample: ..., repetition: ..., join: ...}` in the file, or in `MultimodalDataset`: see {doc}`/user_guide/data/repetitions_by_source`. `nirs4all.run` of 1.10 refused them |
| The class `ResidualModel` in a JSON or YAML recipe | The step `{"residual": {"base": ..., "learner": ...}}`. The class stays in Python |
| `StackingConfig(test_aggregation=TestAggregation.MEAN)`, which read new rows with the final base models | Leave `test_aggregation` out. `MEAN` is now the mean of the models of the folds |
| `StackingLevel`, `level` and `max_level` in `StackingConfig`, `MetaModel.level` | Remove them. The order of the recipe and the names give the levels: `{"name": "second", "model": MetaModel(Ridge(), source_models=["first", "pls"])}` |
| `StackingConfig(allow_no_cv=True)` | Remove it. Without a splitter, the stack learns from two folds of the training rows. 1.10 gave it predictions of rows that the base models had learned, so train again |
| `BranchScope.SPECIFIED` | `MetaModel(Ridge(), source_models=["near"])` alone |
| `StackingConfig(relation_profile=True)` | Remove it. The stack is the same |
| `MetaModel(Ridge(), use_proba=True)` for a regression, which did nothing | Refused. Leave `use_proba` out |
| `SelectorFactory.create("all")`, `"explicit"`, `"top_k"` or `"topk"`, `"diversity"` | `AllPreviousModelsSelector()`, `ExplicitModelSelector(["pls"])`, `TopKByMetricSelector(k=2)`, `DiversitySelector(max_per_class=1)` of `nirs4all.operators.models.selection`, with the same arguments |
| Your own `SourceModelSelector`, `SelectorFactory.register`, `ModelCandidate`, and `selector.select(...)` | `MetaModel(Ridge(), source_models=["pls", "near"])` with the names that you choose. The run applies a selector in each fold |
| `preferred_classes` in `DiversitySelector` | Remove it: it changed only the order of the columns |
| `include_averaged` in `AllPreviousModelsSelector` | Remove it: a selector chooses models, and not their averages |
| A selector or a `test_aggregation` that left out a model or a fold without a score | The run stops and names it. Leave this model out of `source_models` |
| `"aggregate": "proba_mean"` with two classes, which gave the probabilities of both | One column for each branch, the probability of the second class. A last model with a penalty gives other numbers: train again |
| The class `MetaModel` in a JSON or YAML recipe | `{"merge": "predictions"}`, then the model. The class stays in Python |
| `weights` in a merge of sources | 1.10 did not read them. Multiply the columns of a source in its list of the `by_source` branch |
| A transform of `MultimodalRegressor` that reads a `RaggedSeriesSource` | `RaggedSeriesEncoder(...)` as a step before the model: `{"branch": {"by_source": True, "steps": {"growth": [RaggedSeriesEncoder(roles.RaggedSummary())]}}}`. The transform then reads the summary |
| `n_jobs` in `tuning` | `run(..., tuning=..., n_jobs=4)`: the folds of each trial run side by side |
| `terminal_predict` of `run` | `nirs4all.predict(result, {"X": new, "sample_ids": ["a", "b"]})` after the run |
| `resume_package` | `storage` and `study_name` in `tuning` or `finetune_params`, then the same run with `"resume": True`. A model file cannot continue a search |
| `tuning` of a recipe with several models, as a late fusion | The same, with a name for each model or step to search: `"space": {"nir_ridge.alpha": [0.1, 1.0], "image_pca.n_components": [2, 4]}`. Or `finetune_params` beside each model, which then has a search of its own |
| A PyTorch network that reads several named arrays in `MultimodalRegressor(fusion="intermediate")` | A class with `fit(X, y)` and `predict(X)` around the network. `X` is the list of the arrays, with their dimensions, in the order of `transformers` |
| `on_incompatible` in a merge of sources | Sources of several widths have no stack: `{"merge": {"sources": "concat"}}` |
| A parameter of `RaggedSeriesEncoder` in a `space`, as `series_encoder.procedure__include_length` | One recipe for each setting: `nirs4all.run([recipe(True), recipe(False)], data)` |
| `result.per_dataset[name]["data_provider_evidence"]` | Removed. `result.per_dataset[name]` is the result of this dataset. The provider gets the seed that you wrote |
| `source_0` in a recipe, for a source with an `id` in `DatasetConfigs.from_io` | The `id` |
| `cohort.source_values([1, 0, 1])`, `cohort.source_presence([2, 0])` of a `MultimodalDataset` | Index the arrays: `cohort.source_values()[0][[1, 0, 1]]`, `cohort.sources["nir"].presence_mask[[2, 0]]`. A series has `values.take_rows([1, 0, 1])` |
| `source.descriptor("nir")`, `source.schema_descriptor("nir")` | `cohort.descriptors()`, `cohort.schema_descriptors()`: one entry for each source |
| `dataset.to_dense_regression("nir")` of `nirs4all_io.Dataset` | `dataset.to_matrix_regression("nir")`. Its `y` has one column for each target: `np.ravel(record["y"])` for a single one |
| `nirs4all_io.to_matrix_regression(cohort, source_id="nir")`, `to_masked_matrix_regression` | `nirs4all_io.Dataset(cohort).to_matrix_regression("nir")`, `.to_masked_matrix_regression("nir")` |
| `nirs4all_io.repr_ids()` | `[entry.representation_id for entry in package.manifest().entries]` |
| `nirs4all_io.materialize.DatasetPackage` | `nirs4all_io.DatasetPackage` |
| `DatasetConfigs.from_io_infer(path)` | `plan = nirs4all_io.infer(path)`, then `DatasetConfigs.from_io(plan)` |
| `DatasetConfigs.from_spectrodataset(dataset)`, `.from_spectrodatasets(datasets)` | `DatasetConfigs(dataset)`, `DatasetConfigs(datasets)` |
| `dataset.metadata()` as a Polars table, and a Polars table in `add_metadata` | A pandas table. Write `table.to_pandas()` for your own Polars tables |
| `dataset.x(layout="3d")`, `"2d_interleaved"`, `"3d_transpose"`, `features_processings`, `add_features`, `replace_features`, `add_merged_features` | A dataset has one matrix for each source. Preprocess in the recipe |
| `dataset.add_samples_batch(list_of_rows, ...)` | `dataset.add_samples(np.stack(list_of_rows), ...)` |
| `dataset.keep_sources(...)` | `add_samples` with the matrices of `x(concat_source=False)` that you keep |
| `dataset.add_processed_targets(...)`, `dataset.y({"y": "scaled"})` | `{"y_processing": ...}` in the recipe. `y()` gives the values of the user, and the numbers of the classes |
| `dataset.add_tag`, `has_tag`, `tag_info` | `dataset.set_tag(name, ids, values)`, `get_tag(name)` and `tags`. `remove_tag(name)` stays |
| `dataset.x({"partition": "train", "tag_filters": {"score": "> 0.5"}})` | The tag beside the other entries: `dataset.x({"partition": "train", "score": "> 0.5"})`. The conditions are those of 1.10, for the metadata columns too |
| `dataset.is_multi_source()`, `dataset.num_folds` | `dataset.n_sources > 1`, `len(dataset.folds)` |
| `Targets` of `nirs4all.data.targets`, without a dataset | `nirs4all_io.read_targets(nirs4all_io.target_cells(["b", "a", "b"]))`: the numbers 1, 0, 1, the task and a warning, or `None` |
| `Metadata` of `nirs4all.data.metadata`, `.get([2, 0, 2])` | `dataset.metadata()` is a pandas table: `dataset.metadata().iloc[[2, 0, 2]]` |
| `BinningCalculator.bin_continuous_targets(y, 3, "equal_width")`, `"quantile"` | `pandas.cut(y, 3, labels=False, retbins=True)`, `pandas.qcut(y, 3, labels=False, retbins=True)`: the class of each value and the edges. With equal quantiles, 1.10 took equal widths, and `qcut` stops |
| `nirs4all.utils.header_units`: `parse_numeric_headers`, `get_x_values_and_label` | `nirs4all_io.band_positions(["852.78_nm", "860_nm"])` gives `[852.78, 860.0]`, or `None` for names that are no numbers. `dataset.header_unit()` has the unit |
| `FitInfluencePolicy`, `resolve_fit_influence` in your own code | With `ids = pandas.Series(sample_ids)` and `counts = ids.map(ids.value_counts())`, the weights are `1 / counts`. For a model without weights, repeat the rows so that each unit has the same number of them, and each scan of a unit too: `numpy.repeat(numpy.arange(len(ids)), numpy.lcm.reduce(counts) // counts)` |
| `x`, `y` or `metadata` with `include_excluded` | Remove it: a dataset has no excluded rows. The step `exclude` leaves rows out of the training of a run |
| `dataset.has_nan`, `nan_summary`, `describe()`, `content_hash()` | `np.isnan(dataset.x()).any()`. `str(dataset)` gives the range, the mean, the standard deviation and the number of missing cells of the spectra and the targets. `content_hash` has no replacement |
| `short_preprocessings_str()` of a dataset | No replacement: a dataset has no list of preprocessings. The recipe has it |
| `mark_excluded` with a reason, `mark_included`, `get_excluded_samples`, `get_exclusion_summary`, `reset_exclusions` | The step `exclude` leaves rows out of the training. To keep a reason for later, write it in a tag: `dataset.set_tag("outlier", ids, ["high residual"] * len(ids))` |
| `add_samples` with `group`, `branch` or another key beside `partition` and `sample`, which did nothing visible | Refused. Give these columns with `add_metadata` |
| `SignalType.from_string("A")`, `SignalType.is_percent` and the like | `normalize_signal_type("A")`, and a comparison with `SignalType.REFLECTANCE_PERCENT` |
| `HeaderUnit`, `FeatureLayout`, `FeatureSource` | The texts `"nm"` and `"cm-1"`. The other two have no replacement |
| `unsafe` in `merge`, `keep_in_oof` in `exclude` | Remove them |
| `"cascade_to_augmented": False` in `exclude` | Remove it. The copies of an excluded row never train |
| `RepetitionConfig`, `MergeConfig`, `SourceMergeConfig` and the other classes of `nirs4all.operators.data` | A dictionary with the same options: `{"rep_to_sources": {"column": "plant", "on_unequal": "drop"}}`, `{"merge": "features"}` |
| `fit_on_all` | No replacement: every step learns from the training rows of its fold |
| `sample` in `finetune_params` | `sampler` |
| `use_all_partitions` in `refit_params` | Remove it: the final model learns from every training row |
| `"sampler": "auto"` without `engine`, on lists of values: it tried each value once | `"sampler": "grid"`. `n4m` is now the default engine, and its `auto` is `tpe`, which can try a value twice and miss another one |
| `"sampler": "binary"` | The name still works and is the `"ternary"` search of n4m, which compares two values between the bounds and can try other values than 1.10 did |
| `force_params` with `"sampler": "grid"` | Remove it: the grid tries every value when `n_trials` is at least their number. For a first trial of your choice, add `"engine": "optuna"` |
| `sampler` or another `n_trials` beside `phases` | Remove them: each phase has its own `sampler` and `n_trials` |
| `direction` against the metric, such as `"maximize"` with `"rmse"` | Remove it: the metric gives the direction |
| `"eval_mode": "robust_best"` in `finetune_params` | `"best"` |
| `"engine": "grid"`, `"native"` or `"dagml"` in `finetune_params`, and `{"_range_": [2, 6, 2]}` in its `model_params` | `"sampler": "grid"` and the values: `{"sampler": "grid", "n_trials": 3, "model_params": {"n_components": [2, 4, 6]}}` |
| `n_jobs` in `finetune_params` | `n_jobs` of `run`: the workers share the folds, and the trials of one search follow each other |
| `MultimodalRegressor(..., fusion="intermediate")` with a Torch module or factory that reads its inputs by their names | An estimator with both parts: see [below](#one-torch-network-on-several-sources) |
| `"warm_start_fold": "best"`, `"last"` or `"fold_1"` | The name of a fold: `"fold0"`, `"fold1"` |
| `"approach": "individual"` in `finetune_params` | `"grouped"`, the default, or `"single"`. Each outer fold always has its own search |
| `row["id"]`, `row["branch_id"]`, `row["metadata"]` | `row["variant_id"]`, `row["branch_name"]`, and `sample_ids` to join your own columns |
| `fold_id` `"0"`, `"1"` | `"fold0"`, `"fold1"` |
| `GroupedSplitterWrapper(KFold(5))` | `{"split": KFold(5), "group_by": "batch"}`. A group is the mean of its rows. `aggregation="median"` becomes `"group_features": "median"`, and `y_aggregation="mode"` becomes `"group_target": "mode"`, always beside `group_by`: `{"split": StratifiedKFold(3), "group_by": "sample_id", "group_target": "mode"}` |
| `"target_policy": "per_target"` in a `by_source` branch | One run for each target. A model learns from the samples that have a value in each target |
| Two splitters with a model after each, in one recipe | One recipe for each splitter: `nirs4all.run([[split_1, model_1], [split_2, model_2]], data)` |
| `StandardScaler()` before a transfer method such as `DIPLS` or `DS` | `roles.StandardScale()` of n4m, which also scales the reference spectra, with the training rows of each fold. A step that Python runs is refused there |
| A splitter that reads the spectra, as `SPXY`, after a `by_metadata` branch | The splitter before the branch. It then reads the spectra without the steps of the branch |
| A residual model after a stack or a `gate` on few rows, which got more inner folds by itself | The number of inner folds beside the steps: `{"steps": [...], "inner_cv": {"kind": "kfold", "n_splits": 5}}` |
| `VGG`, `Inception`, `ResNetv2` and `SEResNet` from `nirs4all.operators.models.tensorflow.legacy` | The same classes from `tensorflow.vgg`, `tensorflow.inception`, `tensorflow.resnet_v2` and `tensorflow.se_resnet` in `nirs4all.operators.models` |
| `FCKPLS(n)`, `FractionalConvFeaturizer` | `StandardScaler()`, `roles.FCKStaticTransformer(kernel_size=15, alphas=[0, 0.5, 1, 1.5, 2], sigmas=[1], sigma=2, mode="constant")`, then `PLSRegression(n)`. Same predictions |
| `FCKPLS(kernel_type="grunwald")` | No replacement. Its filters of the orders 0.5 and 1.5 had wrong signs |
| `FCKPLS(backend="jax")` | Remove it: JAX only computed the convolutions |
| `FlattenPreprocessing()` | Remove it: a model that reads a table gets the views of `feature_augmentation` side by side. For a 3-D array, `X.reshape(len(X), -1)` |
| `nicon_set()`, `decon_set()`, `small_set()` and the other functions of `nirs4all.operators.transforms.presets` | Write the list in the recipe: `{"_or_": [roles.SNV(), roles.MSC(), [roles.SNV(), roles.Detrend()]]}`. The lists stay in the tag `1.10.0` of the repository |
| `copy` in `PyBaselineCorrection` | Remove it: `transform` never changes its input |
| `reason` in `MetadataFilter`, `CompositeFilter` and `SampleFilter`, and `exclusion_reason` | Remove it. `tag_name` names the flag of a `tag` step, and the warning of a run counts the rows that `exclude` removes |
| `get_excluded_indices`, `get_kept_indices`, `get_filter_stats` and `transform` of a filter | `mask = rule.fit(X_train, y_train).get_mask(X, y)`: `np.flatnonzero(~mask)`, `np.flatnonzero(mask)`, `mask.mean()`. A `MetadataFilter` needs the columns: `get_mask(X, y, metadata={"site": sites})` |
| `FilteringReportGenerator(dataset).create_report(filters=[...], ...)` | The same mask for each filter, `mask = rule.fit(X_train, y_train).get_mask(X, y)`: `names[~mask]` are the names of the excluded samples, and `(~mask).sum()` is their number |

Each model that you write has a final model: models one after the other, and the model of each source of a `by_source`
branch. Of the variants of one model (a sweep, a choice), only the best has one. `refit={"top_k": 3}` adds the three best
of the whole recipe.

### One Torch network on several sources

With `fusion="intermediate"`, the model gets one matrix for each source, in the order of `transformers`. Put the encoders and
the training loop in an estimator, and give an image or a series as its columns, which its encoder shapes again:

```python
import numpy as np
import nirs4all
import torch
from sklearn.preprocessing import StandardScaler
from nirs4all.operators.models import MultimodalRegressor
from sklearn.base import BaseEstimator, RegressorMixin

class TwoEncoders(RegressorMixin, BaseEstimator):
    def __init__(self, epochs=200):
        self.epochs = epochs

    def fit(self, blocks, y):
        self.encoders_ = torch.nn.ModuleList(torch.nn.Linear(block.shape[1], 4) for block in blocks)
        self.head_ = torch.nn.Linear(4 * len(blocks), 1)
        optimizer = torch.optim.Adam([*self.encoders_.parameters(), *self.head_.parameters()], 0.02)
        target = torch.as_tensor(np.asarray(y), dtype=torch.float32).reshape(-1, 1)
        for _ in range(self.epochs):
            optimizer.zero_grad()
            torch.nn.functional.mse_loss(self.forward(blocks), target).backward()
            optimizer.step()
        return self

    def forward(self, blocks):
        parts = [encoder(torch.as_tensor(block, dtype=torch.float32)) for encoder, block in zip(self.encoders_, blocks)]
        return self.head_(torch.tanh(torch.cat(parts, dim=1)))

    def predict(self, blocks):
        return self.forward(blocks).detach().numpy()

model = MultimodalRegressor({"nir": StandardScaler(), "image": None}, TwoEncoders(), fusion="intermediate")
```

Core sets the seed of Torch before each fit. The `.n4a` file keeps the network, and new samples can give their sources in
another order.

### Results, rows and trained models

| 1.10 | 1.11 |
| --- | --- |
| `result.best_final` | `result.final` |
| `result.get("best_rmse")` and other uses of a result as a mapping | The attribute: `result.best_rmse`. A row such as `result.best` is still a mapping |
| `result.per_dataset["corn"]["run_predictions"]` | `result.per_dataset["corn"]` is a result, with `top`, `best` and `predictions` |
| `result.models["Ridge"].cv_score`, `.cv_entry`, `.final_entry` | `result.models["Ridge"]["cv_score"]`, `["cv_entry"]`, `["final_entry"]`. The name is the key: `for name, entry in result.models.items()`. The class `ModelRefitResult` is gone |
| `result.models` was empty with `refit=False` | It has each model of the cross-validation. `entry["final_entry"] is None` says that no final model was trained |
| `RunResult(predictions, per_dataset)` | `nirs4all.run` makes the result. For its type: `from nirs4all import RunResult` in place of `nirs4all.api.result` |
| The partition `prediction` in the workspace: the predictions of the rows without a target | Ask each final model for them. With `absent = np.flatnonzero(np.isnan(y))` and `names`, the array of the sample names: `[nirs4all.predict(row, X[absent], sample_ids=names[absent]) for row in result.top(None, score_scope="refit")]` |
| `result.per_dataset["corn"]["target_missing"]`: the rows without a target | `np.flatnonzero(np.isnan(y))`. `result.warnings` gives their number |
| `result.tuning_result`, `tuning_id` | `result.searches`: one mapping for each search, with its `trials` |
| `result.export(path, source=row)` with the row of a base model of a stack | The same call. The file keeps the complete recipe, and answers with this base model |
| `predict(row, X)` or `export(path, source=row)` with the row of one fold of several (`fold0`), which gave the final model | The row `final` or `avg` of this pipeline, as `result.cv_best`: `nirs4all.predict(result.cv_best, X)`. The row of one fold is refused, since a run keeps no model of a single fold |
| `result.artifacts_path` | The same name. It is the folder of the workspace |
| `run(..., save_artifacts=False)`, which kept the scores and the predictions in the workspace | It writes nothing now. `run(..., refit=False)` keeps the scores and the predictions, without a model |
| `N4A_NATIVE_RESULTS=1` | `run(..., results_path="nirs4all_results")` |
| `score_set.json`, `predictions.parquet` and `manifest.json` in each folder of `results_path` | The same names in its folder `results`. `model.n4a` beside it replaces `artifacts` |
| `result.export(path, format="n4a")` | `result.export("model.n4a")`: a model has this format only |
| `predict(data=X, chain_id=run_id, workspace_path=path, trust_host_state=True)` | `open_workspace(path).export_model(run_id, "model.n4a")`, then `nirs4all.predict("model.n4a", X)` |
| `prediction.metadata["phase"]`, `["training_performed"]` | Removed: `predict` never trains. Without targets, the key `scores` is not there: `prediction.metadata.get("scores")` |
| The rows of a stack or of a late fusion, one for each branch | One row for each fold, with `row["branch_name"]` `None`. The models of the branches keep their rows, so filter with `row["branch_name"] is None`. `result.export(path, source=row)` takes such a row of the fold `final` |
| `result.execution_lane`, `to_rt_result()`, `detach()` | Removed |
| `result.native_execution_claim`, `native_execution_is_live` | Removed. `result.execution_engine` is `"dag-ml"` for every run |
| `run(..., terminal_predict={"X": X_new, "sample_ids": names})` | `nirs4all.predict(result, {"X": X_new, "sample_ids": names})` after the run: the final model predicts, without a new fit |
| `result.report()` with a line for the specimens | The report scores the scans. The rows by specimen are `result.predictions.filter_predictions(partition="test", fold_id="final_agg")` for the final models, and `avg_agg` for the mean of the folds |
| `score_summary(by_repetition="leaf")` | `chart("branch_summary", result, by_repetition="leaf", scope="cv")`, or `result.top(None, score_scope="folds", by_repetition="leaf")` for one row for each fold |
| `result.validate(nan_threshold=...)`, `check_nan_metrics`, `check_empty` | `result.validate()`. It has the option `raise_on_failure` only |
| `feature_lineage`, `get_feature_lineage`, `lineage_warning`, `explanation_level`, the `relation_...` manifests | `row["steps"]` lists the steps of a model. The other records have no replacement |
| `top(3, group_by="branch_name")` gave a mapping | It gives one list, with up to three rows for each branch, and `row["rank"]` in its branch. Group it by `row["branch_name"]` |
| `row["branch_name"]` of a row without a branch | The key is always there, and its value is `None`. `row.get("branch_name", "none")` then gives `None`: write `row["branch_name"] or "none"` |
| `row["dataset_name"]` | `row["dataset"]` |
| `row["test_rmse"]`, `row.get("r2")`, `row.get("mae")`, `row.get("accuracy")` | `row["scores"]["test"]["rmse"]`, `row["scores"]["val"]["r2"]` and so on. `row.get` with the old name gives your default value, without an error |
| `row["model_classname"]`, `get_chain_summary(model_class=...)` | `row["params"]["method_id"]`: `python:sklearn.linear_model.Ridge`, or `models.pls.pls_regression` for a method of n4m |
| `result.top(1)[0].eval_score()` | `result.top(1)[0]["scores"]["val"]` or `["test"]`: a dictionary with every score |
| `result.tuning_best_value is None` for a run without a search | It is NaN. `result.searches` is an empty list |
| `Predictions` from `nirs4all.data.predictions` | `nirs4all.Predictions` |
| `predictions.get_similar(model_name="Ridge")` | `result.filter(model_name="Ridge")[0]` |
| `result.final_score is None`, without test rows | `math.isnan(result.final_score)`. `result.final["test_score"]` is `None` |
| `Predictions.from_workspace(path, dataset_name="corn", load_arrays=False)`, `Predictions.from_file(path)` | `open_workspace(path).predictions()`, then `.filter_predictions(dataset="corn", load_arrays=False)`. They stay after the workspace is closed |
| `row["workspace_path"]` | `open_workspace(path).path`. `row["run_id"]` names the run in the workspace |
| `Predictions()`, `add_prediction(...)`, `extend_from_list(rows)` | Read `result.predictions`. For your own rows use a pandas DataFrame and `nirs4all.diagnostics` |
| `predictions.get_best(metric="rmse", fold_id="avg")` | `predictions.top(1, "rmse")[0]`: one row for each model, with all its validation rows. `top(1, "rmse", score_scope="folds")` gives the best single fold |
| `predictions.get_best(...)`, which gave `None` when no row had the filters | `next(iter(predictions.top(1, "rmse", dataset="corn")), None)` |
| `top(5, task_type="classification")` over several runs | `[row for row in result.filter(partition="val", fold_id="avg") if "classification" in row["task_type"]]`. `top` ranks with one metric, so give it the runs of one task |
| `top(3, group_by_fold=True)` | `top(3, score_scope="folds", group_by=["fold_id"])`. For each model in each fold: `group_by=["fold_id", "model_name"]` |
| `top(3, evaluation_scope="sample")`, which counted a sample of the metadata column `physical_sample_id` once | `top(3, by_repetition="physical_sample_id")` |
| `top(3, aggregate_partitions=True)`, then `row["partitions"]["test"]` | The rows of the same model: `{part["partition"]: part for part in result.filter(variant_id=row["variant_id"], model_name=row["model_name"], fold_id=row["fold_id"])}` |
| `top(1, group_by="model_classname")` | `row["params"]["method_id"]` names the class or the method: `best = {}`, then `for row in result.top(100): best.setdefault(row["params"]["method_id"], row)` |
| `top(1, group_by="model_name")` counted `PLS_a` and `pls_a` as one model | Two names are two models. Give both the same name |
| `top(3, group_by="site")` with a word that is no field of the rows gave one group | An error that names the field. Leave `group_by` out for one ranking |
| `row["group_key"]` | `tuple(row[name] for name in ("model_name", "dataset"))`, with the names that `group_by` has |
| `row["pipeline_uid"]` | `(row["run_id"], row["variant_id"])` |
| `row["aggregated"]` | `"aggregation" in row`: a mapping with the column (`by`), the `method` and the number of scans |
| `top(3, rank_metric="accuracy")` of a regression gave an empty list | An error: no row has this metric |
| `predictions.set_repetition_column("lot")`, `predictions.repetition_column` | `dataset.set_repetition("lot")` before the run, or `top(3, by_repetition="lot")` |
| `row["y_proba"]` of a row with `repetition_method="vote"`: the mean probabilities of the scans | A vote has no probabilities. `result.top(1, by_repetition="lot", repetition_method="mean")[0]["y_proba"]` has them, for the same names in `sample_ids` |
| `open_workspace(path).predictions()` gave the newest run first | The oldest run comes first. `workspace.predictions(*[run["run_id"] for run in reversed(workspace.find_runs())])` gives the newest first |
| `store.delete_run(...)` in an open store, after another program saved a run | The call stops with `revision_conflict`. Open the workspace again, look at `find_runs()`, then `remove_run(run_id)` |
| `result.predictions.top(5).save("top.csv")` | `top` gives a list: `pandas.DataFrame(result.predictions.top(5, load_arrays=False)).to_csv("top.csv", index=False, encoding="utf-8")` |
| `row.eval_score(["accuracy", "roc_auc"])` | `row["scores"]["test"]["accuracy"]`, and the same for `"val"` and `"train"`. `roc_auc` is there for a model that gives probabilities |
| `result.export(path)` after `result.close()` | Export before, or keep `run_id = result.run_id`, then `open_workspace(path).export_model(run_id, "model.n4a")` |
| `model_name="PLSRegression"` for `roles.PLSRegression` without a name | `"pls_regression"`, the name of the method. For your own filters, name the model: `{"model": roles.PLSRegression(n_components=5), "name": "PLSRegression"}` |
| `Predictions.merge_predictions(...)` | `open_workspace(path).predictions(run_1, run_2)`: one list for several runs, or for all runs without a name |
| `predictions.get_oof_predictions()`, `filter_by_branch(branch_name="a")` | `predictions.filter_predictions(partition="val")`, which has the rows of the folds (`fold0`, …) and their means (`avg`, `w_avg`), and `filter_predictions(branch_name="a")` |
| `predictions.iter_entries()`, `Predictions.from_parquet(path)` | `predictions.to_dicts()`, `pandas.read_parquet(path)` |
| `Predictions.remove_bottom(...)` | `result.top(n)` gives the best rows. `open_workspace(path).remove_run(run_id)` removes a run from the workspace |
| `Predictions.pred_short_string(row)`, `pred_long_string(row)` | `f"{row['model_name']} {row['metric']} {row['val_score']:.4f}"` |
| `Predictions.aggregate(y_pred, group_ids, y_true=y_true)` on your own arrays | `pandas.DataFrame({"y_pred": y_pred, "y_true": y_true}).groupby(group_ids).mean()`. For the rows of a run, `result.top(1, by_repetition="lot")` |
| `nirs4all.data.reduction`: `ReductionPlan` | `numpy.average(predictions, axis=0, weights=[0.7, 0.3])` for the mean of two models, and `pandas.Series(values).groupby(buckets).median()` for one value for each group |
| `ReducerState`, `fit_scope`, `LeakedReducerStateError` | A model that joins other models is a step of the recipe: `[KFold(5), {"branch": [[PLSRegression(3)], [Ridge()]]}, {"merge": "predictions"}, Ridge()]`. It always learns from the predictions of rows that the models did not learn |
| `Predictions.save_predictions_to_csv(y_true, y_pred, path)` | `pandas.DataFrame({"y_true": y_true, "y_pred": y_pred}).to_csv(path)` |
| `Predictions()` with `add_prediction(...)` and `clear()`, for your own rows | `Predictions` reads the results of runs. Keep your own rows in a list, or in a pandas table |
| `predictions.get_prediction_by_id(id)` | `result.filter(model_name="Ridge", fold_id="final", partition="test")`, with `branch_name` or `variant_id` when several models have this name |
| `analyzer.get_branches()` | `result.predictions.get_unique_values("branch_name")` |
| `predictions.get_entry_partitions(row)` | `result.filter(model_name=row["model_name"], fold_id=row["fold_id"])`: one row for each partition |
| `predictions.get_predictions_by_step(...)`, `get_models_before_step(...)` | `result.filter(...)` and `result.predictions.models()`, with the names of the models |
| `predictions.to_predict_results()` | `result.predictions.to_dicts()`: each row has `y_pred`, `y_true` and the names of its samples |
| `predictions.get_best(...)`, or `None` | `next(iter(predictions.top(1, rank_metric="rmse", score_scope="folds", dataset="wheat")), None)` |
| `predictions.get_partitions()`, `get_folds()` | `predictions.get_unique_values("partition")`, `get_unique_values("fold_id")` |
| `predictions.slice_after(n)` | `open_workspace(path).predictions(run_id)`: the rows of one run |
| `predictions.set_repetition_column("lot")` | `repetition="lot"` in the dataset, or `top(3, by_repetition="lot")` for one answer |
| `predictions.get_configs()` | `predictions.get_unique_values("variant_id")`, or `predictions.models()` with the name and the parameters of each model |
| `predictions.get_predict_result_by_id(id)` | `result.filter(model_name="Ridge", fold_id="final", partition="test")[0]`: the row has `y_pred`, `y_true` and the names of its samples |
| `predictions.mutate_entries(...)` | The results of a run do not change. Change a copy: `predictions.to_dataframe()` |
| The filter `step_idx` of `predictions` | `model_name`, `branch_name` or `variant_id`, which name the model |
| `predictions.flush()`, `compact()`, `clean_dead_links()`, `store_stats()` | Remove them. A workspace writes each run once, and `open_workspace(path).runs()` lists them |
| `predictions.remove_dataset("corn")` | `for run in workspace.find_runs("corn"): workspace.remove_run(run["run_id"])` |
| `PredictionAnalyzer.plot_branch_diagram()` | `chart("pipeline_diagram", result)` |
| `with predictions:` | Remove it. `with open_workspace(path) as workspace:` closes the files |
| `save_artifacts=False` kept the scores and the predictions in the workspace | It writes nothing there. `pandas.DataFrame(result.filter()).to_pickle("run.pkl")` keeps the scores and the predictions of a run without its models |
| A stored model of one source or one branch, by its `chain_id` | `nirs4all.model(workspace, row)` uses the refit of that result row. A run ID alone selects the winner. Use `refit={"top_k": 2}` in `run` to keep the two best pipelines |
| `save_workspace_predict_result`, `load_workspace_predict_result(s)` | `prediction.to_dataframe().to_csv(path)`, then `pandas.read_csv(path)`. The workspace keeps the predictions of its runs: `open_workspace(path).predictions()` |
| `save_workspace_tuning_result`, `load_workspace_tuning_result` | Each run of a workspace keeps its searches: `open_workspace(path).experiment(run_id).view["manifest"]["run"]["searches"]`. `result.searches` has the same mappings, with the `run_id` of each |
| `result.top(5)`, also with `score_scope="all"`, `"mix"`, `"flat"` or `"auto"`, had the final models among its rows | The average of the folds for each candidate. `result.top(5, score_scope="refit")` ranks the final models by their validation score, and with `rank_partition="test"` by their score on the test rows |
| `config_name` of the final model ended with `_refit` | `row["fold_id"] == "final"`. `config_name` is the `variant_id`, the same for the folds and the final model of a variant |
| `query_aggregated_predictions()` of the store, with `model_class` in each row | `result.filter()` or `result.report()`: `model_name` is the name of the model, and `row["params"]["method_id"]` its class, as `python:sklearn.linear_model.Ridge` |
| `best_params` of a variant of `_grid_` or `_or_` in the store | `row["params"]`, such as `{"alpha": 2, ...}`. `best_params` has what a search chose |
| `query_top_aggregated_predictions(metric="rmse")` ranked by the mean of the errors of the folds | `result.top()` ranks by the error of all the validation rows together, which can give another order. For the mean of the folds: `sorted(result.report(), key=lambda row: row["cv_fold_mean"])` |
| A `UserWarning` for a ranking of errors over several datasets | `result.top(1)[0].get("rank_notice")` is the text, or `None`. `result.top(1, group_by=["dataset"])` ranks inside each dataset |
| `best` over runs of one dataset name with other targets, as other classes or other values of the same samples | A `ValueError` with the reason, because their scores do not compare. `result.top()` lists them with a `rank_notice`, and `result.runs[0].best` is the best model of one run |
| `best` over pipelines that do not predict the same rows, as when one target value is missing in one of the runs, compared their scores as they are | The rows that all of them predict give the order, and `rank_notice` has their number. `rank_score_common` is the score on these rows. A pipeline that shares fewer than half of the rows, as one split of 20 % beside `KFold(5)`, is not ranked: `rank_warning` names it, and `result.runs[0].best` is the best model of one run |
| `row["preprocessings"] == "SNV"` for `roles.SNV()` | `"snv"`, the name of the method of n4m |
| `filter_predictions(partition="val")` had the outer folds of a stack | The rows of the inner folds are there too, as `fold0.inner.fold1`. For the outer ones: `[row for row in rows if ".inner." not in row["fold_id"]]` |
| `result.num_predictions` counted the training and test rows of the winner only | It counts those of every variant, in each fold. The number of candidates is `len(result.filter(partition="val", fold_id="avg"))` |
| `best_params` on the rows of the final model only | The row of each fold has the parameters of its own search too. `result.final["best_params"]` has those of the final model |
| `top(..., by_repetition="plot")` with an unknown column, or `by_repetition=True` without a declared one, gave a warning and the rows of the scans | An error that names the columns of the metadata |
| Two models one after the other in a recipe were two runs of a workspace | One run. `open_workspace(path).predictions(run_id).filter_predictions(model_name="second")` has the rows of one model |
| An error when a workspace cannot store a run | `run` returns the result, and `result.warnings` says that the run is not saved. `result.export("model.n4a")` still works |
| `predict(..., save_to_workspace=True)` | `prediction.to_dataframe().to_csv(path)`, with the names of the samples. Add a column for the model file |
| `workspace_chain_snapshot(...)` | `open_workspace(path).experiment(run_id).view["manifest"]["run"]["recipe"]["dsl"]["pipeline"]`: the list of steps, which `nirs4all.run` reads |
| `retrain(model, (X, y), mode="full")` of a recipe with `group_by` | The new rows need this column: `{"X": X, "y": y, "metadata": table}` |
| `result.best_score`, `best_rmse` of a run with `engine="native"`: the validation score | The score on the test rows, NaN without test rows. `result.cv_best_score` and `result.cv_best["scores"]["val"]["rmse"]` have the validation score |
| `result.selection`, `result.best_mae` | `result.cv_best["metric"]`, `result.cv_best["partition"]` and `result.cv_best["scores"]["val"]["mae"]` |
| `predict(data=X, session=s)` | `s.predict(X)` |
| `session.predict(dataset=d)`, `session.retrain(dataset=d, ...)` | `session.predict(data=d)`, `session.retrain(data=d, ...)` |
| `predict(chain_id=..., workspace_path="ws", data=X, trust_host_state=True)` | `open_workspace("ws").export_model(row, "model.n4a")`, then `predict("model.n4a", X)` |
| `explain(result, X, session=s)` | `explain(result, X)`: the model decides everything that a session gave |
| `run(recipe, data, session=s)` trained the session, and refused another recipe | It takes only the options of `s`. `s.run(data)` trains the model of the session |
| `retrain(model, data, mode="transfer")` gave a result with scores | It gives the new model, fitted once on all the rows. Predict rows that it did not see and compare them with their targets, or `model.export("model.n4a")` |
| `retrain(..., name="2027")` | The name of the data: `SpectroDataset("2027")`, or `name:` in the dataset file. `result.per_dataset` has this key |
| `verbose`, `save_artifacts` of `retrain` | Remove them: `retrain` prints nothing, and gives a model that you `export` |
| `retrain(..., results_path="new")` | `retrain(model, data).export("new.n4a")` |
| `predict("model.n4a", X, output="output:nir")` of a file with a model for each source or branch | `predict(nirs4all.model("model.n4a", row), X)` with the row of this model in `result.filter(fold_id="final")` |
| `verbose`, `name`, `workspace_path`, `all_predictions` of `predict` | Remove them: `predict` prints nothing, writes nothing, and answers with one model |
| `PredictResult(..., preprocessing_steps=[...])` | Remove it. `result.best["steps"]` lists the steps of a model |
| `ExplainResult(shap_values=..., feature_names=...)`, `explanation.shap_values` | `nirs4all.explain` makes the object. Its numbers are `explanation.values` |
| The files `summary.html` and `provenance.json` of `explain(..., output_dir=...)` | `explanation_v1.json` has the method, its settings and the groups of columns. `shap_values.csv` and `input_features.csv` stay |
| `prediction.metadata["archive_path"]`, `["engine"]`, `["execution_profile"]`, `["archive_fingerprint"]` and the description of the predictor | `prediction.model_name`. Keep the path yourself: `prediction.metadata["archive"] = "model.n4a"` |
| `prediction.metadata["target_domain"]` | `prediction.metadata["cut_points"]`: the points that cut each target into classes, keyed by target name for several learned cuts. `prediction.scoring_targets(y)` matches DataFrame columns by name |
| `methods_library_path=` of `run`, `predict` and `load_session` | The variable `N4M_LIBRARY_PATH`, set before Python starts: one library for the training and the predictions |
| `run(..., source_id=..., native_profile=..., embed_training_record=True)` | Remove them. `run(recipe, dataset)` and `result.export("model.n4a")` write the file |
| `session.status` | `session.is_trained` |
| `PredictResult(y_pred, metadata, positions, "Ridge")` | Write the names: `PredictResult(y_pred, sample_ids=names, model_name="Ridge")` |
| `sample_indices` of a `PredictResult`, `to_dataframe(include_indices=True)` | `prediction.to_dataframe().assign(sample_index=positions)`. The rows of a run keep `row["sample_indices"]` |
| `prediction.preprocessing_steps` | `result.best["preprocessings"]`, a text, or `result.best["steps"]`, one mapping for each step |
| `prediction.calibration_replay_source` | Remove it. Keep the path of the file with the prediction: `PredictResult(y_pred, metadata={"calibration": "model.n4a"})` |
| `PredictResult.from_prediction_record(record)` | `PredictResult(row["y_pred"], sample_ids=list(row["sample_ids"]))`. A row that was read with `load_arrays=False` has no `y_pred`, and gives a `KeyError` |
| `ExplainResult(shap_values=values, ...)` | `ExplainResult(values=values, feature_names=names, base_value=0.0, explanation={})`. The names are necessary: `[f"feature_{i}" for i in range(values.shape[1])]` gives those of 1.10 |
| `retrain(..., mode="transfer", new_model=model, plugin="nirs4all-python-library")` | The same call without `plugin` |
| `session.history`, `session.workspace_path` | Keep the results in a list. `session.options` has the options |
| `NIRSPipeline.from_result(result, fold=1)`, `set_params(fold=1)` | Remove `fold`: a run keeps no model of a single fold. `source` takes the row `final` of any model of the run |
| `NIRSPipeline.is_fitted_` | `sklearn.utils.validation.check_is_fitted(model)` |
| `NIRSPipeline.model_`, `shap_model` | `joblib.load(result.export_model("model.joblib"))`: the fitted object of the last model, without the steps before it. For a `MultimodalRegressor`, `list(model.transformers)` gives its sources in their order |
| `NIRSPipeline.preprocessing_chain`, `model_step_index` | `result.best["preprocessings"]` and `result.best["steps"]` |
| `NIRSPipeline.get_transformers()` | The same name. It gives one dictionary for each step, not a pair: `name`, `operator`, `params`, and in `fitted` the fitted object when Python runs the step, else `None` |
| `NIRSPipeline.transform(X)` | The same name. `nirs4all.transform(model, data, "snv")` also gives the rows after one step, with the names and the wavelengths of the columns, and one table for each branch or each model of a stack |
| `NIRSPipeline.fold_weights`, `n_folds` | The rows `fold0`, `fold1`... of `result.filter(partition="val")`, with their `val_score`. `result.filter(partition="train", fold_id="w_avg")[0]["weights"]` gives the weight of each fold |
| `NIRSPipeline.from_result(result, fold=1)` and `fold=` of the constructor | Remove it: a run keeps the final models, and none of a fold. `NIRSPipeline.from_result(result, row)` takes the final model of another row |
| `NIRSPipeline(...).is_fitted_` | `sklearn.utils.validation.check_is_fitted(model)`, which raises a `NotFittedError` without a model |
| `except RuntimeError` around `predict` or `predict_proba` of an adapter without a model | `except ValueError`. A classifier that knows no classes raises an `AttributeError` for `classes_` |

### Classes and functions that left

| 1.10 | 1.11 |
| --- | --- |
| `MetaModel(finetune_space=...)` | `{"model": MetaModel(Ridge()), "finetune_params": {"n_trials": 20, "model_params": {"alpha": (0.001, 100.0)}}}`. Each fold searches on the out-of-fold predictions of its own training rows |
| `ResidualModel(finetune_space=...)` | The choices in the recipe: `{"residual": {"base": PLSRegression(3), "learner": {"_or_": [Ridge(0.1), Ridge(10.0)]}}}`. The validation score of the complete model chooses |
| `CoverageStrategy`, and `coverage_strategy`, `min_coverage_ratio` in `StackingConfig` | Remove them: each training row has a prediction of every model of a stack |
| A stack of sources with independent units refused each learned step without sample weights, such as `MinMaxScaler()` | The step fits without weights when each unit of the fit has the same number of rows. Otherwise the run stops, as before |
| `NativeTuning(engine=..., space=...)` | `tuning={"space": {"model.alpha": [0.1, 1]}, "metric": "rmse", "n_trials": 20}`: a mapping with the same names, without `workspace_tuning_id` |
| `TuningScoreData(X=..., y=...)`, `TuningWinner(X=..., y_true=...)` | `"score_data": {"X": ..., "y": ...}` in `tuning`. The mapping keeps a metadata name with spaces at its ends and a cell that is no JSON value, as in 1.10; `TuningScoreData` refused both. The rows that score the final model are the test rows of the dataset: `(X, y, {"train": rows, "test": rows})` |
| `X_score`, `y_score`, `score_sample_ids`, `score_groups`, `score_metadata`, `score_metric` | `tuning={"metric": "mae", "score_data": {"X": ..., "y": ..., "sample_ids": ..., "groups": ..., "metadata": ...}}` |
| A search without `score_data` was refused | It scores each choice on the folds of the recipe. With `score_data`, the recipe has no splitter. The two can choose different parameters |
| `workspace_metadata` in `tuning` | Remove it. The workspace keeps the search with its run: keep your notes with `result.run_id` |
| `resume=True` with other score rows gave the saved search | Refused: the rows are not those of the saved trials. Read the old search in `result.searches` of its run, and give another `study_name` to the new one. A study without a file starts from its first trial |
| The calibration in the diagnostics of a trial | Each trial has its `params` and its `score`. The intervals of a trial are not kept: `nirs4all.calibrate` makes those of the final model |
| `TuningCalibration`, `TuningConformalScoreCalibration`, the metric `conformal_mean_width` | `tuning={"metric": "conformal_mean_width", "coverage": 0.9, "calibration_data": {"X": ..., "y": ...}, "space": ...}`. The metrics that are not a width also need `"score_data": {"X": ..., "y": ...}`. `coverage` was `conformal_coverage`, and `calibration_data` was `conformal_calibration` inside `score_data`. The seven metrics keep their names. Then `nirs4all.calibrate` the final model with other rows |
| `run({"dataset": data, "selector": {...}}, tuning=...)` and `(X, y, sample_ids, groups, metadata)` for the training rows of a search | A dataset of `run`: `{"X": X, "y": y, "sample_ids": names, "groups": labels}`, or a dataset with the training rows only. `score_data` and `calibration_data` take both forms |
| `MultimodalTuningStopped` | `nirs4all.api.core_tuning.SearchStopped` |
| `tune_single_estimator(model, X, y, tuning, X_score=..., y_score=...)` | `nirs4all.run(model, (X, y), tuning={..., "score_data": {"X": ..., "y": ...}})` |
| `OrderedSearchSpaceSpec`, `SearchSpaceParameter`, `ParameterPatch` | The mapping `space`: `{"ridge.alpha": [0.1, 1.0]}` |
| `TrialResult` | A mapping of `result.searches[0]["trials"]`, with `params`, `score` and `status` |
| `TuningPassthrough()` in `space`, to try a recipe without a step | `"passthrough"`: `{"scale": [StandardScaler(), "passthrough"]}` |
| `include_augmented` of `TuningScoreData` | Remove it. Give the measured rows only: `"score_data": {"X": ..., "y": ...}` |
| `inspect_tuning_space(tuning)` | `nirs4all.generate(space)`: the choices, one entry for each |
| `tune_native`, `resume_native_tuning`, `load_native_tuning` | Use `nirs4all.run` with `tuning` and a search checkpoint |
| `get_metric_info("rmse")`, `is_higher_better("rmse")`, `is_better_score(...)` | `nirs4all.get_keyword_registry()` lists each metric, with `"metric"` as its place, and says whether the lowest or the highest value is the best. `result.compare(...)` says which of two rows is `better`, and `top` ranks in the right direction |
| `push_results`, `push_archive`, `fetch_archive`, `pull_scores`, `pull_public_scores` | The same names and arguments in `nirs4all_providers.server`, with `pip install nirs4all-providers "nirs4all-server[client]"` |
| `backend` in `MultimodalRegressor` and `MultimodalClassifier` | Remove it. The model that you give decides the library |
| `DataProvider(generate_view=...)` in a run | Refused: a run reads the rows of a provider once. Leave `generate_view` out |
| `TORCH_AVAILABLE`, `TF_AVAILABLE`, `JAX_AVAILABLE` of `nirs4all.utils.backend` | `is_available("torch")`, `is_available("tensorflow")`, `is_available("jax")` of `nirs4all.utils` |
| `require_backend("torch", "my model")`, `BackendNotAvailableError` | `if not is_available("torch"): raise ImportError("my model needs torch")`, with `is_available` of `nirs4all.utils` |
| `get_backend_info()` | `{name: is_available(name) for name in ("tensorflow", "torch", "jax", "optuna", "shap")}` |
| `get_axis_label`, `get_x_values_and_label`, `should_invert_x_axis`, `apply_x_axis_limits` of `nirs4all.utils` | `panel, = chart("spectra", dataset=dataset).description["panels"]`: `panel["x"]` has the `label`, the `unit` and `reversed`, and `panel["series"][0]["x"]` the positions of the bands |
| `nirs4all.TuningPassthrough()` | The text `"passthrough"` among the choices of a step: `tuning={"space": {"scaler": [StandardScaler(), "passthrough"], "model.alpha": [0.1, 1.0]}}` |
| `branches.NIR.1.alpha` in `tuning`, a step of a stack by its place | Name the steps: `{"name": "nir", "model": Ridge()}` in the branch, then `"nir.alpha"`. A final model that is searched needs a name too |
| `nirs4all.utils.memory`, such as `get_process_rss_mb()` | `psutil.Process().memory_info().rss / 2**20`, with the package `psutil` |
| `CacheConfig` | Remove it |
| `nirs4all.utils.hashing.compute_data_hash(X)` | `hashlib.sha256(X.tobytes(order="C")).hexdigest()`: the same text for one array of numbers |
| `dataset.get_dataset_metadata()` | The attributes `name`, `num_samples`, `num_features`, `n_sources` and `task_type`, and `dataset.y({})` for the statistics of the targets |
| `dataset.header_unit_recorded()` | `dataset.header_unit() is not None` |
| `dataset.update_features(...)` | Make the new dataset with `nirs4all.dataset` |
| `dataset.get_merged_features(...)` | `nirs4all.transform(result, data, step=...)`: the data after a fitted step |
| `dataset.set_source_path(...)`, `set_content_hash(...)` | Removed. Keep the reference to your files beside the dataset |
| `nirs4all.api.catalog.procedure_outputs` | `nirs4all.core.procedures.procedure_outputs`, with the same arguments |
| `TransferPreprocessingSelector(preset="balanced")` | The step `{"auto_transfer_preproc": {"preset": "balanced", "preprocessing_spec": [roles.SNV(), roles.MSC()]}}`: see {doc}`/reference/nodes/auto_transfer_preproc` |
| `as_predict_result` in `calibrate` and `predict_calibrated` | Remove it. `calibrate` gives a dictionary and `predict_calibrated` a prediction with its intervals |
| `workspace_result_metadata` in `predict` | Remove it, and keep these notes yourself |
| `result.relation_replay_manifest`, `relation_replay_manifests`, `relation_materialization_manifest` | Removed. Keep the configuration of the sources with the recipe |
| `is_torch_available()`, `is_jax_available()`, `is_keras_available()` of `nirs4all.utils` | `is_available("torch")`, with the name of the library |
| `EnsembleUtils.compute_weighted_average(arrays, scores)`, `combine_fitted_folds(...)` | `numpy.average(arrays, axis=0, weights=weights)` |
| `EnsembleUtils.compute_hard_voting(votes, weights)` | `labels = np.unique(votes)`, then `labels[np.argmax([np.average(np.equal(votes, label), axis=0, weights=weights) for label in labels], axis=0)]` |
| `NAError` of `nirs4all.core.exceptions` | `ValueError`, with the column and the row of the missing value |
| `BranchAnalyzer(...).branch_summary()`, `summary()`, `rank_branches()` | `result.score_summary(by="branch_name")`: count, mean, spread, lowest and highest score of each branch, over the validation folds. For the final models on the test rows, add `partition="test", score_scope="refit"`, and for more metrics `metrics=["rmse", "r2"]` |
| `plot_branch_comparison`, `plot_branch_boxplot` | `chart("branch_summary", result)`, `chart("candlestick", result, x="branch", scope="cv")` |
| `BranchAnalyzer(...).compare(...)`, `pairwise_comparison()` | `result.compare({"branch_name": "a"}, {"branch_name": "b"})`: the difference of the scores on the samples that both rows predict, of the validation or with `partition="test"` of the test. It gives no confidence interval yet |
| `NativeRoleFilter(roles.YOutlierFilter())`, `as_augmenter(roles.Moisture())` | The class of `roles` alone. `tag_name="odd"` becomes the key of the step: `{"tag": {"odd": roles.YOutlierFilter()}}`. `.fit(X_train, y_train).get_mask(X, y)` for a filter, `.augment(X, axis=wavelengths)` for a method of augmentation |
| `as_augmenter(roles.Temperature(temperature_delta=40.0, seed=42))` as a step on every row, or in `concat_transform` | `FunctionTransformer(roles.Temperature(temperature_delta=40.0, seed=42).augment, kw_args={"axis": wavelengths})` of scikit-learn. Same results. For more training rows only, `sample_augmentation` |
| `serialize_component`, `deserialize_component` | Keep the recipe in a JSON or YAML file, or in a workspace with `save_recipe`: see {doc}`/reference/storage` |
| `is_generator_node`, `sample_with_seed`, `batch_iter`, `summarize_configs`, `to_dataframe` of `config.generator` | Removed. `generate_variants(recipe, random_state=1)` gives an ordinary list. For a large recipe, `generate_variants(recipe, start=990, stop=1000)` makes only these variants, and `expand_recipe(recipe, stop=0)["total_count"]` counts them. `pandas.json_normalize(list)` makes a table of it |
| `register_strategy` and `ExpansionStrategy` | Make the choices in Python, and give the list: `{"_or_": [Ridge(alpha) for alpha in my_choices(seed=1)]}` |
| `apply_all_constraints`, `apply_mutex_constraint`, `apply_requires_constraint`, `apply_exclude_constraint` | In a recipe, `_mutex_`, `_requires_` and `_exclude_`. For a list that you have: `[row for row in rows if not {"snv", "msc"} <= set(row)]` |
| `diff_configs`, `print_expansion_tree` of `config.generator` | `nirs4all.expand_recipe(recipe, changes=True)` |
| `register_preset`, `list_presets`, `clear_presets`, `resolve_presets_recursive` | `nirs4all.command("expand_recipe", record={"template": recipe, "presets": {"name": value}})["variants"][0]["value"]` |
| `retrain_preflight(mode)` | Remove it: `retrain` checks before it trains |
| `DagMLTorchEstimator` | The network as a model of the recipe, with its options in `train_params`: see {doc}`/user_guide/models/deep_learning`. Inside `MultimodalRegressor`, a class with `fit` and `predict` around the network, [as below](#one-torch-network-on-several-sources). A search names its parameters `model__lr` |
| `N4mRolePipeline(...)` with one kernel, such as `KernelPLS` | The kernel itself: `kernel.fit(X, y)`, then `kernel.predict(new)` |
| The short names `n4m.PLS`, `n4m.SNV`, `n4m.Ridge`… of a recipe | The method, such as `n4m:models.pls.pls_regression`, in every language, or the Python class `n4m.roles.PLSRegression`. `n4m.Ridge` kept the scale of the bands: write `scale_x: false` |
| `PortableN4MTrainedPipeline.from_json(text)` for a pipeline that R saved as JSON (versions 1 to 7) | Train it again in R or Python and export it as `.n4a`, which every language reads |
| `open_n4a_source` | `nirs4all.inspect_n4a(path)` lists the members |
| The member `pipeline.json` of an `.n4a` | `nirs4all.command("n4a-read", {"archive": path, "member": "recipe.json", "directory": "parts"})` |
| `inspect_n4a(path, include_host_json=True)` | `nirs4all.inspect_n4a(path)["readability"]["manifest"]`: its `schema` and the list `members`. Core checks the bytes without loading a Python object |
| The archive reference of a run, with its identifier and SHA-256 | `view = nirs4all.inspect_n4a(path)`, then `view["readability"]["manifest"]["container_id"]` and `view["readability"]["container_sha256"]` |
| `explain(..., attribution_space="transformed_features")` | Removed. Row explanations use the columns you give. VIP, selectivity ratios and standardized coefficients use the columns entering the model. `nirs4all.transform(result, data)` gives the rows after the steps |
| `RtError` | `nirs4all.UnsupportedRecipe` and `ValueError` |
| `Nirs4AllCalibrationNotImplementedError` | Nothing raises it: `nirs4all.calibrate` takes a model and rows, and an error is a `ValueError` |
| `StepParser`, `ControllerRouter`, `TransformerMixinController`, `capture_dag_trace` | Removed. `chart("pipeline_diagram", result)` draws the steps of a run |
| `nirs4all.runtime.from_native_dir(folder)` | Read the three files: `json.load` for `manifest.json` and `score_set.json`, and `pandas.read_parquet` for `predictions.parquet` |
| `nirs4all.runtime.RtRunRequest(...).to_dict()` | The arguments of `nirs4all.run`: the recipe with its folds, the dataset, and the options. Keep the recipe in a JSON or YAML file and the options in a dictionary |
| `nirs4all.runtime.list_controller_manifests()` | Removed: Core has no list of controllers. `nirs4all.get_keyword_registry()` lists what a recipe can say |
| `ExecutionTrace`, `TraceRecorder`, `PredictionResolver`, `MinimalPipeline` and the other `Minimal...`, `BundleMetadata`, `RunConfig`, `RunSummary`, `RelationReplayManifest`, `execute_training`, `run_host_hpo_search`, `fit_native_pipeline`, `NativeMethods...`, `studio_scientific_job_...`, `..._portable_predictor_archive_v2`, `CONTROLLER_REGISTRY`, `RunStatus`, `get_..._schema`, `..._schema_json` | Removed: the insides of 1.10. `nirs4all.run`, `predict`, `retrain` and `inspect_n4a` do this work |
| `get_keyword_registry()["entries"]`, `keyword_registry_json()` | `nirs4all.get_keyword_registry()` is a list. Each word has `name`, `place`, `status` and `text`. `json.dumps` writes it |
| `generate_run_id()` | Each run has a new `result.run_id`. For another name, `uuid.uuid4().hex` |
| `CONFORMAL_...`, `FINETUNE_...`, `ROBUSTNESS_...`, `TUNING_...` and the types of the same names | Removed. An unknown value stops the run, and the message lists the values |

## What stops at once

### Classes that moved to n4m

These methods now come from `n4m`, which is installed with nirs4all. An old import gives an `ImportError`. Call `fit`
before `transform`, also for SNV and Savitzky-Golay.

Write `from n4m import roles` at the top of your script, then copy the middle column:

| 1.10 | 1.11 | Same values |
| --- | --- | --- |
| `OKLMPLS()` | `roles.KoopmanPLS(n_components=5)`; `featurizer=PolynomialFeaturizer(3)` becomes `feature_map="polynomial", degree=3`, and `RBFFeaturizer(50)` becomes `feature_map="rbf", n_random_features=50` | no: the dynamics of the old class pulled the wrong way, and it could predict worse than a PLS |
| `IdentityFeaturizer()` as a step of a `Pipeline` | `FunctionTransformer()`, from `sklearn.preprocessing` | yes |
| `PolynomialFeaturizer(degree=2)` as a step of a `Pipeline` | `make_union(FunctionTransformer(), FunctionTransformer(np.square))`, with `make_union` from `sklearn.pipeline`: `X` and `X**2` side by side | yes |
| `RBFFeaturizer(20)` as a step | `RBFSampler(n_components=20)`, from `sklearn.kernel_approximation` | no: other draws |
| `StandardNormalVariate()`, `SNV()`, `MethodsSNV()` | `roles.SNV()` | yes |
| `SavitzkyGolay()` | `roles.SavitzkyGolay(window_length=11, polyorder=3, mode="interp")` | yes |
| `SavitzkyGolay(window_length=15, polyorder=2, deriv=1)` | `roles.SavitzkyGolay(window_length=15, polyorder=2, deriv=1, mode="interp")` | yes |
| `savgol(X)` | `roles.SavitzkyGolay(window_length=11, polyorder=3, mode="interp").fit_transform(X)` | yes |
| `IdentityTransformer()` | `FunctionTransformer()`, from `sklearn.preprocessing` | yes |
| `MethodsPLS(n_components=5)` | `roles.PLSRegression(n_components=5, scale_x=True)` | yes |
| `from nirs4all.operators.models import AOMPLSRegressor, POPPLSRegressor` | `roles.AOMPLS()`, `roles.POPPLS()` | with the [old settings](#new-default-settings) |
| `AOMRidgeRegressor()` | `roles.AOMRidgeSuperblock()`. For another `selection`: `AOMRidgeGlobal`, `AOMRidgeActiveSuperblock` or `AOMRidgeMKLSuperblock` | no |
| `AOMRidgePLS()`, `AOMRidgePLSCV()` | `roles.AOMRidgePLSSuperblock(ridge_space="scores")`, and `block_scaling="none"` for the second | no |
| `AOMMultiKernelRidge()` | `roles.AOMRidgeMKLSuperblock(block_scaling="trace")` | no |
| `AOMPLSClassifier()`, `AOMRidgeClassifier()` | `roles.AOMPLSDA()`, `roles.AOMRidgeClassifier()` | no |
| `POPPLSClassifier()` | `roles.AOMPLSDA(selection="per_component")` | no: the old classes could be wrong |
| `SingleChainPLSRidge`, `HardAOMChainPLSRidge`, `SoftAOMChainPLSRidge` | `roles.AOMChainRidgePLS(policy="single")`, `"hard"` or `"soft"` | no |
| `AOMRidgeBlender()`, `AOMRidgeAutoSelector()`, `FastAOMPLSRidge()` | `roles.AOMRidgeBlender()`, or a [recipe to copy](../user_guide/models/aom_models.md#recipes-for-removed-models) | no |

In 1.10.0, a fitted `AOMPLSRegressor` gave `model.result_["selected_operator_index"]` and
`model.result_["operator_scores"]`. In 1.11, after `result = nirs4all.run([roles.AOMPLS()], (X, y))`, read
`entries = nirs4all.results(result, "choices")[0]["entries"]`. It has both keys and `operator_names`.
The index starts at zero. Read the score of operator `i` as `entries["operator_scores"][i][0]`.

The other AOM classes, the operators and their banks have no replacement. Where the last column says "no", train again
and compare the scores. Six points need care:

- Write `window_length`, `polyorder` and `mode` for `roles.SavitzkyGolay`. Its own defaults are 5, 2 and `"mirror"`,
  not those of 1.10.
- `AOMPLSAomlibRegressor` becomes `roles.AOMPLS` too, with `max_components` in place of `n_components`. `run` refuses
  the classes of `n4m.model_selection`.
- The AOM classes of `n4m.roles` take other arguments: `AOMRidgeBlender(outer_cv=4, inner_cv=4)` becomes
  `roles.AOMRidgeBlender(cv=4)`. Remove `use_pipeline_folds_for_aom` from `train_params`: these classes make their own
  folds. The table of {doc}`/reference/models` gives the arguments.
- `StandardNormalVariate(axis=0)` has no equal. `StandardScaler()` of scikit-learn is the usual choice, but it is
  another method: it keeps the mean and deviation of the training rows.
- `roles.SNV` and `roles.SavitzkyGolay` return 64-bit numbers. In a recipe, predictions can then move after the fifth
  digit: an RMSE of 12.03347 became 12.03394 in one example.
- With scikit-learn alone: `make_pipeline` now names the step `snv`, so a search key such as
  `standardnormalvariate__with_std` becomes `snv__with_std`. `set_params(axis=...)` and `set_params(copy=...)` are refused.
  For a 3-D array, `SavitzkyGolay` needs `X.reshape(-1, X.shape[-1])`.

### Prediction intervals

`nirs4all.calibrate` now takes the model and the labelled rows that calibrate it, and
`nirs4all.predict_calibrated` gives the intervals of new samples:

```python
calibration = nirs4all.calibrate(
    "model.n4a", {"X": X_cal, "y": y_cal, "sample_ids": cal_names}, coverages=[0.8, 0.9])
prediction = nirs4all.predict("model.n4a", {"X": X_new, "sample_ids": new_names})
result = nirs4all.predict_calibrated(calibration, prediction)
result.interval(0.9).lower, result.interval(0.9).upper
```

| 1.10 | 1.11 |
| --- | --- |
| `calibrate(y_true=y, y_pred_calibration=p, calibration_sample_ids=ids, ...)` | `calibrate_predictions(y, p, ids, coverages=0.9)` |
| `calibrate(..., y_pred=new, prediction_sample_ids=new_ids)` | `predict_calibrated(calibration, new, new_ids)` |
| `calibrate({"dataset": d, "selector": s, "predictor_bundle": "model.n4a"})` | `calibrate("model.n4a", d, selector=s)` |
| `ConformalCalibrationData(y_true=..., y_pred=..., sample_ids=..., groups=...)` | The arguments of `calibrate_predictions`. For a dataset, the mapping `{"X": X, "y": y, "sample_ids": names, "groups": groups, "metadata": {"site": sites}}` of `calibrate` |
| `coverage=0.9`, `multi_target="joint_max"` | `coverages=0.9`, `multi_target_policy="joint_max"` |
| `calibration_groups=g`, `prediction_groups=g` | `groups={"site": g}` with `group_by="site"` in both calls |
| The groups `1`, `1.0` and `"1"`, which were refused together | They are one group: write other names for sites that are not the same |
| Names of samples that are no texts were refused | `calibrate` and `PredictResult` turn them into texts, so `7` is the sample `"7"`. `calibrate_predictions` still needs texts |
| `attach_calibrated_result_to_bundle(...)`, `bundle_path=` | `calibrate("model.n4a", data, archive="calibrated.n4a")`, then `predict_calibrated("calibrated.n4a", ...)` |
| `export_calibrated_result(result, path)`, `load_calibrated_result(path)` | The same `calibrate(..., archive="calibrated.n4a")`. A calibration alone is a dictionary: `json.dump` and `json.load` |
| `predict("calibrated.n4a", data, coverage=0.9)` | `predict_calibrated("calibrated.n4a", predict("calibrated.n4a", data))` |
| `conformal_metrics(result, y_true=y)[0.9].observed_coverage` | `conformal_metrics(result, y)[0]["unit_coverage"]` |
| Infinite intervals when there are too few samples, for example two samples for a coverage of 0.95 | An error. `calibrate(..., small_sample_policy="unbounded")` gives the infinite intervals |
| `workspace_path="ws"`, `workspace_name`, `workspace_conformal_id="a"`, `store_path`, `overwrite_store` | `save_workspace_calibrated_result("ws", calibration, conformal_id="a")` |
| `load_workspace_calibrated_predict_result(...)` | `predict_calibrated(load_workspace_calibrated_result("ws", "a"), y_pred, ids)` |
| A dataset without `selector` was refused | All its partitions calibrate, the training rows too. Write `selector={"partition": "test"}` |
| Predictions that you have, with a dataset and a `selector` | `s = {"partition": "test"}`, then `calibrate_predictions(d.y(s), y_pred, d.metadata_column("sample_id", s), coverages=0.9)`, with `y_pred` in the order of these rows |
| A `PredictResult` or its dictionary, with `y_true` | `calibrate_predictions(y, prediction.y_pred, prediction.sample_ids, coverages=0.9)` |
| Two rows with the same `sample_ids` were refused | They are two scans of one sample: one score, the larger error, and one unit in `unit_coverage`. Give two names to two samples |
| `result_metadata=`, `calibration_metadata=`, `prediction_metadata=`, `target_name`, `predictor_fingerprint`, `run_id`, `pipeline_id`, `chain_id`, `prediction_id` | `save_workspace_calibrated_result("ws", calibration, metadata={"run_id": result.run_id, "target": "protein"})`. For a prediction, `PredictResult(y_pred, sample_ids=ids, metadata={...})` before `predict_calibrated`, which keeps them |
| `calibrate({"chain_id": ..., "workspace_path": "ws"})` | `open_workspace("ws").export_model(row, "model.n4a")`, then `calibrate("model.n4a", data)` |
| `load_workspace_calibrated_result("ws", fingerprint)` | The identifier that `save_workspace_calibrated_result` returned |
| The metadata of each calibration sample in the result | The calibration keeps their names in `sample_ids`. Keep the other columns in your own table |
| A result with a row `best` in an object of your own | `calibrate(own.best, data)` |
| The scope in `conformal_guarantee_status` | `calibration["options"]`: `multi_target_policy` is `marginal` (each target) or `joint_max` (all targets), and the coverage holds in each group of `group_by` |
| `result.interval(0.9).qhat` | `(interval.upper - interval.lower) / 2`, for each row and target |
| `run(..., tuning=..., calibration=...)` | Run the search, then `calibrate(result, other_rows)` with rows that the search did not see |

The model must not have seen the calibration samples. A result of a run knows its samples. A `.n4a`
file knows them only with the part `samples`: `export("model.n4a", contents=["model", "samples"])`. Core compares names: give them in a `sample_id` column of the metadata, for the run and for the calibration rows. For an estimator, give
`training_ids`. Without names, the calibration says `not checked`, except for rows of the dataset of the run itself.

### Robustness reports

`nirs4all.robustness` now takes the model and the labelled rows, and changes the spectra itself:

```python
report = nirs4all.robustness(
    "model.n4a",
    {"X": X_new, "y": y_new, "sample_ids": names, "metadata": {"site": sites}},
    scenarios=[{"kind": "spectral_offset", "severity": 0.01}, {"kind": "spectral_noise", "severity": 0.02}],
    slice_by="site",
)
nirs4all.robustness_rows(report).to_csv("report.csv", index=False)
```

| 1.10 | 1.11 |
| --- | --- |
| `prediction.robustness(y_true=y, X=X, predictor_bundle="model.n4a", metadata=...)` | `robustness("model.n4a", {"X": X, "y": y, "metadata": ...})` |
| A predictor whose answer depends on earlier calls | With calibration data, `robustness` predicts the calibration rows first. A predictor returning its call count gives 2 on the reference rows and 4 on the first change with `matched_recalibration`, or 3 with `clean_frozen`. |
| `robustness(prediction, y_true=y, predictor=model, X=X)` | `robustness(model, (X, y))` |
| `RobustnessScenarioSpec(kind="spectral_scale", severity=0.03)` | `{"kind": "spectral_scale", "severity": 0.03}` |
| `seed=7` | `random_state=7` for all scenarios or `"random_state": 7` in one scenario |
| the `observed` scenario | `report["reference"]`, always present |
| a prediction that holds intervals | `calibration={"data": (X_cal, y_cal), "coverages": [0.9]}`, or the calibration inside the `.n4a` file |
| `report.save_artifacts(...)`, `to_markdown()`, `save_html()`, `save_parquet()` | `robustness_rows(report)`, then the methods of pandas; `json.dump(report, file)` for the full report |
| `robustness(..., workspace_path="ws", workspace_robustness_id="a")` | `save_workspace_robustness_report("ws", report, robustness_id="a")` |
| `robustness_from_workspace_prediction(...)` | `robustness("model.n4a", data)` with the model that the workspace exports |
| `prediction.robustness_evidence`, `spectral_replay_evidence_status`, `workspace robustness evidence` | Remove them. `robustness` changes the spectra that you give and predicts them again, and refuses a wrong number of columns |
| `distribution="uniform"` in `spectral_noise` | Change the spectra yourself, and compare two reports: `robustness(model, (X + rng.uniform(-0.01, 0.01, X.shape), y))` with `rng = np.random.default_rng(7)` |
| The sample ids in the report | The report has numbers only. Its rows are those of your data, in the same order: keep your `sample_ids` beside it |
| The changes against the reference, and the worst slices | `table = robustness_rows(report)`, then `table["rmse"] - table["rmse"][0]` and `table.nlargest(3, "rmse")`. The first row is the unchanged cohort |
| `run_id` and `conformal_id` of a saved report | `save_workspace_robustness_report("ws", report, metadata={"run_id": result.run_id})`. The workspace does not check these names |
| Reading a report by its fingerprint, and the check of a report read from JSON | Keep the identifier that `save_workspace_robustness_report` returns. A JSON file that you write is not checked |
| The limitations of the guarantee | `report["reference"]["conformal"]["guarantee"]` and `["training_overlap"]`. The guarantee of changed spectra is `invalidated` |

Two severities have another meaning. For `spectral_noise` it is a part of the standard deviation of each spectrum, and
was an absolute value: divide by that standard deviation. A positive `spectral_shift` moves to higher columns: change
its sign. For `prediction_noise` the severity was an absolute value too, and is a part of the standard deviation of the
predictions of each target. `prediction_bias` still adds its severity.

### Synthetic spectra

Version 1.11 removes synthetic spectra and `nirs4all.synthesis`. The new `nirs4all.generate` makes plans from lists of choices. To keep a generated dataset,
write it to files with 1.10. The code stays in the tag `1.10.0` of the repository.

### Reports

Core computes the report table, for all languages.

| 1.10 | 1.11 |
| --- | --- |
| `result.top(1)[0].summary()` | `result.report()`: one dictionary for each model. `pandas.DataFrame(result.report())` prints it as a table |
| `nirs4all.visualization.reports.TabReportManager` | `result.report()`, or `open_workspace(path).predictions().report()` |
| `nirs4all.visualization.naming` | `names` in each row of `result.report()` |
| `PredictionAnalyzer.generate_report(...)` | `result.report()` for the table, and `chart(...).save("chart.svg")` for each chart |
| `BranchSummary.to_latex()`, `to_markdown()` | `pandas.json_normalize(result.score_summary()).to_latex()`, `to_markdown()`. pandas needs `jinja2` for the first and `tabulate` for the second |

### Charts

Core computes and draws the charts, for all languages. {doc}`/user_guide/visualization/prediction_charts` has the options.
Import `chart` from `nirs4all`.

| 1.10 | 1.11 |
| --- | --- |
| `analyzer.plot_top_k(k=5, rank_metric="rmse")` | `chart("top_models", result, k=5, metric="rmse")` |
| `analyzer.plot_confusion_matrix(k=4)` | `chart("confusion_matrix", result, k=4)` |
| `analyzer.plot_confusion_matrix(aggregate="lot")`: the most frequent class of the scans of a lot | `chart("confusion_matrix", result, by_repetition="lot", repetition_method="vote")`. Without `repetition_method`, the method is that of the run, for every column: the vote when the dataset declares repetitions, else the class with the largest mean probability |
| `analyzer.plot_histogram(display_metric="r2")` | `chart("score_distribution", result, metric="r2")` |
| `analyzer.plot_heatmap("model_name", "preprocessings")` | `chart("score_heatmap", result, x="model", y="steps")` |
| `analyzer.plot_branch_heatmap(y_var="fold_id")` | `chart("score_heatmap", result, x="steps", y="fold", scope="cv")` |
| `analyzer.plot_nested_branches()` | `chart("score_heatmap", result, x="branch", y="steps", scope="cv")`: the inner branch, and its steps with those of the outer branch |
| `analyzer.plot_candlestick("model_name")` | `chart("candlestick", result, x="model", scope="cv")` |
| `ShapAnalyzer().explain_model(model, X)` and its `plot_...` methods | `nirs4all.explain(result, X, visualizations=["spectral", "beeswarm", "waterfall"])` |
| `ShapAnalyzer.plot_dependence(3)` | `shap.dependence_plot(3, explanation.values, X)` with the package `shap`, when each column is a group (`group_width=1`) |
| `nirs4all.visualization.analysis.transfer.PreprocPCAEvaluator(r_components=10, knn=10).fit(raw, {dataset: {name: X}})` | `answer = nirs4all.compare_preprocessings(raw, {name: {dataset: X}}, components=10, neighbors=10)`. The preprocessing comes first |
| `evaluator.df_`, `evaluator.cross_dataset_df_` | `pandas.DataFrame(answer["measures"])`, `pandas.DataFrame(answer["pairs"])`. The columns `preproc`, `r_used`, `evr_raw` and `evr_pre` are now `preprocessing`, `components`, `explained_raw` and `explained_preprocessed` |
| `evaluator.get_cross_dataset_summary()` | `pandas.DataFrame(answer["summary"])`. To rank by spread, pass `metric="spread_improvement"` to `compare_preprocessings`. With one dataset the table is empty |
| `evaluator.plot_all_datasets_pca()`, `plot_pair(...)` | `chart("preprocessing_planes", answer)`. The datasets now share their components: before, each one was centred alone, so they always lay on each other |
| `evaluator.plot_preservation_summary()` | `chart("preprocessing_measures", answer)` |
| `evaluator.plot_distance_matrices()`, `plot_distance_reduction_ranking()`, `plot_cross_dataset_distances()`, `plot_cross_dataset_heatmap()` | `chart("dataset_distances", answer)` and `answer["summary"]` for the ranking |
| `evaluator.get_quality_metric_convergence()`, `plot_quality_metric_convergence()` | Removed. Their "raw" values were means over the preprocessed data |
| The column `rv` of `evaluator.df_` | `cka`: the two were the same number |
| The column `procrustes` of `evaluator.df_` | It reads the first two components, and no longer all of them |
| `branch_summary` of a result, `PipelineDiagram` | `chart("branch_summary", result)`, `chart("pipeline_diagram", result)`. Before a run: `chart("pipeline_diagram", pipeline=recipe, dataset=data)` |
| `PipelineDiagram(..., show_metrics=False)` | Remove it: each box of a model has its scores, after its rows and columns |
| `scope="folds"`, `scope="final"` | `scope="cv"`, `scope="refit"` |
| A chart without data drew a message | It raises a `ValueError` that names what is missing, such as `no rmse score in val [refit]` |
| `aggregate=True` for a dataset without a column of repetitions drew the scans | `by_repetition=True` raises a `ValueError` with the columns of the metadata. Remove it, or name one of them |
| `aggregate="sample_id"` | `by_repetition="sample_id"` |
| `display_partition`, `score_scope`, `display_agg` | `partition`, `scope`, `aggregate` |
| The matplotlib figure that a method returned | `chart(...).figure()`. `chart(...).save("chart.svg")` needs no matplotlib |
| The axes `Feature Index` and `y (sorted)` of the spectra | `Features`, and the name of the target (`Class` for classes). In 3D a spectrum stands at the value of its target, not at its rank |
| `{"y_chart": {"layout": "stacked"}}` | `"y_chart"`. There is one layout. A chart step takes `renderer`, and spectra and targets also take `include_excluded` and `highlight_excluded`. `exclusion_chart` and `augment_chart` have [options of their own](python_1_6.md#chart-steps) |
| The HTML, CSV and JSON files beside the picture of a chart step | One picture per chart, PNG by default. `chart(name, result).description` has the numbers, and `.save("chart.svg")` writes another format |

A heatmap shows the metric that ranks, so one call no longer ranks by RMSE and shows R2. It has no Borda ranking and no
normalised scores. The charts are matplotlib figures only when you ask for them, or when the run has `plots_visible=True`.

### Command line

The commands are those of Core. They have named options and print JSON. {doc}`/reference/cli` presents them.

| 1.10 | 1.11 |
| --- | --- |
| `config validate pipeline.yaml`, `dataset validate data.yaml` | `recipe-check --input pipeline.yaml`, `dataset-check --input data.yaml`. Only the run checks the classes and their parameters |
| `dataset inspect` | `dataset-check`. `nirs4all_io.infer("data.csv")` finds the delimiter of a file |
| `dataset export data.yaml -o full.json` | `dataset-check --input data.yaml`: its key `dataset` is the complete configuration. Save it in the folder of `data.yaml`, because its paths start there |
| `dataset validate`: a warning `[FILE_NOT_FOUND]` for each field | The list `missing_files` of `dataset-check`, with each path once |
| `dataset diff a.yaml b.yaml` | `dataset-diff --input a.yaml --other b.yaml` |
| `config schema`, `keyword-registry` | `get_keyword_registry` |
| `workspace init trial`, `inspect`, `list-runs` | `create_workspace --workspace trial`, `workspace-inspect`, `workspace-runs`. `create_workspace` ends with the status 1 when the workspace exists, and `workspace-inspect` for a file or a folder without a workspace |
| `workspace query-best --evaluation-metric rmse -n 5` | `workspace-best --metric rmse --count 5`. The rank is given for each dataset. It has one row for each model, with the score of all its validation rows together. The rows of the single folds, which 1.10 ranked too, are in `--scope folds` |
| `workspace query-best --ascending`, `--descending` | The metric decides. For the worst rows: `open_workspace(path).predictions().top(5, "rmse", ascending=False)` |
| `workspace filter --test-score 0.8` | `workspace-predictions --partition test --min-score 0.8` |
| `workspace filter` with several limits, as `--val-score 0.7 --test-score 0.8` | `[row for row in open_workspace(path).predictions().to_dicts() if (row["val_score"] or 0) >= 0.7 and (row["test_score"] or 0) >= 0.8]` |
| `workspace stats --metric val_score`, over all the rows | `workspace-statistics` has one score for each model. For all the rows: `pandas.DataFrame(open_workspace(path).predictions().to_dicts())["val_score"].describe()` |
| `Predictions.merge_stores`, `remove_run`, `PipelineLibrary` in Python | `open_workspace(path)` with `merge`, `remove_run`, `save_recipe`: see {doc}`/reference/storage` |
| `workspace tuning list`, `show` and `export` | `workspace-searches`, for the searches of all runs, or with `--run-id` for the trials of one run |
| `workspace conformal` or `robustness` with `list` or `show` | `workspace-records`, `workspace-record` |
| `workspace robustness export`, `robustness-report report.json` | `robustness_rows --workspace trial --record-id ID`, `robustness_rows --input report.json` |
| `workspace list-library` | `workspace-recipes --workspace trial` |
| `workspace convert`, `workspace copy-v5`, `upgrade_workspace_copy` | Removed: see [Old workspaces](#old-workspaces) |
| `--limit` and `--offset` of these lists | `open_workspace(path).records("nirs4all.python.conformal-result.v1", offset=20, limit=10)`: the last one saved comes first. The list of `workspace-records` has the names of the profiles |
| `WorkspaceStore(path).list_runs(status=..., dataset=..., limit=20)`, the last run first | `open_workspace(path).find_runs(dataset="corn")` gives a list, the first run first. For the last 20 that ended: `[run for run in runs if run["status"] == "finished"][::-1][:20]` |
| `workspace conformal predict`, `workspace robustness from-prediction` | `nirs4all.predict_calibrated`, `nirs4all.robustness` |
| `robustness_rows report.json --format html` | `robustness_rows --input report.json --format html`. The page is one table, with a row for each scenario and slice |
| `robustness-summary-schema`, `tuning-summary-schema`, `tuning-space` | Removed |
| `workflow run`, `predict` and `load` | `run`, `predict` and `load_model` |
| `workflow retrain`, `workflow export` | `nirs4all.retrain` and `nirs4all.export` |
| `results inspect`, `compare`, `predictions` and `export` | `open_experiment`, `results` |
| `tuning run`, `resume` and `generate` | `run` with `tuning` in the recipe. To continue, put `"search_checkpoint": {"storage": "study.json", "resume": true}` in the request. `generate` stays |
| `artifacts` | Removed. The artifacts of a workspace belong to its runs |
| `--test-integration` with TensorFlow and Optuna | It fits one pipeline of n4m and scikit-learn. `--test-install` lists the installed packages |

### Messages and checks

{doc}`/user_guide/logging` presents the messages of a run.

| 1.10 | 1.11 |
| --- | --- |
| `configure_logging(log_file=True, log_dir="logs")` | `configure_logging(log_file="logs/wheat.log")`. The file is kept from one run to the next |
| `log_format="json"` | `json_output=True` |
| `verbose=1` printed `RMSECV=0.12` at the end of a run | Read `result.cv_best_score`, or print `result.summary()` |
| A warning for a step that is `null` or holds only `_comment` | Such a step does nothing, without a message |
| `max_log_runs`, `max_log_bytes` and the other options of the files | Add a handler of `logging.handlers` to `logging.getLogger("nirs4all")` |
| `NIRS4ALL_NO_COLOR=1` | `NO_COLOR=1` |
| `NIRS4ALL_ASCII_ONLY`, `use_unicode`, `NIRS4ALL_LOG_LEVEL=TRACE` | Remove the first two. Use `DEBUG` for the last one |
| `ProgressBar`, `spinner`, `LogContext` and the other tools of `nirs4all.core.logging` | Removed. Use a package such as `tqdm` for a progress bar |
| `nirs4all.config.validate_pipeline_config`, `validate_dataset_config`, `validate_config_file` | `nirs4all recipe-check`, `nirs4all dataset-check` |
| A session refused to predict after its `.n4a` file was replaced | It keeps the model that it read. Call `load_session` again to read the new file |
| A copy of an augmentation in a training of `MultimodalRegressor` or `MultimodalClassifier` was refused | It is trained, and the copies and scans of a sample weigh together as one sample |
| A `.n4a` file whose Python class has other code now predicted without a message | It predicts with the present code, and a warning names the class |

### Recipes and data that are now refused

Version 1.10 ran these cases and could give a wrong result. The error of 1.11 says what is wrong.

| 1.10 | 1.11 |
| --- | --- |
| `y_processing` or `exclude` after the last model | Place it before the model |
| A regressor, then a target cut into classes, then a classifier, in one recipe | Two recipes: `nirs4all.run([[splitter, PLSRegression(3)], [splitter, {"y_processing": KBinsDiscretizer(3, encode="ordinal")}, LogisticRegression()]], data)` |
| A function in the `values` of a `by_tag` branch | The two groups by name: `"values": {"clean": False, "flagged": True}` |
| A parameter in `train_params` and in `finetune_params["model_params"]` of one model | Keep one of them. The fixed value won, and each trial fitted the same model |
| A regressor and a classifier in one `_or_`, with three classes or more | Use classifiers only, such as `roles.PLSDA(n_components=3)` |
| `{"split": KFold(4), "params": {"n_splits": 3}}`: 4 folds, without a message | `{"split": KFold(4)}` |
| `groups` beside `split` | `group_by`: `{"split": GroupKFold(4), "group_by": "site"}` |
| `mode` beside `feature_augmentation`, and other keys that a step does not read | `action`: `{"feature_augmentation": [...], "action": "add"}`. Remove a key without effect |
| Two operators in one step, such as `{"y_processing": ..., "exclude": ...}`: only one ran | One step for each |
| `{"_or_": [None, KFold(3)]}`: a recipe without folds beside one with folds | Two recipes: `nirs4all.run([[Ridge()], [KFold(3), Ridge()]], data)` |
| `MetaModel` after branches that it does not all read (`BranchScope`), then a merge | The `MetaModel` at the end of each branch: `{"branch": [[SNV(), PLSRegression(3), MetaModel(Ridge())], [...]]}` |
| `feature_widths` in a `merge`: zeros filled a branch up to this number of columns | Remove it, or add the zeros at the end of the branch: `FunctionTransformer(pad)`, where `pad(x)` gives `np.pad(x, ((0, 0), (0, 5)))` for five more columns. The zeros change an `SVR` or a random forest, not a linear model |
| `"on_missing": "warn"` in a `merge` | Remove it. A missing prediction always stops the run |
| `parallel` among the names of a `branch` | Remove it. `nirs4all.run(..., n_jobs=4)` runs the folds at the same time |
| `aggregate_method: "median"` for classes | `"vote"`, or `"mean"` for the mean of the probabilities |
| Complex numbers in `X` or `y`: the imaginary parts were dropped | Give real numbers, as `np.abs(X)`, or both parts as columns: `np.hstack([X.real, X.imag])` |
| Regression targets written `1,234.5` or `1234,5` | Write `1234.5` |
| Classes that are whole numbers above 2**53, such as 9007199254740993, in an array or in a `MultimodalDataset` | Write them as text: `y.astype(str)`. The predictions have the same texts |
| `exclude` with a filter that flags every training row: one row stayed | Choose another threshold. A model needs rows |
| Training and test files with other wavelengths | Give both files the same bands. For a file without a row of band names, declare `has_header: false` |
| A training file in nm and a test file in cm⁻¹: read by position, with a warning | Write the bands of both in one unit: `table.columns = [f"{1e7 / float(name):.6g}" for name in table.columns]` |
| `"bins": 1` in a `balance` of `sample_augmentation` | From 2 to 1000 intervals. Without `balance`, `"count": 2` makes two copies of each row |
| Two files of one configuration with the same sample names in other rows: paired by position | Declare the names as the key: see [below](#files-with-their-rows-in-another-order). Names under two titles, as `id` and `code`, give a warning |
| One targets file for both training and test rows | Give one file for each |
| A key at the root of a recipe that nothing reads, such as `random_stat` | Correct its name (`random_state`), or remove it. 1.10 ignored it without a message |
| `score_data` or `calibration_data` that a `selector` takes from the training dataset: the training rows scored their own model | Take rows of another dataset. The run stops, also when the rows have no names |
| `score_data` or `calibration_data` with the spectra and the targets of the training dataset, as in `"score_data": {"X": X.copy(), "y": y.copy()}`: 1.10 gave a score, 0.0 for a nearest neighbour | Give rows that the model did not learn. The run stops, whatever names the copy has. The same spectra with other targets are another batch, and run |
| The same rows of one dataset in `score_data` and in `calibration_data` | Choose them apart. The run stops, and says how many rows are in both |
| `sample_ids` with a name for several rows, or not one name for each row, in `predict` | Give one name for each row. 1.10 ignored the names |
| `scale_x` or `scale_y` in `roles.AOMPLS` or `roles.POPPLS`; `center_x` or `center_y` in the POP classes; all four in `roles.AOMOperatorPLSStack` | Remove it. It never had an effect |

### Dataset configurations

`nirs4all-io` now reads the configurations and the files.

| 1.10 | 1.11 |
| --- | --- |
| In a YAML dataset file, `name: 001` became `1` and the last value of a repeated key won | `name: 001` stays `001`. IO refuses a key written twice |
| In a YAML dataset file, `repetition: no` or `off` meant false | It names the column `no`. Write `false` |
| A relative path in a JSON or YAML file started at the folder where Python runs | It starts at the folder of the JSON or YAML file |
| The first array of an `.npz` or `.mat` file that holds several | Name it with `key` or `variable` |
| `key` or `variable` at the root of a configuration had no effect | It names the array of the spectra. The targets have `train_y_params: {key: protein}`, or a file with one array |
| `target_column` with spectra in an `.npz` file, which has no column names, had no effect | It is refused. Give the targets in `train_y` |
| `test_x` beside `X_test`, with two files: `test_x` won | Keep one of them. The error names both |
| `h5py` was installed with nirs4all | MATLAB 7.3 files need it no longer. Install it if your own code imports it |
| `train_y_filter: [6, 3]` gave the targets in this order | They keep the order of the file. Use their names |
| `folds` in a configuration was refused | The run uses these folds |
| `skip_rows: 1` for an Excel file, and ignored for a CSV file | `skiprows: 1`, for both |
| `skip_footer: 1` for an Excel file | `skipfooter: 1`, the name of pandas, for both |
| Any argument of `pandas.read_csv` in the parameters of a file | `skiprows`, `skipfooter`, `nrows`, `usecols`, `index_col`, `names`, `comment`, `thousands`, `on_bad_lines`, `na_values` and `keep_default_na`, in every language. Another one, such as `sep`, `quotechar` or `dtype`, is refused. `names` needs `has_header` |
| An empty line below the names of a CSV file was left out | It is a sample without values, as any other empty line, so `na_policy` decides. To leave it out, declare `skiprows: [1]` |
| An archive with several data files and no `member`: 1.10 took one | Refused, with the names of the files. Name one with `member` |
| `inf` in a file was read | Refused. Write an empty cell, or the real value |
| `val_x` gave rows of the partition `test`, or was ignored beside `test_x` | Its rows are the partition `val`, which chooses the model |
| `aggregate=True` in `DatasetConfigs` or `set_aggregate(True)`, which was stored as `"y"` and changed no score | Refused. Name the metadata column of the samples, as `aggregate="plant"` |
| `partition` with percentages or stratification, which 1.6 accepted and then trained on all rows | Refused. Put a splitter in the recipe, or declare the rows or a column of each partition |
| `squeeze_me` for a `.mat` file, and an array of three dimensions in it | Refused. Save one row for each sample |
| An `.npy` file of 30 × 2 × 3 values gave 30 rows of six columns | One row for each sample: `np.save("x.npy", x.reshape(len(x), -1))` |
| A MATLAB row vector in `train_x` gave one row for each value | It is one spectrum. Save a column for one value by sample: `savemat("x.mat", {"X": x.reshape(-1, 1)})` |
| A CSV file with one field more in each row than names was read | Give the first column a title and declare `index_col: 0`, or remove the separator that ends the rows |
| `fit_influence` in a configuration without `repetitions` gave a warning | Remove it: it never had an effect there |
| Without `header_unit`, the names of the columns were cm⁻¹ | The unit is unknown. `bands("nm")` and the steps that need wavelengths ask for `header_unit`. `Resampler` and `SpliceCorrection` read the numbers in the names, and say so |
| `aggregate_outlier_threshold` was stored, and the scores used 0.95 | Another threshold than 0.95 is refused |
| `nirs4all.data.loaders`, `parsers`, `detection`, `schema` and `serialization` | Removed. Use `DatasetConfigs`, or `nirs4all_io` for the specification |
| Your own file format with `register_loader` and `FileLoader`, and `DataCache` | No replacement. Read the file in Python and give the arrays: `nirs4all.dataset(X, y)`, or a pandas table in `train_x` |
| The comparison of two configurations of `nirs4all.data.serialization` | Compare `nirs4all_io.to_spec(first)` and `nirs4all_io.to_spec(second)` |
| `DatasetConfigSchema`, `ConfigValidator`, `ConfigNormalizer`, `normalize_config` | `nirs4all_io.to_spec(config)` gives the full specification, or an error that names the wrong value. `DatasetConfigs(config)` warns about a key without effect. On the command line: `nirs4all dataset-check --input data.yaml` |
| `dataset.reshape_reps_to_sources(...)`, `reshape_reps_to_preprocessings(...)` | The steps `{"rep_to_sources": {"column": "plant"}}` and `{"rep_to_pp": {"column": "plant"}}` of a recipe: see {doc}`/reference/nodes/repetitions` |

### Files with their rows in another order

Version 1.10 paired the rows of two files by position, also when both name the samples. The run now stops when these names
are in other rows. Give each source its `key`, and the rows are joined by the names. The names are then no features:

```python
import pandas as pd
from nirs4all.data import DatasetConfigs

names, order, y = [f"s{i}" for i in range(6)], [4, 2, 0, 5, 1, 3], [10.5, 11.2, 12.7, 13.1, 14.9, 15.3]
nir, protein = pd.DataFrame({"id": names, "1000": range(6), "1010": range(6)}), pd.DataFrame({"id": names, "protein": y})
nir.to_csv("nir.csv", sep=";", index=False)
protein.iloc[order].to_csv("protein.csv", sep=";", index=False)
dataset = DatasetConfigs({
    "sample_index": {"by": "id", "key": "id"},
    "sources": [
        {"id": "nir", "role": "features", "input": "nir.csv", "key": "id"},
        {"id": "protein", "role": "targets", "input": "protein.csv", "key": "id"},
    ],
}).get_dataset_at(0)
assert dataset.x()[:, 0].tolist() == [0, 1, 2, 3, 4, 5]
assert dataset.y().ravel().tolist() == y
```

## Results that move without a message

The most common changes come first. The numbers are root mean square errors (RMSE). You can run the examples in both
versions, in a new directory. They share these simulated spectra:

```python
import numpy as np
import nirs4all
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

rng = np.random.default_rng(0)
band = np.linspace(0, 1, 50)
y = rng.uniform(20, 35, 120)
peak = np.exp(-(((band - 0.5) / 0.1) ** 2)) * y[:, None] / 100
other = np.exp(-(((band - 0.3) / 0.2) ** 2)) * rng.uniform(0, 1, (120, 1))
X = rng.uniform(0.8, 1.2, (120, 1)) * (1 + peak + other) + rng.normal(0, 0.02, (120, 50))
data, quiet = {"train_x": X[:90], "train_y": y[:90], "test_x": X[90:], "test_y": y[90:]}, {"verbose": 0, "save_charts": False}
```

### Every regression, by a very small amount

Version 1.10 rounded the targets to about seven digits. Version 1.11 keeps the values you give. PLS and Ridge move after
the seventh digit. Trees and forests can move by a few percent. A search (`finetune_params`) on them can move more,
because it can select other parameters. There is nothing to do.

```python
for model in (Ridge(), RandomForestRegressor(20, random_state=0)):
    print(nirs4all.run([KFold(3), model], data, **quiet).cv_best_score)
# 1.10: 3.15504092 and 4.340   1.11: 3.15504002 and 4.318
```

### Regression on whole numbers

This concerns percent, days or grades, with 2 to 100 distinct values. Version 1.10 replaced them by their rank: 20, 25,
30, 35 became 0, 1, 2, 3. The model and its error were in ranks. In version 1.11 a regressor learns the values.

```python
grade = 5 * np.round(y / 5).astype(int)
whole = {**data, "train_y": grade[:90], "test_y": grade[90:]}
print(nirs4all.run([KFold(3), PLSRegression(4)], whole, **quiet).cv_best_score)  # 1.10: 0.457   1.11: 2.287
```

Train again, and do not compare the two errors. Classifiers do not change.

### Recipes without a splitter

Version 1.10 chose the best model on the test rows, so its test score was too good. Core makes two folds of the
training rows, chooses on them, and says so in `result.notices`. Write a splitter to choose the folds yourself.

With a file of folds that holds one split, the held-out rows are the test rows, as before. With `refit=False` too, version
1.10 gave their test score and a model. They are now validation rows, with their score in `result.cv_best_score`, and
there is no model. Remove `refit=False` to have the test score and a model.

With `refit=False`, version 1.10 trained once on all the training rows. The run now keeps the scores of the two folds and
makes no final model, as with a splitter. Remove `refit=False` to have a model of all the rows.

### The first row of `result.top()`

Version 1.10 put the final models in the order of their test score. The first row could be the worst model in
cross-validation: 6.68 in one example, where the best had 1.81. All rows now follow the validation score. If you took
your model from the first row, look again. `result.best` was right.

### Errors computed from the best row of a stack

A stack without test rows now has a `final` row, as any other model, and `result.best` is this row. Its `y_pred` are the
predictions of the training rows. In version 1.10 they were the out-of-fold ones, so an error computed from them was
1.177 in one example and is now 0.681. Use `result.cv_best_score`, or the row of the stack with `partition="val"` and
`fold_id="avg"`.

### Test predictions compared with your own `y`

Version 1.10 could return row 100 before row 99. The scores it printed were right, but not the ones you computed from
`y_pred` and your own `y`. The rows are now in the order of your test data. Compute these scores and plots again.

```python
result = nirs4all.run([KFold(3), PLSRegression(4)], data, **quiet)
row = result.predictions.filter_predictions(partition="test", fold_id="avg")[0]
print(np.sqrt(np.mean((np.ravel(row["y_pred"]) - y[90:]) ** 2)))                 # 1.10: 8.70   1.11: 1.14
```

### Runs without a seed

A run without `random_state` now uses seed 91, and `result.notices` says so. With a random forest on the data above, two
runs gave 3.796 and 3.893, and now always 3.985. `np.random.seed()` before the run has no effect. Choose the seed with
`nirs4all.run(..., random_state=7)`.

### Parameters chosen by `finetune_params`

Three changes can select other parameters. Tune again in each case.

- **With folds**, a value is judged on the mean of its folds, not on its best fold. The test RMSE went from 0.619 to 0.574
  on a beer dataset, and from 4.15 to 5.26 on a berry dataset with a few aberrant spectra. `"eval_mode": "best"` in
  `finetune_params` gives the old rule.
- **With repeated scans**, the scans of one sample stay together. Before, the search could test a value on scans of its own
  training samples. A nearest-neighbours model went from 1 neighbour (test RMSE 1.53) to 30 (0.87).
- **After an `n4m` step** such as SNV, the search now uses the transformed spectra, not the raw ones. With SNV and five
  values of `alpha` for `Ridge` on the data above, the error went from 8.78 to 4.26.

### Repeated scans in a dataset of arrays

With six leaves scanned twice in the same order, `KFold(2)` and one nearest neighbour can give an RMSECV of 0.
Each validation scan has a twin in training. In 1.11, give `nirs4all.dataset` the column of independent samples
with `metadata={"leaf": leaf}, independent_unit_ids="leaf"`. For `leaf = np.arange(12) % 6`,
`X = np.c_[leaf, leaf**2] + .25` and `y = leaf + .25`, the scans of each leaf stay together and RMSECV is 2.16.

### Less common cases

Each number is the RMSE of an example, unless the row says something else. If a row describes your work, train again.

| Your recipe or data | 1.10 | 1.11 | Why |
| --- | --- | --- | --- |
| A constant prediction of zero for eleven targets of 0.25 and one masked value of 100.25 | 28.94 | 0.25 | A NumPy mask excludes the missing target from RMSECV |
| `Ridge` with `KFold(2)` and one masked feature value of 100 in twelve spectra | 18.77 | the run stops | Ridge sees the missing value. Fill it in or use a model that accepts missing values |
| `GroupKFold(2)` with six pairs of spectra and two masked group labels in the array mapping | the run stops | 0.970 | The folds keep the two rows without a group together. The mask hides the original labels |
| A search with one value of `Ridge.alpha` and the two bands reversed in the `score_data` DataFrame | 1e308 | 0.795 | The search now reads the bands by name. The old trial returned its failure value |
| Targets read as text, for example with a cell `<LOD` | 11.8 | 32.2 | The model learned the rank of the text. The cell is now a missing target, with a warning |
| A transformation such as `roles.SNV()` on two sources | joined, then transformed | each source alone | Two instruments have their own scale, as in the versions before 1.10. `{"merge": {"sources": "concat"}}` before the step gives the result of 1.10 |
| A test file with the same bands in another order | 4.33 | 1.14 | Bands were matched by position, not by name |
| `Ridge(alpha=0.1)` with CSV band headers `0;1` in training and `1;0` in test | 50.558 | 0.01016 | The header names the bands, even when it counts from zero |
| The same Ridge with CSV target headers `0;1` in training and `1;0` in test, with 100 between targets | 100 | 0.01016 | Each prediction is scored against the target with the same name |
| `dataset.x_rows([2])` with metadata `sample_id` from 11 down to 0 and first band from 0.25 to 11.25 | 2.25 | 9.25 | Sample 2 is the tenth row. Declared folds use the same ids |
| `dataset.x({"y": "A"})` with six A and six B in metadata | 12 rows | 6 rows | The option for raw targets belongs to `dataset.y()` |
| `add_targets` with columns `b, a` and values 100.25, 0.25 after a table with columns `a, b` | 100.25 for a | 0.25 for a | Named targets follow the first table, including in separate test and search data |
| `dataset.y({})` with 13 targets for 12 rows | 12 values | the call stops | The extra value was lost |
| `dataset.x({"site": "A"})`, a selector on a metadata column | all the rows | the rows of site A | The selector was ignored |
| `dataset.x({"sample": [12]})` after adding a copy with values `[31, 30]` to twelve rows | no rows | `[31, 30]` | A selector can name the copy itself. Selecting the original still includes its copies |
| An empty text among classes | a class | a missing target | |
| `StandardScaler()` before `MSC` | a score | the run stops | The scaler gives each band a mean of zero, so the mean spectrum that MSC reads is flat: the old slopes were rounding noise. Put the scaler after MSC |
| `MinMaxScaler()` before `MSC`, when the lowest spectrum becomes flat | 48.3 | the run stops and names the row | A flat spectrum has no slope to correct: the scaler left rounding noise, which MSC enlarged. Put the scaler after MSC. In a run on several datasets, the others go on, with a warning for the one left out |
| `sources` or `variations` with `train_x` in one entry and `test_x` in another one | paired by position | the run stops | The model was tested on another sensor. Give each entry its files in both partitions |
| A folder whose metadata has a column `sample_id` with a name for several scans, and a plain `KFold` | 100 % | 93.1 % (balanced accuracy) | The scans of a sample stay in one part of each fold. 1.10 did so only with a declared repetition. Rename the column when it does not name samples |
| `DataProvider(generate=fn, provider_id="cohort", seed=17)` | 0.300 | 0.332 | The function gets the seed 17 as written. 1.10 gave it another number made from it, so the rows differ |
| `header_unit: none`, for a file without a row of names | 39 rows | 40 rows | The first sample was read as names |
| `roles.Resampler` with a grid in cm⁻¹, on two sources or more of which one is in nm | 0.979 | the run stops | The grid is in the unit of each source, as it was for one source. Write `axis_unit="cm-1"` for the old result |
| `auto_transfer_preproc` with `{"_or_": [roles.SNV(), roles.MSC()]}`, spectra of the second instrument 1.2 times larger and 0.4 higher | 0.189 (SNV) | 0.176 (MSC) | The candidates learn from the training rows, as in the final model. 1.10 fitted MSC again on the second instrument before it compared them |
| `auto_transfer_preproc` with a list, `[roles.SNV(), StandardScaler()]`, on the same data | 0.176 | 0.189 | 1.10 did not read a list and compared its usual candidates |
| `sample_augmentation` with `balance`, then a step and a second augmentation | 5.67 | 3.72 | Most copies had the target of another row |
| `sample_augmentation` with two augmenters that have a seed | | other copies | The seed of a copy now depends on the sample and on the place of its augmenter in the step |
| `TopKByMetricSelector(k=2)`, `DiversitySelector` | the two best folds, which one model can have alone | the two best models, by the mean of their folds | One lucky fold made a model win |
| `exclude` after `sample_augmentation` with `balance` | 19.36 | 20.42 | The same targets. The filter now judges your rows, and the copies follow them |
| Synthetic rows that you add to a dataset, and copies of `sample_augmentation` | in the training score | no prediction | They train, but a training score is that of your own rows |
| Branches with a random model without a seed, and `random_state=3` for the run | 0.613 | 0.784 | Each fit has its own seed, which comes from that of the run. A branch no longer goes on with the numbers of the branch before it |
| `feature_augmentation` of SNV, a derivative and a detrend with `"action": "replace"` | 12.51 | 12.63 | The raw spectra stayed beside the three views, and the three actions gave one result. `replace` now drops the earlier views, as its page said. Write `"add"` for the old result |
| A network after `feature_augmentation` with three views of 10 wavelengths | one line, `(1, 30)` | three channels, `(3, 10)` | As in 1.6: the kernels of the first layer read all the views at one wavelength. Write `"force_layout": "2d"` beside `model` for a flat row. {ref}`The guide <network-input>` has every case |
| An `n4m` augmenter such as `LinearDrift`, without a seed | 1 random change | 1 for each row | All rows got the same change |
| `{"exclude": [filter]}` after SNV | 4.51 | 4.81 | The filter judged the spectra before SNV. Place it before SNV for the old result |
| Branches with a model, `{"merge": "features"}`, then a second model | 0.700 | 0.489 | The second model saw one branch at a time |
| One branch for each site (`by_metadata`) with a scaler, then `{"merge": "concat"}` and a model | 2.149 | 0.437 | The scaler learned from all sites |
| One model for each site, no merge | 0.156 | 0.718 | Only the easiest site was shown. The models do not change |
| Rows without a value in the column of a `by_metadata` branch with models | a group of their own | left out, with a warning | A row of an unknown site has no model later. Fill the column with a name, such as `"unknown"`, for the old result |
| `MetaModel(use_proba=True)`, three classes or more | balanced accuracy 0.53 | 0.78 | Only the first class was passed on |
| A PyTorch classifier without `loss` | balanced accuracy 0.52 | 0.86 | It learned the class number as a quantity |
| Folds that repeat the validation rows, such as `RepeatedStratifiedKFold`, for classes | balanced accuracy 0.396 | 0.380 | The average of the folds was a vote. It is now the class of the mean probability |
| A `Pipeline` with your own model, whose `fit` or `predict` has an argument `groups`, `metadata` or `sample_ids` | nothing given | those of the rows | The model reads them, as it does without a `Pipeline` |
| Your own model with an argument `groups`, and a splitter that reads no groups, such as `KFold` | nothing given | the groups of the dataset | The folds are the same. For the old result, leave the groups out of the dataset |
| Your own operator with an argument `groups`, `metadata` or `sample_ids` in its `transform`, or inside a `ColumnTransformer`, a search or a stack of scikit-learn | nothing given | those of the rows, or a refusal where scikit-learn cannot give them | Where it is refused, write the operator as a step, and tune with `finetune_params` in place of `GridSearchCV`. A dataset without groups and metadata gives none, and the result is that of 1.10. Rows that nobody named have numbers for `sample_ids`, `s0`, `s1`, and are never refused |
| `{"model": Ridge(), "params": {"alpha": 500}}` | 0.283 | 3.186 | `params` had no effect beside an object. It now sets the parameters |
| `retrain(..., mode="full")` of a search over two values of `alpha` | the winner of the first run | the winner on the new rows | The recipe runs again, with its search. For the first winner, give its parameters in a recipe |
| A class in the test rows that no training row has, with `MultimodalClassifier` | refused | an error in the test score | A warning names the class |
| Classes predicted by a network | 0, 1, 2 | your labels | Remove your own conversion |
| `val_x` in the data, without a splitter | test rows, or ignored beside `test_x` | chooses the model | The test rows chose before. They now only measure |
| `nirs4all.calibrate` on whole-number targets | half width 24.7 | 1.13 | Ranks again. Calibrate again |
| A classifier with a fitted cut at 11 in `y_processing`, tested on 10 and 12 | `robustness` measured errors on the supplied arrays | accuracy 1 for predictions 0 and 1 | The run and its archive both cut the measurements before scoring |
| The same classifier in `calibrate` | regression intervals on supplied arrays | class sets from the probabilities | The score for 10 uses the probability of class 0 |
| A classifier trained only on 1, predicting four ones for 0, 1, 1, 1 | no classification score in `robustness` | specificity 0 in the pooled validation and robustness reports | The one negative was missed |
| Pooled log loss for the same four rows | the model has no probability column for 0 | 9.01091 | The pool gives class 0 probability zero, then clips it as scikit-learn does |
| SHAP for a model that multiplies the first band by the group, with band value 1 and background mean 13/6 | the model received no group | −8.17 for group 7 | Each mask uses the group of the sample. Without the group the effect is −1.17 |
| LIME for the same sample | the model received no group | the local fit gives about 7 | Without the group it gives about 1 |
| `explain` with a sampled method, without `seed` | seed 0 | seed 91 | One default seed in every language. Write `random_state=0` for the old one |
| `explain` with `group_ranges` | your ranges first, then one group for each stretch of other columns | the order of the columns, and one group for each other column | Read `result.feature_names`, or `source` in the `groups` of the record |
| `explain` for classes such as 10, 20, 40 | class number | probability | A class number is not a quantity. Explain again |

## New default settings

These methods now start from the settings of the published paper or of the reference package. A parameter that you wrote
yourself keeps its result, except with `RobustPLS`. The errors come from simulated data, in standard deviations of `y`.

| Method | New default | Error before → now | For the result of 1.10 |
| --- | --- | --- | --- |
| `roles.AOMPLS`, `roles.POPPLS` | Up to 15 components, 5 folds, operators of the paper | 0.149 → 0.133 (`AOMPLS`) | See the code below |
| `roles.AOMRidgePLSSuperblock`, `AOMPLSSuperblock`, `AOMChainRidgePLS` | Tries 1 to 15 components | – | `pls_components=(2,)` |
| `roles.RandomSubspacePLS` | Half of the wavelengths in each model | 0.271 → 0.144 | `features_per_subspace=10` |
| `roles.LWPLS` | Near samples weigh more | 0.375 → 0.317 | `lambda_in_similarity=0` |
| `roles.SparsePLSDA` | Linear discriminant | 27 % → 14 % wrong classes | `classifier="indicator"` |
| `roles.RobustPLS` | Settings of the paper | 0.100 → 0.075 | None: the old result depended on the order of the rows |
| `n4m:models.regularized.ridge_pls` | Bands scaled, `ridge_lambda` 0.1 | – | `scale_x: false`, `ridge_lambda: 1` |
| `n4m:models.sparse.sparse_simpls` | Bands scaled | – | The class `pls4all.sklearn.SparseSimplsRegression` |
| `roles.REP` | `vip_threshold=0.5` | 0.40 → 0.18 | `vip_threshold=1` |
| `roles.BiPLS`, `roles.SwpaPLS` | Up to 10 components | – | `n_components=2` |
| `roles.YOutlierFilter`, with `"zscore"` or `"mad"` | Threshold 3 or 3.5 | 12 % → 0.1 % of ordinary rows removed | `threshold=1.5` |

```python
from n4m import roles

# AOMPLS() of 1.10. The same arguments work for POPPLS.
as_in_1_10 = roles.AOMPLS(max_components=3, cv=3, op_kinds=(0, 7, 7, 8, 8, 9, 9, 10, 15),
                          param_offsets=(0, 0, 1, 2, 4, 6, 9, 12, 15, 16),
                          op_params=(1, 2, 5, 2, 7, 2, 7, 2, 1, 11, 2, 2, 5, 5, 1, 1))
```

## Saved work

### Old workspaces

This version does not read a workspace of 1.10 (a directory with `store.sqlite`), and there is no converter.

Keep the 1.10 environment to read old scores. With 1.11, work in a new directory or give
`workspace_path="project"`. The default is still `./workspace`.

Loading a model of scikit-learn or Torch can run Python code. Do it only for a workspace that you, or people you trust,
have written.

```python
from nirs4all import open_workspace

with nirs4all.run([roles.SNV(), KFold(3), PLSRegression(4)], data, workspace_path="project", **quiet) as result:
    result.export("model.n4a")
with open_workspace("project") as workspace:
    workspace.export_model(workspace.find_runs()[0]["run_id"], "stored.n4a")
stored = nirs4all.predict("stored.n4a", X[90:])
assert np.allclose(stored.y_pred, nirs4all.predict("model.n4a", X[90:]).y_pred)
```

### Pickled datasets

A `SpectroDataset` of 1.10 that was saved with `pickle` cannot be read. With 1.10, write its arrays:
`np.savez("corn.npz", X=dataset.x({}), y=dataset.y({}))`. With 1.11, `nirs4all.predict("model.n4a", np.load("corn.npz")["X"])`.

### Archives `.n4a`

A model file from an earlier version is refused, so train again or predict with the version that wrote it.

### Recipes in JSON or YAML

A recipe that names an old class is refused. Write the class of the [table above](#classes-that-moved-to-n4m), or of
{doc}`python_1_6`.

A recipe has no version number. If it leaves out a parameter of an `n4m` method, it now gets the
[new default](#new-default-settings). Write the value in the file to keep the old one.

### Train a saved model again

`retrain("model.n4a", data)` runs the complete recipe on the new data: its folds, its variants and its search. Another variant can win.
1.10 fitted the chosen variant alone, without folds, from the file of a run with several variants. `mode="transfer"` keeps the variant and the fitted steps before the
model, and fits the model on all the new rows.

## What does not change

If no case of this page or of the changelog describes your script, its results stay. On seven real datasets, complete recipes with PLS, SNV, MSC,
derivatives, Kennard-Stone or SPXY gave the same scores to about six digits: 0.0324616 and 0.0324615 for a PLS on maize.
Only a random forest and an SVR moved more, because of the full precision of the targets.
