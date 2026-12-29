# Public functions across languages

Generated from [Core’s API table](../conformance/api.yaml). See [conformance](SDK_COMPARISON.md) for tested scenarios and limits.

- **Python** — A dataset operation is data.name(...) on SpectroDataset. Omit the first argument data. Edits update the object in place.
- **R** — Prefix the name with nirs4all_. Pass options by name.
- **Octave** — Use nirs4all.name and pass options as name and value pairs.
- **JavaScript** — Import the name and pass the options as a final object. Use the namespace for export.
- **Defaults** — An omitted optional argument uses its default. null leaves the value to Core. An empty selector selects all rows. R and Octave count sources and row positions from one.
- **Signatures** — The ordered arguments use name:type=default. Host signatures show option packing, host defaults and the extra inputs for local objects. Empty fields denote a scalar, a sequence, an opaque handle or a result selected by the request.
- **Rust** — A dataset request holds the serialized view and options of IO. For x, x_rows and signal_type, include matrices in view order. Edits return the view for the next operation. The host keeps the matrices.
- **Command** — The command key names a program command. command itself invokes the program. Sessions, controller functions, operator construction, native_json and the active workspace live in the host process. predict_calibrated and conformal_metrics read the answer of apply_calibration.

| Task | Python | R | MATLAB/Octave | JavaScript | Rust | Command |
| --- | --- | --- | --- | --- | --- | --- |
| Append named metadata columns for the samples. | `data.add_metadata` | `nirs4all_add_metadata` | `nirs4all.add_metadata` | `add_metadata` | `nirs4all::add_metadata` | `nirs4all add_metadata` |
| Add one column of metadata. | `data.add_metadata_column` | `nirs4all_add_metadata_column` | `nirs4all.add_metadata_column` | `add_metadata_column` | `nirs4all::add_metadata_column` | `nirs4all add_metadata_column` |
| Append spectra with partition and sample in indexes. | `data.add_samples` | `nirs4all_add_samples` | `nirs4all.add_samples` | `add_samples` | `nirs4all::add_samples` | `nirs4all add_samples` |
| Append measured responses in row order. | `data.add_targets` | `nirs4all_add_targets` | `nirs4all.add_targets` | `add_targets` | `nirs4all::add_targets` | `nirs4all add_targets` |
| Apply an existing calibration to predictions. | `nirs4all.apply_calibration` | `nirs4all_apply_calibration` | `nirs4all.apply_calibration` | `apply_calibration` | `nirs4all::apply_calibration` | `nirs4all apply_calibration` |
| Append copies of selected rows with new spectra. | `data.augment_samples` | `nirs4all_augment_samples` | `nirs4all.augment_samples` | `augment_samples` | `nirs4all::augment_samples` | `nirs4all augment_samples` |
| Read band positions in the declared or requested unit. | `data.bands` | `nirs4all_bands` | `nirs4all.bands` | `bands` | `nirs4all::bands` | `nirs4all bands` |
| Attach prepared runtimes to the training request. | `nirs4all.bind_training_runtimes` | `nirs4all_bind_training_runtimes` | `nirs4all.bind_training_runtimes` | `bind_training_runtimes` | `nirs4all::bind_training_runtimes` | `nirs4all bind_training_runtimes` |
| Calibrate on held-out samples selected by partition, sample name or metadata. | `nirs4all.calibrate` | `nirs4all_calibrate` | `nirs4all.calibrate` | `calibrate` | `nirs4all::calibrate` | `nirs4all calibrate` |
| Calibrate predictions against measured values. | `nirs4all.calibrate_predictions` | `nirs4all_calibrate_predictions` | `nirs4all.calibrate_predictions` | `calibrate_predictions` | `nirs4all::calibrate_predictions` | `nirs4all calibrate_predictions` |
| Apply one scenario to the specified sources. | `nirs4all.change_spectra` | `nirs4all_change_spectra` | `nirs4all.change_spectra` | `change_spectra` | `nirs4all::change_spectra` | `nirs4all change_spectra` |
| Describe or draw a chart of results or data. Give folds a dataset and a pipeline to get the fold IDs and training and validation sample IDs before model fitting. Use the same random_state as run. Join scans with by_repetition, repetition_method and repetition_exclude_outliers. In a heatmap, aggregate combines scores in each cell. | `nirs4all.chart` | `nirs4all_chart` | `nirs4all.chart` | `chart` | `nirs4all::chart` | `nirs4all chart` |
| Send a named request to Core. | `nirs4all.command` | `nirs4all_command` | `nirs4all.command` | `command` | `nirs4all::command` | — |
| Compare named datasets before and after each preprocessing. Rank by mean centroid or spread improvement. | `nirs4all.compare_preprocessings` | `nirs4all_compare_preprocessings` | `nirs4all.compare_preprocessings` | `compare_preprocessings` | `nirs4all::compare_preprocessings` | `nirs4all compare_preprocessings` |
| Measure coverage and width against observations, using the units and groups of the prediction unless supplied here. | `nirs4all.conformal_metrics` | `nirs4all_conformal_metrics` | `nirs4all.conformal_metrics` | `conformal_metrics` | — | — |
| Register the functions that implement an operator in this host. | `nirs4all.controller` | `nirs4all_controller` | `nirs4all.controller` | `controller` | — | — |
| Start a project in a new folder. | `nirs4all.create_workspace` | `nirs4all_create_workspace` | `nirs4all.create_workspace` | `create_workspace` | `nirs4all::create_workspace` | `nirs4all create_workspace` |
| Read files or construct a dataset from arrays. | `nirs4all.dataset` | `nirs4all_dataset` | `nirs4all.dataset` | `dataset` | `nirs4all::dataset` | `nirs4all dataset` |
| Read counts and declarations of the dataset. | `data.dataset_summary` | `nirs4all_dataset_summary` | `nirs4all.dataset_summary` | `dataset_summary` | `nirs4all::dataset_summary` | `nirs4all dataset_summary` |
| Set shared declarations such as groups and repetition. | `data.declare` | `nirs4all_declare` | `nirs4all.declare` | `declare` | `nirs4all::declare` | `nirs4all declare` |
| Compute descriptive scores on arrays or pooled and mean scores for folds. | `nirs4all.diagnostics` | `nirs4all_diagnostics` | `nirs4all.diagnostics` | `diagnostics` | `nirs4all::diagnostics` | `nirs4all diagnostics` |
| Expand a page of a recipe with its choices. | `nirs4all.expand_recipe` | `nirs4all_expand_recipe` | `nirs4all.expand_recipe` | `expand_recipe` | `nirs4all::expand_recipe` | `nirs4all expand_recipe` |
| Explain predictions per row or give a fitted profile with method vip (all targets), selectivity_ratio or coefficients. Profiles have one value per feature or group and support the spectral chart. | `nirs4all.explain` | `nirs4all_explain` | `nirs4all.explain` | `explain` | `nirs4all::explain` | `nirs4all explain` |
| Write the trained model and its recipe. | `nirs4all.export` | `nirs4all_export` | `nirs4all.export` | `export` | `nirs4all::export` | `nirs4all export` |
| Combine lists of choices with a strategy and optional constraints. | `nirs4all.generate` | `nirs4all_generate` | `nirs4all.generate` | `generate` | `nirs4all::generate` | `nirs4all generate` |
| Expand generators in a value. start and stop select a page, counting from zero and excluding stop. | `nirs4all.generate_variants` | `nirs4all_generate_variants` | `nirs4all.generate_variants` | `generate_variants` | `nirs4all::generate_variants` | `nirs4all generate_variants` |
| Use the active folder for new runs. Without a setting, R saves nothing and the other desktop bindings use workspace under the working directory. | `nirs4all.get_active_workspace` | `nirs4all_get_active_workspace` | `nirs4all.get_active_workspace` | `get_active_workspace` | — | — |
| List recipe words and their meanings. | `nirs4all.get_keyword_registry` | `nirs4all_get_keyword_registry` | `nirs4all.get_keyword_registry` | `get_keyword_registry` | `nirs4all::get_keyword_registry` | `nirs4all get_keyword_registry` |
| Read a tag for selected samples. | `data.get_tag` | `nirs4all_get_tag` | `nirs4all.get_tag` | `get_tag` | `nirs4all::get_tag` | `nirs4all get_tag` |
| Restore a snapshot in a new folder. | `nirs4all.import_workspace` | `nirs4all_import_workspace` | `nirs4all.import_workspace` | `import_workspace` | `nirs4all::import_workspace` | `nirs4all import_workspace` |
| Inspect archive contents without loading a model. | `nirs4all.inspect_n4a` | `nirs4all_inspect_n4a` | `nirs4all.inspect_n4a` | `inspect_n4a` | `nirs4all::inspect_n4a` | `nirs4all inspect_n4a` |
| Read a run, a fit or a multimodal model from its contents, or open a saved experiment folder. | `nirs4all.load_model` | `nirs4all_load_model` | `nirs4all.load_model` | `load_model` | `nirs4all::load_model` | `nirs4all load_model` |
| Open a session with the saved model. | `nirs4all.load_session` | `nirs4all_load_session` | `nirs4all.load_session` | `load_session` | — | — |
| Read a named calibration. | `nirs4all.load_workspace_calibrated_result` | `nirs4all_load_workspace_calibrated_result` | `nirs4all.load_workspace_calibrated_result` | `load_workspace_calibrated_result` | `nirs4all::load_workspace_calibrated_result` | `nirs4all load_workspace_calibrated_result` |
| Read a named robustness report. | `nirs4all.load_workspace_robustness_report` | `nirs4all_load_workspace_robustness_report` | `nirs4all.load_workspace_robustness_report` | `load_workspace_robustness_report` | `nirs4all::load_workspace_robustness_report` | `nirs4all load_workspace_robustness_report` |
| Select metadata in sample order. | `data.metadata` | `nirs4all_metadata` | `nirs4all.metadata` | `metadata` | `nirs4all::metadata` | `nirs4all metadata` |
| Encode a column using labels or one-hot encoding. | `data.metadata_numeric` | `nirs4all_metadata_numeric` | `nirs4all.metadata_numeric` | `metadata_numeric` | `nirs4all::metadata_numeric` | `nirs4all metadata_numeric` |
| Select the final model of a result row. | `nirs4all.model` | `nirs4all_model` | `nirs4all.model` | `model` | `nirs4all::model` | `nirs4all model` |
| Return the JSON record of a Core answer. | `nirs4all.native_json` | `nirs4all_native_json` | `nirs4all.native_json` | `native_json` | — | — |
| Open a saved experiment and check its files. | `nirs4all.open_experiment` | `nirs4all_open_experiment` | `nirs4all.open_experiment` | `open_experiment` | `nirs4all::open_experiment` | `nirs4all open_experiment` |
| Open and verify a local project. | `nirs4all.open_workspace` | `nirs4all_open_workspace` | `nirs4all.open_workspace` | `open_workspace` | `nirs4all::open_workspace` | `nirs4all open_workspace` |
| Name a step and supply its parameters. | `nirs4all.operator` | `nirs4all_operator` | `nirs4all.operator` | `operator` | — | — |
| Describe column counts before fitting. | `nirs4all.pipeline_columns` | `nirs4all_pipeline_columns` | `nirs4all.pipeline_columns` | `pipeline_columns` | `nirs4all::pipeline_columns` | `nirs4all pipeline_columns` |
| Predict the targets of new rows. | `nirs4all.predict` | `nirs4all_predict` | `nirs4all.predict` | `predict` | `nirs4all::predict` | `nirs4all predict` |
| Attach intervals to predictions. | `nirs4all.predict_calibrated` | `nirs4all_predict_calibrated` | `nirs4all.predict_calibrated` | `predict_calibrated` | — | — |
| Install a locked Python environment. | `nirs4all.prepare_python_runtime` | `nirs4all_prepare_python_runtime` | `nirs4all.prepare_python_runtime` | `prepare_python_runtime` | `nirs4all::prepare_python_runtime` | `nirs4all prepare_python_runtime` |
| Install a locked R environment. | `nirs4all.prepare_r_runtime` | `nirs4all_prepare_r_runtime` | `nirs4all.prepare_r_runtime` | `prepare_r_runtime` | `nirs4all::prepare_r_runtime` | `nirs4all prepare_r_runtime` |
| Lock the required Python packages. | `nirs4all.resolve_python_runtime` | `nirs4all_resolve_python_runtime` | `nirs4all.resolve_python_runtime` | `resolve_python_runtime` | `nirs4all::resolve_python_runtime` | `nirs4all resolve_python_runtime` |
| Lock the required R packages. | `nirs4all.resolve_r_runtime` | `nirs4all_resolve_r_runtime` | `nirs4all.resolve_r_runtime` | `resolve_r_runtime` | `nirs4all::resolve_r_runtime` | `nirs4all resolve_r_runtime` |
| Restore the environments of a workspace. | `nirs4all.restore_runtimes` | `nirs4all_restore_runtimes` | `nirs4all.restore_runtimes` | `restore_runtimes` | `nirs4all::restore_runtimes` | `nirs4all restore_runtimes` |
| best, notes and validate give one record. classes gives the class labels. Other requests give lists of rows. choices gives one row per native step that made a choice in a final fit, with run_id, variant_id, node_id, method_id and entries by name. Non-finite scores in entries are the strings Infinity, -Infinity or NaN. models keeps each model name in each run. model_key uses the name when unique, the run ID for a shared name and run_id/model_name if both repeat. Without test rows the test score is missing. top and query include arrays by default. top, best, query and compare accept by_repetition, repetition_method and repetition_exclude_outliers. group_by, by and metrics accept one name or a list. | `nirs4all.results` | `nirs4all_results` | `nirs4all.results` | `results` | `nirs4all::results` | `nirs4all results` |
| Train again on new data. Full training uses the folds, repeated scans and aggregation of the new dataset. | `nirs4all.retrain` | `nirs4all_retrain` | `nirs4all.retrain` | `retrain` | `nirs4all::retrain` | `nirs4all retrain` |
| Score a model on original and changed spectra. | `nirs4all.robustness` | `nirs4all_robustness` | `nirs4all.robustness` | `robustness` | `nirs4all::robustness` | `nirs4all robustness` |
| Compare supplied predictions for the requested scenarios. | `nirs4all.robustness_report` | `nirs4all_robustness_report` | `nirs4all.robustness_report` | `robustness_report` | `nirs4all::robustness_report` | `nirs4all robustness_report` |
| Flatten a robustness report into rows. | `nirs4all.robustness_rows` | `nirs4all_robustness_rows` | `nirs4all.robustness_rows` | `robustness_rows` | `nirs4all::robustness_rows` | `nirs4all robustness_rows` |
| Select samples and identify their origins. | `data.rows` | `nirs4all_rows` | `nirs4all.rows` | `rows` | `nirs4all::rows` | `nirs4all rows` |
| Train each recipe on each dataset with its own tuning budget. An empty refit list skips the final fit. Save charts only with artifacts. | `nirs4all.run` | `nirs4all_run` | `nirs4all.run` | `run` | `nirs4all::run` | `nirs4all run` |
| Fit targets from several sources with explicit missing-source policies. | `nirs4all.run_multimodal` | `nirs4all_run_multimodal` | `nirs4all.run_multimodal` | `run_multimodal` | `nirs4all::run_multimodal` | `nirs4all run_multimodal` |
| Write the scores and model into a new folder. | `nirs4all.save_experiment` | `nirs4all_save_experiment` | `nirs4all.save_experiment` | `save_experiment` | `nirs4all::save_experiment` | `nirs4all save_experiment` |
| Keep a calibration and return its record id. | `nirs4all.save_workspace_calibrated_result` | `nirs4all_save_workspace_calibrated_result` | `nirs4all.save_workspace_calibrated_result` | `save_workspace_calibrated_result` | `nirs4all::save_workspace_calibrated_result` | `nirs4all save_workspace_calibrated_result` |
| Keep a robustness report and return its record id. | `nirs4all.save_workspace_robustness_report` | `nirs4all_save_workspace_robustness_report` | `nirs4all.save_workspace_robustness_report` | `save_workspace_robustness_report` | `nirs4all::save_workspace_robustness_report` | `nirs4all save_workspace_robustness_report` |
| Apply training cuts to target values for scoring. | `nirs4all.scoring_targets` | `nirs4all_scoring_targets` | `nirs4all.scoring_targets` | `scoring_targets` | `nirs4all::scoring_targets` | `nirs4all scoring_targets` |
| Keep a recipe, its options and the latest trained model. | `nirs4all.session` | `nirs4all_session` | `nirs4all.session` | `session` | — | — |
| Choose the folder for future runs or clear the setting. | `nirs4all.set_active_workspace` | `nirs4all_set_active_workspace` | `nirs4all.set_active_workspace` | `set_active_workspace` | — | — |
| Declare training and validation samples for each fold. | `data.set_folds` | `nirs4all_set_folds` | `nirs4all.set_folds` | `set_folds` | `nirs4all::set_folds` | `nirs4all set_folds` |
| Mark samples by id. | `data.set_tag` | `nirs4all_set_tag` | `nirs4all.set_tag` | `set_tag` | `nirs4all::set_tag` | `nirs4all set_tag` |
| Read or detect the signal type of a source. | `data.signal_type` | `nirs4all_signal_type` | `nirs4all.signal_type` | `signal_type` | `nirs4all::signal_type` | `nirs4all signal_type` |
| Compare a dataset with the training data. | `nirs4all.trained_on` | `nirs4all_trained_on` | `nirs4all.trained_on` | `trained_on` | `nirs4all::trained_on` | `nirs4all trained_on` |
| Locate the training bands in each new source. | `nirs4all.training_columns` | `nirs4all_training_columns` | `nirs4all.training_columns` | `training_columns` | `nirs4all::training_columns` | `nirs4all training_columns` |
| Read rows after a fitted step. | `nirs4all.transform` | `nirs4all_transform` | `nirs4all.transform` | `transform` | `nirs4all::transform` | `nirs4all transform` |
| Replace a column on selected rows. | `data.update_metadata` | `nirs4all_update_metadata` | `nirs4all.update_metadata` | `update_metadata` | `nirs4all::update_metadata` | `nirs4all update_metadata` |
| An opened workspace pins its identity and revision. A path uses the latest revision. Reopen a saved snapshot after a write. | `nirs4all.workspace` | `nirs4all_workspace` | `nirs4all.workspace` | `workspace` | `nirs4all::workspace` | `nirs4all workspace` |
| Read spectra in sample order. | `data.x` | `nirs4all_x` | `nirs4all.x` | `x` | `nirs4all::x` | `nirs4all x` |
| Read spectra in the requested sample order. | `data.x_rows` | `nirs4all_x_rows` | `nirs4all.x_rows` | `x_rows` | `nirs4all::x_rows` | `nirs4all x_rows` |
| Read measured values in sample order. | `data.y` | `nirs4all_y` | `nirs4all.y` | `y` | `nirs4all::y` | `nirs4all y` |

## Arguments and defaults

| Function | Ordered arguments | Result and fields | Refusals |
| --- | --- | --- | --- |
| `add_metadata` | `data:Data`, `metadata:Record` | Dataset | Invalid selector, missing column or incompatible row counts. |
| `add_metadata_column` | `data:Data`, `column:Text`, `values:List` | Dataset | Invalid selector, missing column or incompatible row counts. |
| `add_samples` | `data:Data`, `X:Matrix`, `indexes:Record=null`, `wavelengths:List=null`, `unit:Text=null`, `feature_names:List=null` | Dataset | Invalid selector, missing column or incompatible row counts. |
| `add_targets` | `data:Data`, `values:List` | Dataset | Invalid selector, missing column or incompatible row counts. |
| `apply_calibration` | `calibration:Calibration`, `y_pred:Targets`, `sample_ids:List`, `y_true:Targets=null`, `unit_ids:List=null`, `groups:List=null`, `origin_ids:List=null`, `row_identity:Record=null`, `given_ids:List=null` | Record (`schema`, `sample_ids`, `classes`, `predictions`, `results`, `guarantee`, `training_overlap`, `warnings`, `row_identity`, `unnamed_matrix`) | Missing identities, overlapping samples or incompatible prediction shapes. |
| `augment_samples` | `data:Data`, `X:Matrix`, `augmentation:Text`, `selector:Record=null`, `count:Integer=1` | Dataset | Invalid selector, missing column or incompatible row counts. |
| `bands` | `data:Data`, `unit:Text=null`, `src:Integer=0` | Numbers | Invalid selector, missing column or incompatible row counts. |
| `bind_training_runtimes` | `training_request:Path`, `request:Record` | Record | Missing runtime or packages, invalid lock or inconsistent inventory. |
| `calibrate` | `model:Model`, `data:Data`, `coverages:Value=0.9`, `unit:Text=null`, `group_by:List=null`, `multi_target_policy:Text="marginal"`, `small_sample_policy:Text="error"`, `training_ids:List=null`, `training_unit_ids:List=null`, `selector:Record=null`, `archive:Value=null` | Calibration (`schema`, `options`, `width`, `target_names`, `calibrators`, `sample_ids`, `unit_ids`, `guarantee`, `training_overlap`, `warnings`, `models`, `fingerprint`) | Missing identities, overlapping samples or incompatible prediction shapes. |
| `calibrate_predictions` | `y_true:Targets`, `y_pred:Targets`, `sample_ids:List`, `coverages:Value=0.9`, `multi_target_policy:Text="marginal"`, `small_sample_policy:Text="error"`, `unit:Text=null`, `unit_ids:List=null`, `group_by:List=null`, `groups:List=null`, `classes:List=null`, `origin_ids:List=null`, `augmented:Value=null`, `training_ids:List=null`, `training_unit_ids:List=null`, `row_identity:Record=null`, `model:Model=null`, `archive:Value=null` | Calibration (`schema`, `options`, `width`, `target_names`, `calibrators`, `sample_ids`, `unit_ids`, `guarantee`, `training_overlap`, `warnings`, `models`, `fingerprint`) | Missing identities, overlapping samples or incompatible prediction shapes. |
| `change_spectra` | `datasets:List`, `scenario:Record`, `sources:List=null` | Datasets | Invalid arguments or unavailable host. |
| `chart` | `name:Text`, `result:Value=null`, `dataset:Data=null`, `file:Path=null`, `pipeline:Recipe=null`, `random_state:Integer=null`, `renderer:Text=null` | Chart | Unknown chart, incompatible data, unsupported format or unavailable renderer. A pipeline requires folds with a dataset and no result. A random_state requires a pipeline. |
| `command` | `name:Text`, `options:Record=null`, `record:Value=null` | Answer | Unknown name or flag, missing option, unreadable input or occupied output. |
| `compare_preprocessings` | `raw:Record`, `preprocessed:Record`, `components:Integer=10`, `neighbors:Integer=10`, `metric:Text="centroid_improvement"` | PreprocessingComparison (`measures`, `distances`, `planes`, `pairs`, `summary`) | Unknown dataset or metric, incompatible shapes or too few samples. |
| `conformal_metrics` | `prediction:Prediction`, `y_true:Targets`, `sample_ids:List=null`, `unit_ids:List=null`, `groups:List=null` | Metrics | Missing identities, overlapping samples or incompatible prediction shapes. |
| `controller` | `functions:Value` | Controller | Invalid arguments or unavailable host. |
| `create_workspace` | `path:Path`, `project_id:Text="workspace"` | Workspace (`path`, `workspace_id`, `revision`) | Missing, damaged or occupied workspace path, or unsupported project format. |
| `dataset` | `X:Matrix`, `y:Targets=null`, `sample_ids:List=null`, `metadata:Record=null`, `groups:List=null`, `repetition:Text=null`, `partition:Value=null`, `wavelengths:List=null`, `unit:Text=null`, `task_type:Text=null`, `folds:List=null`, `aggregate:Value=null`, `operands:Record=null`, `target:Text=null`, `name:Text=null`, `independent_unit_ids:Text=null`, `feature_names:List=null`, `target_names:List=null` | Dataset | Unreadable files, duplicate sample names or inconsistent row counts. |
| `dataset_summary` | `data:Data` | Record (`name`, `target_names`, `num_samples`, `partitions`, `copies`, `n_sources`, `num_features`, `sources`, `num_targets`, `task_type`, `task_type_declared`, `num_classes`, `metadata_columns`, `tags`, `folds`, `groups_column`, `independent_unit_ids`, `identity`, `repetition`, `aggregate`, `settings`) | Invalid selector, missing column or incompatible row counts. |
| `declare` | `data:Data`, `settings:Record` | Dataset | Invalid selector, missing column or incompatible row counts. |
| `diagnostics` | `request:Record` | Metrics | Unaligned arrays, wrong prediction kind or undefined metric. |
| `expand_recipe` | `recipe:Recipe`, `random_state:Integer=null`, `sample:Integer=null`, `start:Integer=0`, `stop:Integer=null`, `changes:Boolean=false` | Record (`profile`, `seed`, `entropy`, `fingerprint`, `total_count`, `variants`, `warnings`) | Invalid generator, constraints or sample size. |
| `explain` | `model:Model`, `data:Data`, `method:Text="auto"`, `n_background:Integer=100`, `background_indices:List=null`, `sample_indices:List=null`, `output:Value=null`, `feature_names:List=null`, `group_width:Integer=null`, `group_ranges:List=null`, `baseline:Text="background"`, `n_permutations:Integer=null`, `n_coalitions:Integer=null`, `lime_kernel_width:Number=null`, `lime_ridge:Number=null`, `random_state:Integer=null`, `engine:Text="n4m"`, `include_rows:Boolean=false`, `sample_ids:List=null`, `visualizations:List=null`, `bin_size:Value=null`, `bin_stride:Value=null`, `bin_aggregation:Value=null`, `max_display:Value=null` | Explanation | Missing fitted state, incompatible data or unsupported recipe. Profiles require one native regression chain with the requested structure. Stacks, means, host models, classifiers and figures that need values per sample are refused. |
| `export` | `object:Value`, `path:Path` | Path | Unsupported recipe, missing fitted state or incompatible data. |
| `generate` | `choices:Record`, `strategy:Text="cartesian"`, `constraints:Record=null`, `count:Integer=null`, `random_state:Integer=0`, `max_variants:Integer=10000` | Variants | Invalid generator, constraints or sample size. |
| `generate_variants` | `recipe:Recipe`, `random_state:Integer=null`, `sample:Integer=null`, `start:Integer=0`, `stop:Integer=null` | Values | Invalid generator, constraints or sample size. |
| `get_active_workspace` |  | Path | None. |
| `get_keyword_registry` |  | Keywords | None. |
| `get_tag` | `data:Data`, `name:Text`, `selector:Record=null` | Values | Invalid selector, missing column or incompatible row counts. |
| `import_workspace` | `archive:Value`, `path:Path` | Workspace (`path`, `workspace_id`, `revision`) | Missing, damaged or occupied workspace path, or unsupported project format. |
| `inspect_n4a` | `path:Path` | Inspection | Invalid arguments or unavailable host. |
| `load_model` | `path:Path` | Model | Unsupported recipe, missing fitted state or incompatible data. |
| `load_session` | `path:Path` | Session (`pipeline`, `options`, `model`) | Unreadable model archive or unavailable model runtime. |
| `load_workspace_calibrated_result` | `workspace_path:Path`, `conformal_id:Text` | Calibration (`schema`, `options`, `width`, `target_names`, `calibrators`, `sample_ids`, `unit_ids`, `guarantee`, `training_overlap`, `warnings`, `models`, `fingerprint`) | Missing identities, overlapping samples or incompatible prediction shapes. |
| `load_workspace_robustness_report` | `workspace_path:Path`, `robustness_id:Text` | Report (`schema`, `mode`, `slice_by`, `reference`, `scenarios`) | Missing, stale or incompatible project, record or destination. |
| `metadata` | `data:Data`, `selector:Record=null`, `include_augmented:Boolean=true` | Table | Invalid selector, missing column or incompatible row counts. |
| `metadata_numeric` | `data:Data`, `column:Text`, `selector:Record=null`, `method:Text="label"`, `include_augmented:Boolean=true` | Record (`values`, `how`) | Invalid selector, missing column or incompatible row counts. |
| `model` | `object:Value`, `row:Value=null` | Model | Unsupported recipe, missing fitted state or incompatible data. |
| `native_json` | `object:Value` | Text | Invalid arguments or unavailable host. |
| `open_experiment` | `path:Path` | Experiment (`index`) | Missing, stale or incompatible project, record or destination. |
| `open_workspace` | `path:Path` | Workspace (`path`, `workspace_id`, `revision`) | Missing, damaged or occupied workspace path, or unsupported project format. |
| `operator` | `name:Text`, `params:Record=null` | Record (`class`, `params`) | Invalid parameters or a step without a name. |
| `pipeline_columns` | `recipe:Recipe`, `data:Data`, `source_id:Text=null` | Record (`schema`, `steps`, `variants`, `refusal`) | Invalid recipe or missing source. |
| `predict` | `model:Model`, `data:Data`, `sample_ids:List=null` | Prediction (`y_pred`, `raw_values`, `sample_ids`, `y_proba`, `class_names`) | Unsupported recipe, missing fitted state or incompatible data. |
| `predict_calibrated` | `calibration:Calibration`, `prediction:Prediction`, `sample_ids:List=null`, `unit_ids:List=null`, `groups:List=null` | Record (`y_pred`, `sample_ids`, `intervals`) | Missing identities, overlapping samples or incompatible prediction shapes. |
| `prepare_python_runtime` | `lock:Record`, `destination:Path`, `python:Path`, `uv:Path`, `wheelhouse:Path`, `restore_inventory_sha256:Text=null` | Record | Missing runtime or packages, invalid lock or inconsistent inventory. |
| `prepare_r_runtime` | `lock:Record`, `destination:Path`, `bundle:Path`, `restore_inventory_sha256:Text=null` | Record | Missing runtime or packages, invalid lock or inconsistent inventory. |
| `resolve_python_runtime` | `requirements:Record`, `python:Path`, `uv:Path`, `wheelhouse:Path` | Lock | Missing runtime or packages, invalid lock or inconsistent inventory. |
| `resolve_r_runtime` | `requirements:Record`, `bundle:Path` | Lock | Missing runtime or packages, invalid lock or inconsistent inventory. |
| `restore_runtimes` | `workspace:Text`, `request:Record`, `destination:Path` | Record | Missing runtime or packages, invalid lock or inconsistent inventory. |
| `results` | `object:Value`, `what:Text="top"` | Value | Unknown question, unavailable score or inconsistent selection. |
| `retrain` | `source:Model`, `data:Data`, `mode:Text="full"`, `new_model:Recipe=null`, `random_state:Integer=null` | Model | Unsupported recipe, missing fitted state or incompatible data. |
| `robustness` | `model:Model`, `data:Data`, `scenarios:List=[]`, `mode:Text="clean_frozen"`, `slice_by:List=null`, `calibration:Calibration=null`, `training:Data=null`, `training_ids:List=null`, `selector:Record=null`, `sources:List=null`, `operands:Record=null`, `random_state:Integer=0` | Report (`schema`, `mode`, `slice_by`, `reference`, `scenarios`) | Missing identities, overlapping samples or incompatible prediction shapes. |
| `robustness_report` | `data:Data`, `reference:Record`, `scenarios:List`, `mode:Text="clean_frozen"`, `selector:Record=null`, `slice_by:List=null`, `calibration:Calibration=null`, `training_ids:List=null` | Report (`schema`, `mode`, `slice_by`, `reference`, `scenarios`) | Missing identities, overlapping samples or incompatible prediction shapes. |
| `robustness_rows` | `report:Report` | Rows | Missing identities, overlapping samples or incompatible prediction shapes. |
| `rows` | `data:Data`, `selector:Record=null`, `include_augmented:Boolean=true` | Record (`position`, `sample`, `partition`, `origin`, `augmentation`) | Invalid selector, missing column or incompatible row counts. |
| `run` | `pipeline:Recipe`, `dataset:Data`, `name:Text=""`, `session:Value=null`, `save_artifacts:Boolean=true`, `workspace_path:Path=null`, `save_charts:Boolean=true`, `random_state:Integer=null`, `refit:Value=recipe`, `selection:Record=null`, `tuning:Record=null`, `n_jobs:Integer=null`, `checkpoint:Path=null`, `results_path:Path=null`, `progress:Function=null`, `source_id:Text=null`, `prediction_names:List=null`, `test_data:Data=null` | RunResult (`run_id`) | Unsupported recipe, missing fitted state or incompatible data. |
| `run_multimodal` | `data:Data`, `pipeline:Recipe`, `source_policies:List` | Model | Unsupported recipe, missing fitted state or incompatible data. |
| `save_experiment` | `object:Value`, `destination:Path`, `model_archive:Path=null` | Experiment (`index`) | Missing, stale or incompatible project, record or destination. |
| `save_workspace_calibrated_result` | `workspace_path:Path`, `calibration:Calibration`, `name:Text=""`, `conformal_id:Text=null`, `metadata:Record=null` | Text | Missing identities, overlapping samples or incompatible prediction shapes. |
| `save_workspace_robustness_report` | `workspace_path:Path`, `report:Report`, `name:Text=""`, `robustness_id:Text=null`, `metadata:Record=null` | Text | Missing, stale or incompatible project, record or destination. |
| `scoring_targets` | `prediction:Prediction`, `values:List`, `validity_mask:List=null` | Record (`values`, `validity_mask`, `task_type`) | Invalid arguments or unavailable host. |
| `session` | `pipeline:Recipe=null`, `name:Text=""` | Session (`pipeline`, `options`, `model`) | None. |
| `set_active_workspace` | `path:Path=null` | Path | Missing, stale or incompatible project, record or destination. |
| `set_folds` | `data:Data`, `folds:List` | Dataset | Invalid selector, missing column or incompatible row counts. |
| `set_tag` | `data:Data`, `name:Text`, `sample_ids:List`, `values:List` | Dataset | Invalid selector, missing column or incompatible row counts. |
| `signal_type` | `data:Data`, `src:Integer=0`, `redetect:Boolean=false` | Text | Invalid selector, missing column or incompatible row counts. |
| `trained_on` | `object:Value`, `data:Data` | Boolean | Unsupported recipe, missing fitted state or incompatible data. |
| `training_columns` | `object:Value`, `data:Data` | Indices | Unsupported recipe, missing fitted state or incompatible data. |
| `transform` | `model:Model`, `data:Data`, `step:Text=null`, `sample_ids:List=null` | Record (`sample_ids`, `values`, `node`, `name`, `branch`, `sources`) | Unsupported recipe, missing fitted state or incompatible data. |
| `update_metadata` | `data:Data`, `column:Text`, `values:List`, `selector:Record=null`, `include_augmented:Boolean=true` | Dataset | Invalid selector, missing column or incompatible row counts. |
| `workspace` | `path:Path`, `operation:Text`, `read_only:Boolean=false` | Answer | Missing, stale or incompatible project, record or destination. |
| `x` | `data:Data`, `selector:Record=null`, `include_augmented:Boolean=true` | Matrix | Invalid selector, missing column or incompatible row counts. |
| `x_rows` | `data:Data`, `sample_ids:List` | Matrix | Invalid selector, missing column or incompatible row counts. |
| `y` | `data:Data`, `selector:Record=null`, `include_augmented:Boolean=true` | Targets | Invalid selector, missing column or incompatible row counts. |

## Choices shared by the hosts

- Use pipeline, dataset for run to match Python, R and Octave. Use recipe, data for pipeline_columns because it describes a recipe before fitting. The former Core Python helper took the data first.
- Use object, data for training_columns and trained_on. This puts the training first, as in predict. Use prediction before values in scoring_targets so that the learned cuts travel with the prediction.
- On a page, dataset takes a File or { name, bytes } with a Uint8Array, or a list of them. Use dataset({ train_x: 'Xcal.csv', train_y: 'Ycal.csv' }, null, { files }) for a configuration.
- Use selector before method or count for every row query. A selector is one record, so a metadata column can have the same name as an option. Use sample_ids for a list of ids. The rows table keeps sample because it names the id of one row.
- Use indexes.partition and indexes.sample for add_samples, the row declaration that IO already accepts from Python. A copy needs an augmentation name. Python can also check a processing label.
- For compare_preprocessings, raw maps dataset names to matrices. Preprocessed matrices are grouped first by preprocessing, then by dataset. The command takes ordered name and value pairs at both levels. The summary ranks mean centroid_improvement or spread_improvement, largest first, omitting ratios with a zero raw distance.
- Use a request record for diagnostics because the fields of fold and array requests differ. The task is explicit.
- Use generate for lists of choices and generate_variants for recipe generators. The former gives plans with seeds and the latter returns expanded values.
- Use the names of groups for group_by when no columns are specified in calibrate_predictions. For class probabilities, supply one observed class per row.
- Use prediction for predict_calibrated because it accepts a complete prediction. Use y_pred for a matrix passed to apply_calibration.
- Use conformal_id and robustness_id for saved records so that saving and reading take the same key.
- An omitted refit uses the recipe, then true. Explicit null disables refitting. R checks missing(refit) and Octave uses a sentinel. Browser runs default save_artifacts to false because they have no local workspace. R saves only in a named folder.
- Use the first source by default, numbered 0 in Python and JavaScript and 1 in R and Octave. This preserves existing selection and native array indexing.
- In results (top, best, query and compare) and chart, by_repetition joins scans before scoring. Use true for the declared repetitions, a metadata column name for another grouping, or false to leave scans separate. Only a join takes repetition_method (mean, median or vote) and repetition_exclude_outliers (boolean). These default to the run's settings, otherwise mean and false. In top, aggregated ranks existing sample scores. Dataset and heatmap options keep the name aggregate.
- An omitted coverage is one level of 0.9. Python uses a tuple, R, Octave and JavaScript accept a scalar. Omitted scenarios are empty. The default retraining mode is full and the default results query is top.
- Use selector as in rows for calibration and robustness. Predict calibration rows before evaluation rows and keep the requested row order. Repeat the calibration call only for matched recalibration or a refit. Each scenario inherits random_state unless it sets its own. Recipe and operator seeds keep their names.
- The table gives the common arguments in call order. Each host signature shows which trailing options it groups. Python passes those options as keywords. JavaScript uses an object. Octave uses name and value pairs, and R accepts named arguments.
- A calibration holds its radii, identities and guarantees. apply_calibration returns results containing cells or sets. predict_calibrated attaches intervals to a prediction. These are separate results because a class set has no lower or upper limit.
- One partition name applies to every row. Explicit feature_names and target_names replace matrix column names. A table or named columns supply metadata.
- Explanation indices and half-open group ranges start at zero. Python adds SHAP and LIME callbacks, figure settings, file output and display options.
- Python accepts headers and processing names for arrays, layout and concat_source for NumPy spectra and columns for a pandas table.
- Python can select the local CLI, Methods library and run identifier, open a snapshot and supply serializer identity fields. Its prediction object carries cut points and calibration columns.
- Python run accepts verbosity and Matplotlib display settings. JavaScript sessions also support run as a method. R and Octave use one-based source and row positions.

## Host facilities

- The framework decorator, is_gpu_available and is_tensorflow_available inspect Python frameworks. export_onnx_linear reads a fitted scikit-learn estimator. Python also converts arrays and data frames, displays SHAP values and draws charts.
- nirs4all_host serves R callbacks. nirs4all_torch and nirs4all_recipes construct steps for those libraries.
- serve_host runs the MATLAB or Octave callbacks.
- use_wasm and the module loaders handle WebAssembly. Native archive, ONNX and product readers work with JavaScript promises, streams and byte arrays. Estimator controller factories adapt JavaScript models. The classic-ml and methods modules construct estimators, supply host rows and refit stacks with JavaScript callbacks. Methods recipe steps and native estimators keep the library’s methodId.

## Internal commands

`dataset-normalize`, `dataset-content`, `dataset-compatible-schemas`, `dataset-signal`, `prediction-names`, `explanation-summary`, `model-file`, `native-multimodal-predict`, `native-multimodal-retrain`, `native-multimodal-load`, `native-multimodal-export`, `runtime-inventory`, `recipe-read`, `publish-directory`, `transfer-choice`, `dataset_places`, `dataset_declared`, `dataset_signal_info`
