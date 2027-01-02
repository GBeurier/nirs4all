# Public functions across languages

Generated from [Core’s API table](../conformance/api.yaml). See [conformance](SDK_COMPARISON.md) for tested scenarios and limits.

- **Python** — A dataset operation is data.name(...) on SpectroDataset. Omit the first argument data. Edits update the object in place.
- **R** — Prefix the name with nirs4all_. Pass options by name.
- **Octave** — Use nirs4all.name and pass options as name and value pairs.
- **JavaScript** — Import the name and pass the options as a final object. Use the namespace for export.
- **Defaults** — An omitted optional argument uses its default. null leaves the value to Core. An empty selector selects all rows. R and Octave count sources and row positions from one.
- **Signatures** — The ordered arguments use name:type=default. Host signatures show option packing, host defaults and the extra inputs for local objects. Empty fields denote a scalar, a sequence, an opaque handle or a result selected by the request.
- **Rust** — A dataset request holds the serialized view and options of IO. For x, x_rows and signal_type, include matrices in view order. Edits return the view for the next operation. The host keeps the matrices.
- **Command** — The command key names a program command. command itself invokes the program. Sessions, controller functions, operator construction, native_json and the active workspace live in the host process. ask answers a question as a frame, and the commands open, predict, save and run work with folders of results.
- **Objects** — The properties and the methods of an object have the same names and arguments in every language. R writes result$models$top(5)$table(). MATLAB, Octave, Python and JavaScript write result.models.top(5).table(). JavaScript awaits each method that asks, and each table. Rust writes the properties as methods and takes the optional arguments in a struct with defaults. Options are named arguments: keywords in Python, named arguments in R, pairs in Octave, a record in JavaScript.
- **Questions** — ask and select give the question that the method sends to Core. The name of an argument stands for its value, and an argument that the user leaves out is not sent. Predictions send the selection of their models with their partition, predictor and conditions as predictions.

| Task | Python | R | MATLAB/Octave | JavaScript | Rust | Command |
| --- | --- | --- | --- | --- | --- | --- |
| Append named metadata columns for the samples. | `data.add_metadata` | `nirs4all_add_metadata` | `nirs4all.add_metadata` | `add_metadata` | `nirs4all::add_metadata` | `nirs4all add_metadata` |
| Add one column of metadata. | `data.add_metadata_column` | `nirs4all_add_metadata_column` | `nirs4all.add_metadata_column` | `add_metadata_column` | `nirs4all::add_metadata_column` | `nirs4all add_metadata_column` |
| Append spectra with partition and sample in indexes. | `data.add_samples` | `nirs4all_add_samples` | `nirs4all.add_samples` | `add_samples` | `nirs4all::add_samples` | `nirs4all add_samples` |
| Append measured responses in row order. | `data.add_targets` | `nirs4all_add_targets` | `nirs4all.add_targets` | `add_targets` | `nirs4all::add_targets` | `nirs4all add_targets` |
| Apply an existing calibration to predictions. | `nirs4all.apply_calibration` | `nirs4all_apply_calibration` | `nirs4all.apply_calibration` | `apply_calibration` | `nirs4all::apply_calibration` | `nirs4all apply_calibration` |
| Append copies of selected rows with new spectra. | `data.augment_samples` | `nirs4all_augment_samples` | `nirs4all.augment_samples` | `augment_samples` | `nirs4all::augment_samples` | `nirs4all augment_samples` |
| Read band positions in the declared or requested unit. | `data.bands` | `nirs4all_bands` | `nirs4all.bands` | `bands` | `nirs4all::bands` | `nirs4all bands` |
| Calibrate on held-out samples selected by partition, sample name or metadata. | `nirs4all.calibrate` | `nirs4all_calibrate` | `nirs4all.calibrate` | `calibrate` | `nirs4all::calibrate` | `nirs4all calibrate` |
| Calibrate predictions against measured values. | `nirs4all.calibrate_predictions` | `nirs4all_calibrate_predictions` | `nirs4all.calibrate_predictions` | `calibrate_predictions` | `nirs4all::calibrate_predictions` | `nirs4all calibrate_predictions` |
| Apply one scenario to the specified sources. | `nirs4all.change_spectra` | `nirs4all_change_spectra` | `nirs4all.change_spectra` | `change_spectra` | `nirs4all::change_spectra` | `nirs4all change_spectra` |
| Describe or draw a chart of a dataset, a recipe or an explanation. Results, models and predictions have their own method chart. Give folds a dataset and a pipeline to see the folds before the run, with the random_state of run. exclusion_chart shows a dataset with the rows that results left out. | `nirs4all.chart` | `nirs4all_chart` | `nirs4all.chart` | `chart` | `nirs4all::chart` | `nirs4all chart` |
| Send a named request to Core. | `nirs4all.command` | `nirs4all_command` | `nirs4all.command` | `command` | `nirs4all::command` | — |
| Compare named datasets before and after each preprocessing. Rank by mean centroid or spread improvement. | `nirs4all.compare_preprocessings` | `nirs4all_compare_preprocessings` | `nirs4all.compare_preprocessings` | `compare_preprocessings` | `nirs4all::compare_preprocessings` | `nirs4all compare_preprocessings` |
| The coverage and the width of the intervals, on the measured values of the predictions unless others are given. | `nirs4all.conformal_metrics` | `nirs4all_conformal_metrics` | `nirs4all.conformal_metrics` | `conformal_metrics` | — | — |
| Register the functions that implement an operator in this host. | `nirs4all.controller` | `nirs4all_controller` | `nirs4all.controller` | `controller` | — | — |
| Start a project in a new folder. | `nirs4all.create_workspace` | `nirs4all_create_workspace` | `nirs4all.create_workspace` | `create_workspace` | `nirs4all::create_workspace` | `nirs4all create_workspace` |
| Read files or construct a dataset from arrays. | `nirs4all.dataset` | `nirs4all_dataset` | `nirs4all.dataset` | `dataset` | `nirs4all::dataset` | `nirs4all dataset` |
| Read counts and declarations of the dataset. | `data.dataset_summary` | `nirs4all_dataset_summary` | `nirs4all.dataset_summary` | `dataset_summary` | `nirs4all::dataset_summary` | `nirs4all dataset_summary` |
| Set shared declarations such as groups and repetition. | `data.declare` | `nirs4all_declare` | `nirs4all.declare` | `declare` | `nirs4all::declare` | `nirs4all declare` |
| Expand a page of a recipe with its choices. | `nirs4all.expand_recipe` | `nirs4all_expand_recipe` | `nirs4all.expand_recipe` | `expand_recipe` | `nirs4all::expand_recipe` | `nirs4all expand_recipe` |
| Explain predictions per row or give a fitted profile with method vip (all targets), selectivity_ratio or coefficients. Profiles have one value per feature or group and support the spectral chart. | `nirs4all.explain` | `nirs4all_explain` | `nirs4all.explain` | `explain` | `nirs4all::explain` | `nirs4all explain` |
| Write the .n4a file of a model with its recipe. contents chooses its parts, and the file holds no data of the laboratory without it. | `nirs4all.export` | `nirs4all_export` | `nirs4all.export` | `export` | `nirs4all::export` | `nirs4all export` |
| Combine lists of choices with a strategy and optional constraints. | `nirs4all.generate` | `nirs4all_generate` | `nirs4all.generate` | `generate` | `nirs4all::generate` | `nirs4all generate` |
| Expand generators in a value. start and stop select a page, counting from zero and excluding stop. | `nirs4all.generate_variants` | `nirs4all_generate_variants` | `nirs4all.generate_variants` | `generate_variants` | `nirs4all::generate_variants` | `nirs4all generate_variants` |
| Use the active folder for new runs. Without a setting, R saves nothing and the other desktop bindings use workspace under the working directory. | `nirs4all.get_active_workspace` | `nirs4all_get_active_workspace` | `nirs4all.get_active_workspace` | `get_active_workspace` | — | — |
| List recipe words and their meanings. | `nirs4all.get_keyword_registry` | `nirs4all_get_keyword_registry` | `nirs4all.get_keyword_registry` | `get_keyword_registry` | `nirs4all::get_keyword_registry` | `nirs4all get_keyword_registry` |
| Read a tag for selected samples. | `data.get_tag` | `nirs4all_get_tag` | `nirs4all.get_tag` | `get_tag` | `nirs4all::get_tag` | `nirs4all get_tag` |
| Restore a snapshot in a new folder. | `nirs4all.import_workspace` | `nirs4all_import_workspace` | `nirs4all.import_workspace` | `import_workspace` | `nirs4all::import_workspace` | `nirs4all import_workspace` |
| Inspect archive contents without loading a model. | `nirs4all.inspect_n4a` | `nirs4all_inspect_n4a` | `nirs4all.inspect_n4a` | `inspect_n4a` | `nirs4all::inspect_n4a` | `nirs4all inspect_n4a` |
| Read a fitted model from a .n4a, an .onnx or a file of the libraries of the language. | `nirs4all.load_model` | `nirs4all_load_model` | `nirs4all.load_model` | `load_model` | `nirs4all::load_model` | `nirs4all load_model` |
| Open a session with the saved model. | `nirs4all.load_session` | `nirs4all_load_session` | `nirs4all.load_session` | `load_session` | — | — |
| Read a named calibration. | `nirs4all.load_workspace_calibrated_result` | `nirs4all_load_workspace_calibrated_result` | `nirs4all.load_workspace_calibrated_result` | `load_workspace_calibrated_result` | `nirs4all::load_workspace_calibrated_result` | `nirs4all load_workspace_calibrated_result` |
| Read a named robustness report. | `nirs4all.load_workspace_robustness_report` | `nirs4all_load_workspace_robustness_report` | `nirs4all.load_workspace_robustness_report` | `load_workspace_robustness_report` | `nirs4all::load_workspace_robustness_report` | `nirs4all load_workspace_robustness_report` |
| Select metadata in sample order. | `data.metadata` | `nirs4all_metadata` | `nirs4all.metadata` | `metadata` | `nirs4all::metadata` | `nirs4all metadata` |
| Encode a column using labels or one-hot encoding. | `data.metadata_numeric` | `nirs4all_metadata_numeric` | `nirs4all.metadata_numeric` | `metadata_numeric` | `nirs4all::metadata_numeric` | `nirs4all metadata_numeric` |
| Return the JSON record of a Core answer. | `nirs4all.native_json` | `nirs4all_native_json` | `nirs4all.native_json` | `native_json` | — | — |
| Open what Results.save wrote, a folder or a zip file, or a .n4a file that holds results. A page takes the bytes of the file. | `nirs4all.open_results` | `nirs4all_open_results` | `nirs4all.open_results` | `open_results` | — | — |
| Open and verify a local project. | `nirs4all.open_workspace` | `nirs4all_open_workspace` | `nirs4all.open_workspace` | `open_workspace` | `nirs4all::open_workspace` | `nirs4all open_workspace` |
| Name a step and supply its parameters. | `nirs4all.operator` | `nirs4all_operator` | `nirs4all.operator` | `operator` | — | — |
| Describe column counts before fitting. | `nirs4all.pipeline_columns` | `nirs4all_pipeline_columns` | `nirs4all.pipeline_columns` | `pipeline_columns` | `nirs4all::pipeline_columns` | `nirs4all pipeline_columns` |
| Predict the targets of new rows. A dataset with measured values gives the scores too. | `nirs4all.predict` | `nirs4all_predict` | `nirs4all.predict` | `predict` | `nirs4all::predict` | `nirs4all predict` |
| The same predictions with their intervals or their class sets. | `nirs4all.predict_calibrated` | `nirs4all_predict_calibrated` | `nirs4all.predict_calibrated` | `predict_calibrated` | `nirs4all::predict_calibrated` | `nirs4all predict_calibrated` |
| Make Predictions from arrays, to score them, draw them or add them to Results. | `nirs4all.predictions` | `nirs4all_predictions` | `nirs4all.predictions` | `predictions` | `nirs4all::predictions` | `nirs4all predictions` |
| Remove a tag. | `data.remove_tag` | `nirs4all_remove_tag` | `nirs4all.remove_tag` | `remove_tag` | `nirs4all::remove_tag` | `nirs4all remove_tag` |
| Train again on new data. mode full runs the whole recipe again, with its variants, its search, and the folds, repeated scans and aggregation of the new dataset: another variant can win. mode model runs the steps and the parameters of this model alone, on the same folds. mode transfer keeps the fitted steps and trains the model. transfer gives a Model, the others Results. | `nirs4all.retrain` | `nirs4all_retrain` | `nirs4all.retrain` | `retrain` | `nirs4all::retrain` | `nirs4all retrain` |
| Score a model on original and changed spectra. | `nirs4all.robustness` | `nirs4all_robustness` | `nirs4all.robustness` | `robustness` | `nirs4all::robustness` | `nirs4all robustness` |
| Compare supplied predictions for the requested scenarios. | `nirs4all.robustness_report` | `nirs4all_robustness_report` | `nirs4all.robustness_report` | `robustness_report` | `nirs4all::robustness_report` | `nirs4all robustness_report` |
| Flatten a robustness report into rows. | `nirs4all.robustness_rows` | `nirs4all_robustness_rows` | `nirs4all.robustness_rows` | `robustness_rows` | `nirs4all::robustness_rows` | `nirs4all robustness_rows` |
| Select samples and identify their origins. | `data.rows` | `nirs4all_rows` | `nirs4all.rows` | `rows` | `nirs4all::rows` | `nirs4all rows` |
| Train each recipe on each dataset with its own tuning budget. An empty refit list skips the refit. Save charts only with artifacts. keep_predictions is scores, default or all: default keeps the predictions of the folds and of the refits, all adds those of the training rows of each fold, scores keeps only those of the refitted models. keep_models is refits or all: all also keeps the fitted models of the folds of each refitted model, or those of the chosen model without a refit. | `nirs4all.run` | `nirs4all_run` | `nirs4all.run` | `run` | `nirs4all::run` | `nirs4all run` |
| Keep a calibration and return its record id. | `nirs4all.save_workspace_calibrated_result` | `nirs4all_save_workspace_calibrated_result` | `nirs4all.save_workspace_calibrated_result` | `save_workspace_calibrated_result` | `nirs4all::save_workspace_calibrated_result` | `nirs4all save_workspace_calibrated_result` |
| Keep a robustness report and return its record id. | `nirs4all.save_workspace_robustness_report` | `nirs4all_save_workspace_robustness_report` | `nirs4all.save_workspace_robustness_report` | `save_workspace_robustness_report` | `nirs4all::save_workspace_robustness_report` | `nirs4all save_workspace_robustness_report` |
| Keep a recipe, its options and the latest trained model. | `nirs4all.session` | `nirs4all_session` | `nirs4all.session` | `session` | — | — |
| Choose the folder for future runs or clear the setting. | `nirs4all.set_active_workspace` | `nirs4all_set_active_workspace` | `nirs4all.set_active_workspace` | `set_active_workspace` | — | — |
| Declare training and validation samples for each fold. | `data.set_folds` | `nirs4all_set_folds` | `nirs4all.set_folds` | `set_folds` | `nirs4all::set_folds` | `nirs4all set_folds` |
| Mark samples by id. | `data.set_tag` | `nirs4all_set_tag` | `nirs4all.set_tag` | `set_tag` | `nirs4all::set_tag` | `nirs4all set_tag` |
| Read or detect the signal type of a source. | `data.signal_type` | `nirs4all_signal_type` | `nirs4all.signal_type` | `signal_type` | `nirs4all::signal_type` | `nirs4all signal_type` |
| Compare a dataset with the training data. The file of a model needs the part identity of contents. | `nirs4all.trained_on` | `nirs4all_trained_on` | `nirs4all.trained_on` | `trained_on` | `nirs4all::trained_on` | `nirs4all trained_on` |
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
| `calibrate` | `model:Model`, `data:Data`, `coverages:Value=0.9`, `unit:Text=null`, `group_by:List=null`, `multi_target_policy:Text="marginal"`, `small_sample_policy:Text="error"`, `training_ids:List=null`, `training_unit_ids:List=null`, `selector:Record=null`, `archive:Value=null` | Calibration (`schema`, `options`, `width`, `target_names`, `calibrators`, `sample_ids`, `unit_ids`, `guarantee`, `training_overlap`, `warnings`, `models`, `fingerprint`) | Missing identities, overlapping samples or incompatible prediction shapes. |
| `calibrate_predictions` | `y_true:Targets`, `y_pred:Targets`, `sample_ids:List`, `coverages:Value=0.9`, `multi_target_policy:Text="marginal"`, `small_sample_policy:Text="error"`, `unit:Text=null`, `unit_ids:List=null`, `group_by:List=null`, `groups:List=null`, `classes:List=null`, `origin_ids:List=null`, `augmented:Value=null`, `training_ids:List=null`, `training_unit_ids:List=null`, `row_identity:Record=null`, `model:Model=null`, `archive:Value=null` | Calibration (`schema`, `options`, `width`, `target_names`, `calibrators`, `sample_ids`, `unit_ids`, `guarantee`, `training_overlap`, `warnings`, `models`, `fingerprint`) | Missing identities, overlapping samples or incompatible prediction shapes. |
| `change_spectra` | `datasets:List`, `scenario:Record`, `sources:List=null` | Datasets | Invalid arguments or unavailable host. |
| `chart` | `name:Text`, `explanation:Explanation=null`, `dataset:Data=null`, `results:Results=null`, `file:Path=null`, `pipeline:Recipe=null`, `random_state:Integer=null`, `renderer:Text=null` | Chart | Unknown chart, incompatible data, unsupported format or unavailable renderer. |
| `command` | `name:Text`, `options:Record=null`, `record:Value=null` | Answer | Unknown name or flag, missing option, unreadable input or occupied output. |
| `compare_preprocessings` | `raw:Record`, `preprocessed:Record`, `components:Integer=10`, `neighbors:Integer=10`, `metric:Text="centroid_improvement"` | PreprocessingComparison (`measures`, `distances`, `planes`, `pairs`, `summary`) | Unknown dataset or metric, incompatible shapes or too few samples. |
| `conformal_metrics` | `prediction:Predictions`, `measured:Targets=null` | Metrics | Missing identities, overlapping samples or incompatible prediction shapes. |
| `controller` | `functions:Value` | Controller | Invalid arguments or unavailable host. |
| `create_workspace` | `path:Path`, `name:Text="workspace"` | Workspace (`path`, `workspace_id`, `revision`) | Missing, damaged or occupied workspace path, or unsupported project format. |
| `dataset` | `X:Matrix`, `y:Targets=null`, `sample_ids:List=null`, `metadata:Record=null`, `groups:List=null`, `repetition:Text=null`, `partition:Value=null`, `wavelengths:List=null`, `unit:Text=null`, `task_type:Text=null`, `folds:List=null`, `aggregate:Value=null`, `operands:Record=null`, `target:Text=null`, `name:Text=null`, `independent_unit_ids:Text=null`, `feature_names:List=null`, `target_names:List=null` | Dataset | Unreadable files, duplicate sample names or inconsistent row counts. |
| `dataset_summary` | `data:Data` | Record (`name`, `target_names`, `num_samples`, `partitions`, `copies`, `n_sources`, `num_features`, `sources`, `num_targets`, `task_type`, `task_type_declared`, `num_classes`, `metadata_columns`, `tags`, `folds`, `groups_column`, `independent_unit_ids`, `identity`, `repetition`, `aggregate`, `settings`) | Invalid selector, missing column or incompatible row counts. |
| `declare` | `data:Data`, `settings:Record` | Dataset | Invalid selector, missing column or incompatible row counts. |
| `expand_recipe` | `recipe:Recipe`, `random_state:Integer=null`, `sample:Integer=null`, `start:Integer=0`, `stop:Integer=null`, `changes:Boolean=false` | Record (`profile`, `seed`, `entropy`, `fingerprint`, `total_count`, `variants`, `warnings`) | Invalid generator, constraints or sample size. |
| `explain` | `model:Model`, `data:Data`, `method:Text="auto"`, `n_background:Integer=100`, `background_indices:List=null`, `sample_indices:List=null`, `output:Value=null`, `feature_names:List=null`, `group_width:Integer=null`, `group_ranges:List=null`, `baseline:Text="background"`, `n_permutations:Integer=null`, `n_coalitions:Integer=null`, `lime_kernel_width:Number=null`, `lime_ridge:Number=null`, `random_state:Integer=null`, `engine:Text="n4m"`, `include_rows:Boolean=false`, `sample_ids:List=null`, `visualizations:List=null`, `bin_size:Value=null`, `bin_stride:Value=null`, `bin_aggregation:Value=null`, `max_display:Value=null` | Explanation | Missing fitted state, incompatible data or unsupported recipe. Profiles require one native regression chain with the requested structure. Stacks, means, host models, classifiers and figures that need values per sample are refused. |
| `export` | `model:Model`, `path:Path`, `contents:Value="model"` | Path | Unsupported recipe, missing fitted state or incompatible data. |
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
| `native_json` | `object:Value` | Text | Invalid arguments or unavailable host. |
| `open_results` | `path:Path` | Results | A path without results, or a damaged file. |
| `open_workspace` | `path:Path` | Workspace (`path`, `workspace_id`, `revision`) | Missing, damaged or occupied workspace path, or unsupported project format. |
| `operator` | `name:Text`, `params:Record=null` | Record (`class`, `params`) | Invalid parameters or a step without a name. |
| `pipeline_columns` | `recipe:Recipe`, `data:Data`, `source_id:Text=null` | Record (`schema`, `steps`, `variants`, `refusal`) | Invalid recipe or missing source. |
| `predict` | `model:Model`, `data:Data`, `sample_ids:List=null`, `predictor:Text=null` | Predictions | Unsupported recipe, missing fitted state or incompatible data. |
| `predict_calibrated` | `calibration:Calibration`, `prediction:Predictions` | Predictions | Missing identities, overlapping samples or incompatible prediction shapes. |
| `predictions` | `predicted:Targets`, `sample_ids:List=null`, `measured:Targets=null`, `probabilities:Matrix=null`, `classes:List=null`, `targets:List=null`, `metadata:Record=null`, `name:Text=null` | Predictions | Arrays of different lengths, or classes that the values do not have. |
| `remove_tag` | `data:Data`, `name:Text` | Dataset | Unknown tag. |
| `retrain` | `source:Model`, `data:Data`, `mode:Text="full"`, `new_model:Recipe=null`, `random_state:Integer=null` | Value | Unsupported recipe, missing fitted state or incompatible data. |
| `robustness` | `model:Model`, `data:Data`, `scenarios:List=[]`, `mode:Text="clean_frozen"`, `slice_by:List=null`, `calibration:Calibration=null`, `training:Data=null`, `training_ids:List=null`, `selector:Record=null`, `sources:List=null`, `operands:Record=null`, `random_state:Integer=0` | Report (`schema`, `mode`, `slice_by`, `reference`, `scenarios`) | Missing identities, overlapping samples or incompatible prediction shapes. |
| `robustness_report` | `data:Data`, `reference:Record`, `scenarios:List`, `mode:Text="clean_frozen"`, `selector:Record=null`, `slice_by:List=null`, `calibration:Calibration=null`, `training_ids:List=null` | Report (`schema`, `mode`, `slice_by`, `reference`, `scenarios`) | Missing identities, overlapping samples or incompatible prediction shapes. |
| `robustness_rows` | `report:Report` | Rows | Missing identities, overlapping samples or incompatible prediction shapes. |
| `rows` | `data:Data`, `selector:Record=null`, `include_augmented:Boolean=true` | Record (`position`, `sample`, `partition`, `origin`, `augmentation`) | Invalid selector, missing column or incompatible row counts. |
| `run` | `pipeline:Recipe`, `dataset:Data`, `name:Text=""`, `session:Value=null`, `save_artifacts:Boolean=true`, `workspace_path:Path=null`, `save_charts:Boolean=true`, `random_state:Integer=null`, `refit:Value=recipe`, `selection:Record=null`, `tuning:Record=null`, `n_jobs:Integer=null`, `checkpoint:Path=null`, `results_path:Path=null`, `progress:Function=null`, `source_id:Text=null`, `prediction_names:List=null`, `test_data:Data=null`, `keep_predictions:Text="default"`, `keep_models:Text="refits"` | Results | Unsupported recipe, missing fitted state or incompatible data. |
| `save_workspace_calibrated_result` | `workspace_path:Path`, `calibration:Calibration`, `name:Text=""`, `conformal_id:Text=null`, `metadata:Record=null` | Text | Missing identities, overlapping samples or incompatible prediction shapes. |
| `save_workspace_robustness_report` | `workspace_path:Path`, `report:Report`, `name:Text=""`, `robustness_id:Text=null`, `metadata:Record=null` | Text | Missing, stale or incompatible project, record or destination. |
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

## Objects

The names and the arguments are the same in every language.

### Results

The answer of run, or what a folder, a file or a workspace holds.
predict and the other methods of a Model use the model that best predicts with: when its refit failed, the next refitted model, with a warning.

| Property | Type | What it is |
| --- | --- | --- |
| `models` | Models | All the models, without the base models of a stack. |
| `best` | Model | The model that the run chose. Nothing is computed again. Results that were put together have no choice: take models.top(1). |
| `runs` | Table | One line for each run. |
| `datasets` | Table | One line for each dataset, with its best model. |
| `failures` | Table | What failed, at which stage and why. |
| `searches` | Table | The trials of the searches, with the steps and the operator of each trial when the search changes them. |
| `choices` | Table | What the methods chose inside each fit. |
| `fold_samples` | Table | Which samples each fold learned and predicted. |
| `warnings` | List |  |
| `notices` | List |  |
| `random_state` | Integer | The seed of the run. |
| `transformed` | Record | The rows after the steps of a recipe without a model. Otherwise null. |

| Method | Ordered arguments | Result | What it does |
| --- | --- | --- | --- |
| `join` | `others:List` | Results | One Results from several ones. |
| `add` | `predictions:Predictions`, `name:Text=null`, `partition:Text=null`, `dataset:Text=null`, `scores:Record=null` | Results | A new Results with the predictions of another program beside the run. They are joined by the names of the samples, scored, ranked and drawn as the others. scores gives published scores without predictions. |
| `validate` | `threshold:Number=0.0`, `raise_on_failure:Boolean=false` | Record | Check the predictions. threshold is the share of missing predictions that is accepted. |
| `text` |  | Text | What a person reads first. |
| `save` | `path:Path` | Path | Write the results and the models in a folder, or in one file with the suffix zip. open_results reads both. With the suffix html it is a page to read: the report and its charts. |
| `close` |  | None | Free the memory, or the temporary folder of R and Octave. |
| `predict` | `data:Data`, `sample_ids:List=null`, `predictor:Text=null` | Predictions | Predict new rows. A dataset with measured values gives the scores too. predictor is refit, average, weighted_average or the name of a fold. The last three need keep_models="all" in run. |
| `transform` | `data:Data`, `step:Text=null`, `sample_ids:List=null` | Record | The rows after the fitted steps. |
| `explain` | `data:Data`, `options:Options=null` | Explanation | Explain the predictions. The options are those of the function. |
| `retrain` | `data:Data`, `mode:Text="full"`, `new_model:Recipe=null`, `random_state:Integer=null` | Value | Train again. mode is full, model or transfer, as in the function retrain. A transfer gives a Model, the others Results. |
| `calibrate` | `data:Data`, `options:Options=null` | Calibration | Calibrate the intervals or the class sets. The options are those of the function. |
| `robustness` | `data:Data`, `scenarios:List=[]`, `options:Options=null` | Report | Score the model when its spectra change. The options are those of the function. |
| `export` | `path:Path`, `contents:Value="model"` | Path | Write the .n4a file of the model with its recipe. contents is a preset (model, results, all), a list of parts, or a record of parts with their options. Without it the file holds no data of the laboratory. The part identity, a digest of the whole dataset, is in results and all: trained_on needs it. Some fitted models are made of training rows (kernel PLS, local outlier factor, nearest neighbours): their file holds these rows, and the warnings of the answer name the steps. |
| `export_model` | `path:Path`, `fold:Text=null` | Path | Write the fitted model alone, without the steps before it. The suffix gives the format of its library. fold names the model of one fold, which keep_models="all" keeps. |

### Models

A selection of models. filter, sort, top, get, score_on and average_scans give a new selection and ask nothing. They apply in the order of the calls. The length, the iteration and the index of the language give the models.

| Method | Ordered arguments | Result | What it does |
| --- | --- | --- | --- |
| `filter` | `conditions:Options` | Models | Keep the models whose fields have these values. A condition is a value, a list, a pattern such as SNV*, or limits {min, max}. params, choices and scores take a record by name. |
| `sort` | `by:Text=null`, `descending:Boolean=null` | Models | Order the models by a score. Without by, by the score that chose. |
| `top` | `n:Integer`, `by:Text=null`, `each:List=null` | Models | The n best models, or the n best for each value of the fields each. |
| `get` | `model:Value` | Model | The model with this id or at this place. |
| `score_on` | `unit:Text=null`, `target:Text=null`, `output:Text=null` | Models | Count the scores by scan or by sample, or on one target. |
| `average_scans` | `by:List=null`, `method:Text=null`, `exclude_outliers:Boolean=null`, `outlier_level:Number=null`, `weights:Text=null` | Models | Join the scans of each sample before the scores. by names metadata columns, weights the column that says how much each scan counts. |
| `table` | `columns:List=null`, `offset:Integer=0`, `limit:Integer=null` | Table | One line for each model. columns are facts as name, rank, n_train, parameters as n_components, and scores as cv.rmse or test.r2. ranked_by, rank_score and rank_count are the score that gives the order, its value and the samples that it counts. |
| `predictions` | `partition:List=null`, `predictor:Text=null` | Predictions | The predictions of these models. Without partition, those that chose the model. |
| `sample_errors` | `partition:Text=null` | Table | The errors of the models on each sample. |
| `scores` | `each:List=null` | Table | All the scores. each adds a line for each target, class or fold. |
| `folds` |  | Table | One line for each fold of each model. |
| `compare` | `reference:Text=null`, `score:Text=null`, `test:Text=null`, `adjust:Text=null`, `group:Text=null`, `level:Number=null`, `random_state:Integer=null` | Table | Compare models with a reference on the samples that they share. reference is an id, or all for each pair. group is joined with the groups and the samples that the dataset declares. |
| `summary` | `each:List=null`, `scores:List=null`, `folds:Boolean=false`, `level:Number=null` | Table | Count, mean, deviation, quartiles and limits of the scores for each group of models. n counts the models of a line, and rmse.n the models, or the folds, that have this score. |
| `consensus` | `by:Text=null`, `over:Text=null`, `method:Text=null` | Table | One rank of the recipes over several datasets. |
| `report` | `vocabulary:Text=null` | Table | The usual table of a calibration. vocabulary is nirs or ml. |
| `top_preprocessings` | `n:Integer=null`, `by:Text=null`, `exclude:List=null` | List | The best different chains of preprocessing, as steps for a recipe. |
| `timings` |  | Table | The seconds of each step and fold. |
| `provenance` |  | Table | Where each model comes from, and the versions. |
| `chart` | `name:Text`, `file:Path=null`, `options:Options=null` | Chart | Describe a chart of these models, or write it in file. |
| `save` | `path:Path`, `what:Text="table"`, `caption:Text=null`, `label:Text=null`, `digits:Integer=null`, `options:Options=null` | Path | Write a table: table, report, summary, compare, consensus, scores, folds. The suffix gives the format: csv, parquet, md, tex, html, json. The options are those of the method. |
| `text` |  | Text | What a person reads first. |

### Model

One model. Its properties come with it.
predict, transform, explain, retrain, calibrate, robustness, export and export_model need a refit, or a predictor among the folds for predict. load_model gives a Model from a file: its scores are there when the file holds them.

| Property | Type | What it is |
| --- | --- | --- |
| `id` | Value |  |
| `name` | Value |  |
| `operator` | Value |  |
| `preprocessings` | Value |  |
| `steps` | Value |  |
| `branch` | Value |  |
| `source` | Value |  |
| `group` | Value |  |
| `params` | Value |  |
| `refit_params` | Value |  |
| `choices` | Value |  |
| `dataset` | Value |  |
| `run` | Value |  |
| `recipe_id` | Value |  |
| `task` | Value |  |
| `role` | Value |  |
| `input_of` | Value |  |
| `targets` | Value |  |
| `refitted` | Value |  |
| `chosen` | Value |  |
| `selected_by` | Value |  |
| `metric` | Value | The metric of the selection, as rmse. |
| `state` | Value |  |
| `error` | Value |  |
| `seconds` | Value |  |
| `n_features` | Value |  |
| `n_train` | Value | The samples that the fit of this model read, without the rows that the run took out. |
| `n_excluded` | Value | The training samples that the run took out of this fit. |
| `seed` | Value |  |
| `search` | Value |  |
| `classes` | List | The names of the classes, or null. |
| `inputs` | Models | The base models of a stack. |

| Method | Ordered arguments | Result | What it does |
| --- | --- | --- | --- |
| `score` | `score:Value=null`, `partition:Text=null` | Number | One score, such as test.rmse. Without one, the score that chose the model. score is also a function of measured and predicted values, or an object of yours that computes it. To choose models with it, give run a selection with the metric and its direction, minimize or maximize. |
| `scores` | `each:List=null` | Table | All the scores of the model. With repeated folds, each score is the mean of those of the repetitions. |
| `predictions` | `partition:List=null`, `predictor:Text=null` | Predictions | predictor is refit, average, weighted_average or a fold. |
| `folds` |  | Table | One line for each fold. |
| `timings` |  | Table | The seconds of each step and fold. |
| `report` | `vocabulary:Text=null` | Table | The usual table of a calibration. |
| `score_on` | `unit:Text=null`, `target:Text=null`, `output:Text=null` | Model | As for Models. |
| `average_scans` | `by:List=null`, `method:Text=null`, `exclude_outliers:Boolean=null`, `outlier_level:Number=null`, `weights:Text=null` | Model | As for Models. |
| `chart` | `name:Text`, `file:Path=null`, `options:Options=null` | Chart | A chart of this model. |
| `text` |  | Text | What a person reads first. |
| `predict` | `data:Data`, `sample_ids:List=null`, `predictor:Text=null` | Predictions | Predict new rows. A dataset with measured values gives the scores too. predictor is refit, average, weighted_average or the name of a fold. The last three need keep_models="all" in run. |
| `transform` | `data:Data`, `step:Text=null`, `sample_ids:List=null` | Record | The rows after the fitted steps. |
| `explain` | `data:Data`, `options:Options=null` | Explanation | Explain the predictions. The options are those of the function. |
| `retrain` | `data:Data`, `mode:Text="full"`, `new_model:Recipe=null`, `random_state:Integer=null` | Value | Train again. mode is full, model or transfer, as in the function retrain. A transfer gives a Model, the others Results. |
| `calibrate` | `data:Data`, `options:Options=null` | Calibration | Calibrate the intervals or the class sets. The options are those of the function. |
| `robustness` | `data:Data`, `scenarios:List=[]`, `options:Options=null` | Report | Score the model when its spectra change. The options are those of the function. |
| `export` | `path:Path`, `contents:Value="model"` | Path | Write the .n4a file of the model with its recipe. contents is a preset (model, results, all), a list of parts, or a record of parts with their options. Without it the file holds no data of the laboratory. The part identity, a digest of the whole dataset, is in results and all: trained_on needs it. Some fitted models are made of training rows (kernel PLS, local outlier factor, nearest neighbours): their file holds these rows, and the warnings of the answer name the steps. |
| `export_model` | `path:Path`, `fold:Text=null` | Path | Write the fitted model alone, without the steps before it. The suffix gives the format of its library. fold names the model of one fold, which keep_models="all" keeps. |
| `fitted_step` | `step:Text` | Value | The fitted object of a step, for an operator of this language. Only in Python. |

### Predictions

Predicted and measured values of samples: from a run, from predict, or from another program.

| Property | Type | What it is |
| --- | --- | --- |
| `sample_ids` | List |  |
| `scan_ids` | List | The names of the scans, when a sample has several. |
| `measured` | List | Missing for a row without a target. |
| `predicted` | List | One column for each target. |
| `residuals` | List | Predicted minus measured. |
| `probabilities` | List | One column for each class. |
| `classes` | List |  |
| `targets` | List |  |
| `model` | List |  |
| `partition` | List |  |
| `fold` | List |  |
| `group` | List |  |
| `repetition` | List |  |
| `positions` | List |  |
| `n_scans` | List |  |
| `n_excluded` | List |  |
| `metadata` | List | The columns of the samples. |
| `intervals` | List | A table: sample_ids, target, coverage, lower, upper. |
| `class_sets` | List | A table: sample_ids, coverage, class. |
| `unpredicted` | List | The rows without a prediction, with the reason. |
| `warnings` | List |  |

| Method | Ordered arguments | Result | What it does |
| --- | --- | --- | --- |
| `filter` | `conditions:Options` | Predictions | Keep rows: sample_ids, fold, group, metadata. |
| `average_scans` | `by:List=null`, `method:Text=null`, `exclude_outliers:Boolean=null`, `outlier_level:Number=null`, `weights:Text=null` | Predictions | One prediction for each sample. |
| `with_measured` | `values:Targets` | Predictions | Measured values that come after the prediction, in the order of the rows or by the names of samples. |
| `score` | `metric:Value=null` | Number | One score of these rows: rmse, or a metric of yours, a function or an object with its name and its direction. An error that it raises reaches you. |
| `scores` | `each:List=null` | Table | All the scores of these rows. |
| `table` | `layout:Text="long"` | Table | long has a line for each sample and model, wide a column for each model. |
| `chart` | `name:Text`, `file:Path=null`, `options:Options=null` | Chart | A chart of these rows. |
| `save` | `path:Path`, `layout:Text="long"`, `digits:Integer=null` | Path | The suffix gives the format: csv, parquet, md, tex, html, json. |
| `text` |  | Text | What a person reads first. |

### Workspace

A folder that keeps runs, recipes, records and predictions. open_workspace and create_workspace give it.

| Property | Type | What it is |
| --- | --- | --- |
| `path` | Path |  |
| `workspace_id` | Text |  |
| `revision` | Integer |  |

| Method | Ordered arguments | Result | What it does |
| --- | --- | --- | --- |
| `results` | `run:List=null`, `dataset:List=null`, `status:List=null`, `project:List=null`, `started:Record=null` | Results | The runs with these values. status is finished or failed. started takes limits {min, max}. |
| `add` | `results:Value`, `project:Text=null` | List | Keep results, or the folder of Results.save. The answer gives the ids of the runs. |
| `remove_run` | `run:List` | None | Remove runs, finished or failed. |
| `remove_predictions` | `run:Text`, `models:List`, `dry_run:Boolean=false` | Record | Remove the predictions and the files of models. Their scores stay. The answer counts the bytes. |
| `set_project` | `run:List`, `project:Text` | None | Put runs in a project. |
| `projects` |  | Table | The projects with their number of runs. |
| `rename_project` | `project:Text`, `name:Text` | None |  |
| `save_predictions` | `predictions:Predictions`, `name:Text`, `metadata:Record=null` | None | Keep the predictions of new samples. |
| `load_predictions` | `name:Text` | Predictions |  |
| `saved_predictions` |  | Table | The names of the predictions that the workspace keeps. |
| `save_recipe` | `name:Text`, `recipe:Recipe`, `options:Options=null` | Text | Keep a recipe. The answer is its id. |
| `recipe` | `recipe_id:Text` | Record |  |
| `find_recipes` | `category:Text=null`, `tags:List=null`, `text:Text=null` | Table |  |
| `remove_recipe` | `recipe_id:Text` | None |  |
| `record` | `profile:Text`, `record_id:Text` | Record |  |
| `records` | `profile:Text`, `offset:Integer=0`, `limit:Integer=null` | List |  |
| `merge` | `source:Value`, `dataset:Text=null` | Record | Copy what another workspace has and this one does not. |
| `backup` | `path:Path` | Path | Copy the workspace to a new folder, without the files that nothing uses. |
| `export` | `path:Path` | Path | Write the workspace in one file that import_workspace reads. |
| `index` |  | Record | All the entries of the workspace. |
| `close` |  | None |  |

## Choices shared by the hosts

- Use pipeline, dataset for run to match Python, R and Octave. Use recipe, data for pipeline_columns because it describes a recipe before fitting. The former Core Python helper took the data first.
- On a page, dataset takes a File or { name, bytes } with a Uint8Array, or a list of them. Use dataset({ train_x: 'Xcal.csv', train_y: 'Ycal.csv' }, null, { files }) for a configuration.
- Use selector before method or count for every row query. A selector is one record, so a metadata column can have the same name as an option. Use sample_ids for a list of ids. The rows table keeps sample because it names the id of one row.
- Use indexes.partition and indexes.sample for add_samples, the row declaration that IO already accepts from Python. A copy needs an augmentation name. Python can also check a processing label.
- For compare_preprocessings, raw maps dataset names to matrices. Preprocessed matrices are grouped first by preprocessing, then by dataset. The command takes ordered name and value pairs at both levels. The summary ranks mean centroid_improvement or spread_improvement, largest first, omitting ratios with a zero raw distance.
- Use generate for lists of choices and generate_variants for recipe generators. The former gives plans with seeds and the latter returns expanded values.
- Use the names of groups for group_by when no columns are specified in calibrate_predictions. For class probabilities, supply one observed class per row.
- Use prediction for predict_calibrated because it accepts a complete prediction. Use y_pred for a matrix passed to apply_calibration.
- Use conformal_id and robustness_id for saved records so that saving and reading take the same key.
- An omitted refit uses the recipe, then true. Explicit null disables refitting. R checks missing(refit) and Octave uses a sentinel. Browser runs default save_artifacts to false because they have no local workspace. R saves only in a named folder.
- Use the first source by default, numbered 0 in Python and JavaScript and 1 in R and Octave. This preserves existing selection and native array indexing.
- An omitted coverage is one level of 0.9. Python uses a tuple, R, Octave and JavaScript accept a scalar. Omitted scenarios are empty. The default retraining mode is full.
- Use selector as in rows for calibration and robustness. Predict calibration rows before evaluation rows and keep the requested row order. Repeat the calibration call only for matched recalibration or a refit. Each scenario inherits random_state unless it sets its own. Recipe and operator seeds keep their names.
- The table gives the common arguments in call order. Each host signature shows which trailing options it groups. Python passes those options as keywords. JavaScript uses an object. Octave uses name and value pairs, and R accepts named arguments.
- A calibration holds its radii, identities and guarantees. apply_calibration returns results containing cells or sets. predict_calibrated attaches intervals to a prediction. These are separate results because a class set has no lower or upper limit.
- One partition name applies to every row. Explicit feature_names and target_names replace matrix column names. A table or named columns supply metadata.
- Explanation indices and half-open group ranges start at zero. Python adds SHAP and LIME callbacks, figure settings, file output and display options.
- Python accepts headers and processing names for arrays, layout and concat_source for NumPy spectra and columns for a pandas table.
- Python can select the local CLI, Methods library and run identifier, open a snapshot and supply serializer identity fields. Its prediction object carries cut points and calibration columns.
- Python run accepts verbosity and Matplotlib display settings. JavaScript sessions also support run as a method. R and Octave use one-based source and row positions.

## Host facilities

- The framework decorator, is_gpu_available and is_tensorflow_available inspect Python frameworks. export_onnx_linear reads a fitted scikit-learn estimator. export_onnx_neural accepts a trained PyTorch pipeline or an ONNX graph. trained keeps a fitted Python object as it is in a recipe. Python also converts arrays and data frames, displays SHAP values and draws charts.
- nirs4all_host serves R callbacks. nirs4all_torch and nirs4all_recipes construct steps for those libraries.
- serve_host runs the MATLAB or Octave callbacks.
- use_wasm and the module loaders handle WebAssembly. Native archive, ONNX and product readers work with JavaScript promises, streams and byte arrays. Estimator controller factories adapt JavaScript models. The classic-ml and methods modules construct estimators, supply host rows and refit stacks with JavaScript callbacks. Methods recipe steps and native estimators keep the library’s methodId.

## Internal commands

`dataset-normalize`, `dataset-content`, `dataset-compatible-schemas`, `dataset-signal`, `prediction-names`, `explanation-summary`, `model-file`, `recipe-read`, `publish-directory`, `transfer-choice`, `dataset_places`, `dataset_declared`, `dataset_signal_info`
