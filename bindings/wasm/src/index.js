// nirs4all for JavaScript: the functions of every language, which ask Core. On a page, Core is compiled to
// WebAssembly; in Node.js, it is the program of Core.
import { executionProfilesData } from './capability-profiles.js';

export { use_wasm } from './core.js';
export {
  dataset, rows, dataset_summary, signal_type, bands, x, x_rows, y, metadata, metadata_numeric, get_tag, set_tag, set_folds,
  declare, add_metadata, add_metadata_column, update_metadata, add_targets, add_samples, augment_samples,
} from './dataset.js';
export { generate, operator, expand_recipe, generate_variants, get_keyword_registry, pipeline_columns } from './recipe.js';
export {
  session, diagnostics, run, run_multimodal, predict, transform, retrain, results, model, explain, export_model as export, load_model, load_session,
  inspect_n4a, trained_on, training_columns, scoring_targets, native_json, get_active_workspace, set_active_workspace,
} from './model.js';
export {
  calibrate, calibrate_predictions, apply_calibration, predict_calibrated, conformal_metrics, robustness, robustness_report, robustness_rows, change_spectra,
  save_workspace_calibrated_result, load_workspace_calibrated_result, save_workspace_robustness_report, load_workspace_robustness_report,
} from './audit.js';
export { workspace, create_workspace, open_workspace, import_workspace, save_experiment, open_experiment } from './workspace.js';
export {
  command, chart, resolve_python_runtime, resolve_r_runtime, prepare_python_runtime, prepare_r_runtime, bind_training_runtimes, restore_runtimes,
} from './commands.js';
export { controller } from './host.js';

// The parts that the products read, until each one asks Core by the functions above.
export { upstreams, load_methods_wasm, methods_wasm, load_dag_ml_wasm, load_dag_ml_data_wasm, load_datasets_wasm, load_data_io_wasm } from './upstreams.js';
export { load_pipeline_definition, portable_class_names } from './definitions.js';
export { load_archive_v2_native, read_portable_archive_v2, inspect_methods_archive_v2_predictors, replay_methods_archive_v2 } from './archive-v2.js';
export { create_dag_ml_model_manifest, create_dag_ml_node_result, create_js_estimator_controller, create_async_js_estimator_controller } from './js-estimator-controller.js';
export { N4aContainer, open_n4a_container, write_n4a_container, write_n4a_stream, inspect_n4a_bytes, produce_n4a_native, predict_n4a_native, retrain_n4a_native } from './n4a.js';
export { inspect_n4a_container, N4aInspectionSession } from './n4a-inspection.js';
export { write_onnx_linear, inspect_onnx_linear, predict_onnx_linear } from './onnx-linear.js';

/** What each language can do, for a product that shows it. */
export const capability_manifest = () => structuredClone({
  schema: 'nirs4all-core.capabilities.v1', aggregate: 'nirs4all-core',
  runtime_surfaces: executionProfilesData.runtime_surfaces, execution_profiles: executionProfilesData,
});
