// The functions of every language, then the parts that the products read.
import type { Controller, ControllerFunctions } from './host.js';
import type { OnnxNeuralInput, OnnxNeuralOrt, OnnxNeuralPrediction } from './onnx-neural.js';

export type Numbers = readonly number[] | Float32Array | Float64Array;
/** The rows of a matrix. `NaN` and `null` are missing values. */
export type Matrix = readonly (Numbers | readonly (number | null | bigint)[])[] | { data: Numbers; rows: number; cols: number; columns?: Names };
type TargetColumn = Numbers | readonly (string | boolean | number | null)[];
export type Targets = TargetColumn | readonly TargetColumn[] | Matrix | Record<string, TargetColumn>;
export type Names = readonly (string | number | bigint)[];
export type Metadata = Record<string, readonly (string | number | boolean | null | undefined)[]>;
/** An answer of Core, with the names of docs/. `native_json` gives its exact text. */
export type Answer = Record<string, any>;

export interface Fold { fold_id: string; train_sample_ids: readonly string[]; validation_sample_ids: readonly string[] }
export interface DatasetOptions {
  sample_ids?: Names | BigInt64Array | BigUint64Array; metadata?: Metadata; groups?: string | readonly (string | number | null)[]; repetition?: string;
  /** The metadata column of a unit larger than the sample: its rows count once in the scores. */
  independent_unit_ids?: string;
  /** One name for all rows, one for each, or the numbers of the rows of each partition, from 0. */
  partition?: string | readonly string[] | Record<string, Numbers>;
  /** The column of the target when `X` is one table. */
  target?: string; wavelengths?: Numbers | readonly Numbers[]; unit?: string | readonly (string | null)[]; feature_names?: Names | readonly Names[]; target_names?: readonly string[];
  task_type?: 'regression' | 'classification'; folds?: readonly Fold[]; aggregate?: unknown; operands?: unknown; name?: string;
  /** On a page, the files named in a dataset configuration. */
  files?: readonly DatasetFile[];
}
export interface Dataset {
  readonly record: string;
  /** What IO said about the last reading or edit. The console shows it too. */
  readonly warnings: readonly string[];
  toJSON(): Answer;
}
/** A file selected on a page or the same bytes with their file name. */
export type DatasetFile = File | { name: string; bytes: Uint8Array };
/** A file or list of files on a page, paths on Node.js, or a configuration on either. */
export type Files = string | readonly string[] | DatasetFile | readonly DatasetFile[] | Record<string, unknown>;
/** A dataset, its record, its files, a matrix, or the arguments of `dataset` in one object. */
export type Data = Dataset | string | Matrix | { X: Matrix | Record<string, Matrix> | Files; y?: Targets } & DatasetOptions | Answer;
/** On a page use dataset(file), dataset(files) or dataset({ train_x: 'Xcal.csv', train_y: 'Ycal.csv' }, null, { files }). */
export function dataset(X: Data | Record<string, Matrix> | Files, y?: Targets | null, options?: DatasetOptions): Promise<Dataset>;

/** A recipe: its steps, an object that holds them, JSON text, or the path of a JSON or YAML file. */
export type Recipe = string | readonly unknown[] | Record<string, unknown>;
export interface Step { class: string; params: Record<string, unknown> }
export function operator(name: string, params?: Record<string, unknown>): Step;
export function controller(functions: ControllerFunctions): Controller;
export interface ExpandOptions { random_state?: number; sample?: number; start?: number; stop?: number; changes?: boolean }
export function expand_recipe(recipe: Recipe, options?: ExpandOptions): Promise<Answer>;
export function generate_variants(recipe: unknown, options?: Omit<ExpandOptions, 'changes'>): Promise<unknown[]>;
export function get_keyword_registry(): Promise<Answer[]>;
/** `unknown` has no number. */
export interface StepColumns { form: 'exact' | 'at_most' | 'unknown'; columns?: number }
export interface PipelineColumns extends Answer {
  steps: { step: number; kind: string; operators: string[]; reads: StepColumns; gives: StepColumns; branch?: string;
    sources?: string[]; variants?: number[]; refusal?: string }[];
  variants: Answer[][] | null; refusal: string | null;
}
export function pipeline_columns(recipe: Recipe, data: Data | number | Record<string, number>, options?: { source_id?: string }): Promise<PipelineColumns>;

export interface Tuning {
  /** Receives the finished trials after each new one. `false` stops the search. */
  progress_callback?: (found: { checkpoint: Answer }) => boolean | void;
  [option: string]: unknown;
}
export interface RunOptions {
  name?: string; session?: Session; random_state?: number | bigint; refit?: unknown; selection?: unknown; tuning?: Tuning; n_jobs?: number;
  checkpoint?: string; save_artifacts?: boolean; workspace_path?: string; save_charts?: boolean; results_path?: string; test_data?: Data;
  source_id?: string; prediction_names?: readonly string[];
  /** Receives each finished task. An error that it throws stops the run. */
  progress?: (task: Answer) => void;
}
export interface Model {
  readonly kind: 'run' | 'runs' | 'fit' | 'multimodal'; readonly run_id: string | string[] | undefined; readonly charts: string[];
  readonly config: Answer | undefined; readonly outcome: Answer; readonly run: Answer | undefined; readonly blocks: Answer[] | Answer[][] | undefined;
  readonly failed: Answer[] | undefined; toJSON(): Answer;
}
export interface Session {
  model: Model | undefined; readonly pipeline: Recipe | undefined; readonly options: RunOptions | undefined;
  run(dataset: Data | readonly Data[], options?: RunOptions): Promise<Model>;
}
/** A result, a session, or the path or the bytes of a `.n4a` file. */
export type ModelSource = Model | Session | string | Uint8Array;
export function run(pipeline: Recipe | readonly Recipe[], dataset: Data | readonly Data[], options?: RunOptions): Promise<Model>;
export function run_multimodal(data: Data, pipeline: Recipe, source_policies: unknown): Promise<Model>;
export function session(pipeline?: Recipe, options?: RunOptions): Session;
/** Which rows were predicted, when their names alone do not say it. Give it back as it is. */
export interface RowIdentity { dataset: unknown; numbered_rows: string[] }
export interface Prediction extends Answer {
  y_pred: any[]; raw_values: number[] | number[][]; sample_ids: string[]; target_names: string[]; unnamed_targets?: boolean; y_proba?: number[][] | number[][][]; class_names?: (string | number)[] | (string | number)[][]; cut_points?: number[][]; cut_targets?: string[];
  row_identity?: RowIdentity; unnamed_matrix?: boolean;
}
export interface OnnxNeuralRows extends Omit<OnnxNeuralInput, 'values' | 'shape'> {
  profile: 'onnx-neural-regression@1';
  X: readonly (readonly number[])[];
}
export interface OnnxNeuralRowPrediction extends OnnxNeuralPrediction {
  profile: 'onnx-neural-regression@1';
  y_pred: number[][];
  raw_values: number[][];
}
export function predict(model: Uint8Array, data: OnnxNeuralRows, options: { ort: OnnxNeuralOrt }): Promise<OnnxNeuralRowPrediction>;
export function predict<D extends Data>(model: ModelSource, data: D extends { profile: 'onnx-neural-regression@1' } ? never : D,
  options?: { sample_ids?: Names }): Promise<Prediction>;
export interface RowTable extends Answer { sample_ids: string[]; values: number[][] }
export function transform(model: ModelSource, data: Data, step?: string, options?: { sample_ids?: Names }): Promise<RowTable[]>;
export function retrain(source: ModelSource, data: Data, options?: { mode?: 'full' | 'transfer'; new_model?: Recipe; random_state?: number | bigint }): Promise<Model>;
export type ResultKind = 'top' | 'best' | 'query' | 'report' | 'models' | 'choices' | 'classes' | 'notes' | 'validate' | 'compare' | 'summary' | 'steps';
/** Join scans for top, best, query, compare and charts. True uses the declared repetitions. */
export interface RepetitionOptions {
  by_repetition?: boolean | string; repetition_method?: 'mean' | 'median' | 'vote'; repetition_exclude_outliers?: boolean;
}
export function results(object: Model | Session | Workspace | Experiment, what?: ResultKind, options?: RepetitionOptions & { aggregated?: boolean; [option: string]: unknown }): Promise<any>;
export function model(object: ModelSource | Workspace | Experiment, row?: string | Answer): Promise<Model>;
type ExplanationChart = 'spectral' | 'waterfall' | 'beeswarm';
type Layout<T> = T | Partial<Record<ExplanationChart, T>>;
export interface ExplainOptions {
  method?: 'auto' | 'linear' | 'permutation' | 'kernel' | 'exact' | 'lime' | 'occlusion' | 'vip' | 'selectivity_ratio' | 'coefficients';
  n_background?: number; background_indices?: Numbers; sample_indices?: Numbers; output?: number | string;
  feature_names?: readonly string[]; group_width?: number; group_ranges?: readonly (readonly [number, number])[];
  baseline?: string; n_permutations?: number; n_coalitions?: number; lime_kernel_width?: number; lime_ridge?: number;
  random_state?: number; engine?: string; include_rows?: boolean; sample_ids?: Names;
  /** Return descriptions in visualizations. A waterfall ignores shared stride and aggregation settings. */
  visualizations?: readonly ExplanationChart[];
  bin_size?: Layout<number>; bin_stride?: Layout<number>;
  bin_aggregation?: Layout<'sum' | 'mean' | 'sum_abs' | 'mean_abs'>; max_display?: Layout<number>;
}
export interface Explanation extends Answer {
  kind: string; model_name: string; feature_names: string[];
  axis: { values: number[]; unit: string | null; kind: 'wavelength' | 'wavenumber' | 'feature_index' | 'model_feature' };
  attribution_space: 'raw_input' | 'model_input';
  /** Fitted profiles have one value per group. See settings.non_finite_meaning for infinite ratios. */
  values?: (number | 'Infinity')[];
  attributions?: number[][][];
}
export function explain(model: ModelSource, data: Data, options?: ExplainOptions): Promise<Explanation>;
declare function export_model(object: ModelSource): Promise<Uint8Array>;
declare function export_model(object: ModelSource, path: string): Promise<string>;
export { export_model as export };
export function load_model(path: string | Uint8Array): Promise<Model>;
export function load_session(path: string | Uint8Array): Promise<Session>;
export function inspect_n4a(path: string | Uint8Array): Promise<Answer>;
export function trained_on(object: ModelSource, data: Data): Promise<boolean>;
export function training_columns(object: ModelSource | Data, data: Data): Promise<number[][]>;
export interface ScoringTargets { values: any[]; validity_mask: any[]; task_type: 'binary_classification' | 'multiclass_classification' }
export function scoring_targets(prediction: Prediction, values: ArrayLike<any> | Record<string, ArrayLike<number>>, validity_mask?: ArrayLike<any> | Record<string, ArrayLike<boolean>>): Promise<ScoringTargets | null>;
export function native_json(object: Model | Answer): string;

export interface CalibrationOptions {
  coverages?: number | readonly number[]; unit?: string; group_by?: string | readonly string[]; multi_target_policy?: string; small_sample_policy?: string;
  training_unit_ids?: Names; training_ids?: Names;
}
export interface PredictionRows { sample_ids: string[]; numbered_rows: boolean; metadata: Metadata; groups: (number | string | null)[] | null }
type Predictions = Numbers | Matrix | Record<string, Numbers>;
type ModelOutput = Predictions | (Omit<Points, 'sample_ids'> & { sample_ids?: Names });
type Predictor = (x: number[][], rows: PredictionRows) => ModelOutput | Promise<ModelOutput>;
type AuditModel = ModelSource | Predictor | { predict: Predictor };
export interface RowNames { unit_ids?: Names; groups?: Metadata; origin_ids?: Names }
export function calibrate(model: AuditModel, data: Data, options?: CalibrationOptions & { selector?: Selector; archive?: string }): Promise<Answer>;
/** With `archive: true`, the bytes of a copy of the `.n4a` file of the model with its calibration. */
export function calibrate(model: string | Uint8Array, data: Data, options: CalibrationOptions & { selector?: Selector; archive: true }): Promise<Uint8Array>;
export function calibrate_predictions(y_true: Targets, y_pred: Predictions, sample_ids: Names, options?: CalibrationOptions & RowNames & {
  classes?: readonly (string | number)[]; augmented?: readonly boolean[]; row_identity?: RowIdentity; model?: string | Uint8Array; archive?: string }): Promise<Answer>;
export function calibrate_predictions(y_true: Targets, y_pred: Predictions, sample_ids: Names, options: CalibrationOptions & RowNames & {
  classes?: readonly (string | number)[]; augmented?: readonly boolean[]; row_identity?: RowIdentity; model: string | Uint8Array; archive: true }): Promise<Uint8Array>;
export function apply_calibration(calibration: Answer | string, y_pred: Predictions, sample_ids: Names, options?: RowNames & { y_true?: Targets; row_identity?: RowIdentity; given_ids?: Names }): Promise<Answer>;
export interface Interval { coverage: number; target: number; lower: number[]; upper: number[] }
export interface CalibratedPrediction extends Prediction { intervals: Interval[]; calibration: Answer | string }
export function predict_calibrated(calibration: Answer | string, prediction: Prediction | Predictions,
  options?: { sample_ids?: Names; unit_ids?: Names; groups?: Metadata }): Promise<CalibratedPrediction>;
export function conformal_metrics(prediction: CalibratedPrediction, y_true: Targets, options?: { sample_ids?: Names; unit_ids?: Names; groups?: Metadata }): Promise<Answer[]>;
export interface AuditOptions {
  mode?: string; selector?: Selector; slice_by?: string | readonly string[]; training_ids?: Names; calibration?: Answer | { data: Data; selector?: Selector } & CalibrationOptions;
}
export function robustness(model: AuditModel, data: Data, scenarios?: string | Answer | readonly Answer[],
  options?: AuditOptions & { random_state?: number; training?: Data; sources?: string | readonly string[]; operands?: unknown }): Promise<Answer>;
export interface Points { sample_ids: Names; values: Predictions; classes?: readonly (string | number | boolean)[]; labels?: readonly (string | number | boolean)[] }
export interface Case { points: Points; calibration?: Points; scenario?: Answer }
export function robustness_report(data: Data, reference: Case, scenarios: readonly Case[], options?: AuditOptions): Promise<Answer>;
export function robustness_rows(report: Answer): Promise<Answer[]>;
export function change_spectra(datasets: Data | readonly Data[], scenario: Answer, options?: { sources?: string | readonly string[] }): Promise<string[]>;

export interface Workspace { readonly kind: 'workspace'; readonly path: string; readonly workspace_id: string; readonly revision: number }
export interface Experiment extends Answer { readonly kind: 'experiment'; readonly path?: string; readonly model?: string | Uint8Array }
export type WorkspacePlace = Workspace | string;
export function get_active_workspace(): Promise<string>;
export function set_active_workspace(path?: string): Promise<string>;
export function workspace(path: WorkspacePlace, operation: string, fields?: Record<string, unknown>): Promise<any>;
export function create_workspace(path: string, project_id?: string): Promise<Workspace>;
export function open_workspace(path: string): Promise<Workspace>;
export function import_workspace(archive: string, path: string): Promise<Workspace>;
export function save_experiment(object: ModelSource, destination: string, model_archive?: string): Promise<Experiment>;
export function open_experiment(path: string | Record<string, Uint8Array>): Promise<Experiment>;
export interface RecordOptions { name?: string; metadata?: Record<string, unknown> }
export function save_workspace_calibrated_result(workspace_path: WorkspacePlace, calibration: Answer, options?: RecordOptions & { conformal_id?: string }): Promise<string>;
export function load_workspace_calibrated_result(workspace_path: WorkspacePlace, conformal_id: string): Promise<Answer>;
export function save_workspace_robustness_report(workspace_path: WorkspacePlace, report: Answer, options?: RecordOptions & { robustness_id?: string }): Promise<string>;
export function load_workspace_robustness_report(workspace_path: WorkspacePlace, robustness_id: string): Promise<Answer>;

export function command(name: string, options?: Record<string, unknown>, record?: unknown): Promise<any>;
export function compare_preprocessings(raw: Record<string, Matrix>, preprocessed: Record<string, Record<string, Matrix>>,
  options?: { components?: number; neighbors?: number; metric?: 'centroid_improvement' | 'spread_improvement' }
): Promise<{ measures: Answer[]; distances: Answer[]; planes: Answer[]; pairs: Answer[]; summary: Answer[] }>;
export function chart(name: 'folds', options: { dataset: Data; pipeline: Recipe; random_state?: number | bigint; file?: never; format?: never }): Promise<Answer & { folds: Fold[] }>;
export function chart(name: string | Answer, options?: RepetitionOptions & { pipeline?: Recipe; random_state?: number | bigint; aggregate?: 'mean' | 'median' | 'best' | 'worst'; result?: unknown; dataset?: Data; file?: string; renderer?: string | Step; [option: string]: unknown }): Promise<any>;
export function resolve_python_runtime(requirements: unknown, python: string, uv: string, wheelhouse: string): Promise<Answer>;
export function resolve_r_runtime(requirements: unknown, bundle: string): Promise<Answer>;
export function prepare_python_runtime(lock: unknown, destination: string, python: string, uv: string, wheelhouse: string, restore_inventory_sha256?: string): Promise<Answer>;
export function prepare_r_runtime(lock: unknown, destination: string, bundle: string, restore_inventory_sha256?: string): Promise<Answer>;
export function bind_training_runtimes(training_request: string, request: unknown): Promise<Answer>;
export function restore_runtimes(workspace: string, request: unknown, destination: string): Promise<Answer>;
/** Use Core and Methods compiled to WebAssembly also in Node.js, as a page does. */
export function use_wasm(settings?: false | { methods?: unknown; operators?: Record<string, ControllerFunctions | Function>; on_training_augmentation?: (receipt: Answer) => void }): void;

export interface Upstream {
  key: 'dag_ml' | 'dag_ml_data' | 'formats' | 'io' | 'datasets' | 'methods';
  candidates: readonly string[];
  role: string;
}
export interface PipelineDefinition {
  name: string;
  description: string;
  random_state?: number | bigint;
  pipeline: unknown[];
}

export type RuntimeSurface = 'python' | 'javascript_wasm' | 'rust' | 'matlab_octave';

export type ProfileOperation =
  | 'compile' | 'fit' | 'predict' | 'import' | 'export'
  | 'produce' | 'inspect' | 'calibrate' | 'retrain'
  | 'read' | 'write' | 'update';

export interface ProfileEntrypoint {
  symbol: string;
  source: string;
}

export type ProfileOperationEntry =
  | { status: 'supported'; entrypoints: readonly ProfileEntrypoint[] }
  | { status: 'unsupported'; reason: string };

export interface ProfileContentType {
  schema: string;
  owner: string;
  carried_in: string;
}

export interface ProfileContentRoute {
  operation: ProfileOperation;
  surface: RuntimeSurface;
  route: 'public_return' | 'cli_response' | 'archive_transfer';
  entrypoint: string;
  carries: 'host_object' | 'wrapper_json' | 'native_archive_v2';
  /** Present only when the route really emits this schema id. */
  schema?: string;
  fields?: readonly string[];
  cli_command?: string;
  mechanism?: string;
  archive_schema_version?: 2;
  calibration_in_archive?: string;
}

export interface ExecutionProfile {
  id: 'native-workflow' | 'native-conformal' | 'native-methods-package'
    | 'native-n4a-canonical' | 'n4a-container' | 'onnx-linear-regression' | 'onnx-neural-regression';
  version: 1;
  title: string;
  surfaces: readonly RuntimeSurface[];
  dependencies: readonly string[];
  runtime_requirements: Readonly<Record<Exclude<RuntimeSurface, 'matlab_octave'>, readonly string[]>
    & { matlab_octave?: readonly string[] }>;
  content_types: readonly ProfileContentType[];
  content_routes: readonly ProfileContentRoute[];
  operations: Readonly<Record<ProfileOperation, Readonly<Record<RuntimeSurface, ProfileOperationEntry>>>>;
  limits: readonly string[];
}

export interface ExternalFederation {
  surface: string;
  repository: string;
  package: string;
  core_runtime_surface: false;
  status: 'externally-federated';
  profiles: readonly string[];
  contracts: readonly string[];
  evidence: readonly string[];
  entrypoints: readonly { profile: string; operation: ProfileOperation; symbol: string }[];
  note: string;
}

export interface ExecutionProfiles {
  schema: 'nirs4all-core.execution-profiles.v1';
  version: number;
  generated_from: string;
  runtime_surfaces: readonly RuntimeSurface[];
  operations: readonly ProfileOperation[];
  statuses: readonly ('supported' | 'unsupported')[];
  limits: readonly string[];
  profiles: readonly ExecutionProfile[];
  external_federation: readonly ExternalFederation[];
}

export interface CapabilityManifest {
  schema: 'nirs4all-core.capabilities.v1';
  aggregate: 'nirs4all-core';
  runtime_surfaces: readonly RuntimeSurface[];
  execution_profiles: ExecutionProfiles;
}

export interface ArchiveV2ReplayDataset {
  X: Float64Array | readonly number[] | readonly (readonly number[])[];
  rows?: number;
  cols?: number;
  n_samples?: number;
  n_features?: number;
  sample_ids?: readonly string[];
}

export interface JsEstimatorDataset {
  sample_ids: string[];
  X: Float64Array | number[] | number[][];
  y?: Float64Array | number[];
  cols?: number;
  n_features?: number;
}

export interface JsEstimator {
  fit?(X: number[][], y: number[]): unknown;
  train?(X: number[][], y: number[]): unknown;
  predict(X: number[][]): number[] | Float64Array | Promise<number[] | Float64Array>;
  toJSON?(): unknown;
}

export interface DagMlModelControllerModule {
  derive_controller_manifest_json(spec_json: string): string;
  validate_controller_manifest_json(manifest_json: string): void;
}

export interface JsEstimatorControllerOptions {
  dag_ml: DagMlModelControllerModule;
  controller_id: string;
  controller_version?: string;
  create_estimator(context: { params: Record<string, unknown>; seed: number; exact_seed: string | null }): JsEstimator;
  restore_estimator?: (model: unknown) => JsEstimator;
  dataset: JsEstimatorDataset & { y: Float64Array | number[] };
  /** The final model learns the rows that a fold names. A warning counts the other rows. */
  fold_set: {
    sample_ids: string[];
    folds: { fold_id: string; train_sample_ids: string[]; validation_sample_ids: string[] }[];
  };
  target_name?: string;
  operator_selectors?: Record<string, unknown>[];
  params_for_task?: (params: Record<string, unknown>) => Record<string, unknown>;
}

export interface AsyncJsEstimatorControllerOptions extends Omit<JsEstimatorControllerOptions, 'create_estimator' | 'restore_estimator'> {
  create_estimator(context: { params: Record<string, unknown>; seed: number; exact_seed: string | null }): JsEstimator | Promise<JsEstimator>;
  restore_estimator?: (model: unknown) => JsEstimator | Promise<JsEstimator>;
}

export interface AsyncJsEstimatorController {
  manifest: Record<string, unknown>;
  invoke_async(controller_id: string, task_json: string, exact_seed: string | null): Promise<string>;
  set_prediction_dataset(dataset: JsEstimatorDataset): void;
  fit_full(params?: Record<string, unknown>, seed?: string): Promise<JsEstimator>;
  predict(dataset: JsEstimatorDataset): Promise<number[]>;
  export_model(): Promise<unknown>;
  import_model(payload: unknown): Promise<void>;
}

export interface JsEstimatorController {
  manifest: Record<string, unknown>;
  invoke(controller_id: string, task_json: string, exact_seed: string | null): string;
  set_prediction_dataset(dataset: JsEstimatorDataset): void;
  fit_full(params?: Record<string, unknown>, seed?: string): JsEstimator;
  predict(dataset: JsEstimatorDataset): number[];
  export_model(): {
    schema: 'nirs4all.js-estimator-model.v1';
    controller_id: string;
    controller_version: string;
    n_features: number;
    model: unknown;
  };
  export_model_async(): Promise<{
    schema: 'nirs4all.js-estimator-model.v1';
    controller_id: string;
    controller_version: string;
    n_features: number;
    model: unknown;
  }>;
  import_model(payload: unknown): void;
  import_model_async(payload: unknown): Promise<void>;
}

export function create_dag_ml_node_result(
  task: Record<string, unknown>,
  prediction?: { sample_ids: string[]; values: number[][]; target_names: string[] } | null,
): Record<string, unknown>;
export function create_dag_ml_model_manifest(options: {
  dag_ml: DagMlModelControllerModule;
  controller_id: string;
  controller_version?: string;
  operator_selectors?: Record<string, unknown>[];
  priority?: number;
  artifact_policy?: 'host_only' | 'serializable' | 'content_addressed' | 'replay_required';
}): Record<string, unknown>;

export function create_js_estimator_controller(options: JsEstimatorControllerOptions): JsEstimatorController;
/** Host async phase adapter; not accepted by DAG-ML's synchronous WASM callback. */
export function create_async_js_estimator_controller(options: AsyncJsEstimatorControllerOptions): AsyncJsEstimatorController;
export interface NativePredictorDescriptorV1 {
  descriptor_type: 'dagml.native_predictor_descriptor.v1';
  schema_version: 1;
  artifact_sha256: string;
  owner_controller: 'controller:methods.pls' | 'controller:methods.ridge';
  format: 'N4MM';
  /** Format 3 requires an attested writer/runtime ABI of at least 2.20. */
  format_version: 1 | 2 | 3;
  writer_abi: Readonly<{ major: number; minor: number; patch: number }>;
  storage_algorithm: number;
  capabilities: number;
  dimensions: Readonly<{
    training_samples: number;
    n_features: number;
    n_targets: number;
    n_components: number;
  }>;
  pipeline?: Readonly<{
    pipeline_type: 'n4m.snv_savgol_smooth.v1';
    schema_version: 1;
    operator_count: 2;
    raw_n_features: number;
    model_n_features: number;
    fingerprint_algorithm: 'fnv1a64.v1';
    native_fingerprint: string;
    savgol_window: number;
    savgol_poly_degree: number;
  }>;
  descriptor_fingerprint: string;
}

export interface ArchiveV2ReplayResult {
  schema: 'nirs4all.core.archive-v2-replay.v1';
  engine: 'nirs4all-methods-wasm';
  fallback: false;
  archive_id: string;
  archive_sha256: string;
  artifact_id: string;
  binding_id: string;
  node_id: string;
  port_name: string;
  native_predictor_descriptor: NativePredictorDescriptorV1;
  sample_ids: readonly string[];
  target_names: readonly string[];
  data: readonly number[];
  rows: number;
  cols: number;
}

export const upstreams: readonly Upstream[];
export function capability_manifest(): Promise<CapabilityManifest>;
export function load_methods_wasm(): Promise<unknown>;
export function methods_wasm(): unknown;
export function load_dag_ml_wasm(): Promise<unknown>;
export function load_dag_ml_data_wasm(): Promise<unknown>;
export function load_datasets_wasm(): Promise<unknown>;
export function load_data_io_wasm(): Promise<{ formats: unknown; io: unknown }>;

export function load_pipeline_definition(
  source: string | unknown[] | Record<string, unknown>,
  options?: { methods?: unknown },
): Promise<PipelineDefinition>;
/** Class names occurring in the supplied definition, not a supported-operator list. */
export function portable_class_names(definition: PipelineDefinition | unknown[] | Record<string, unknown>): Promise<string[]>;
export function load_archive_v2_native(): Promise<{
  n4m_host_controller_specs_json(manifest: string): string;
  n4m_terminal_procedure_refs_json(manifest: string): string;
  n4m_terminal_procedure_role_refs_json(manifest: string): string;
}>;
/** Host-authorized call options; the optional memory budget is the only bound on a call. */
export interface NativePackageReadOptions {
  entrypoint?: string;
  memory_budget_bytes?: number | bigint;
}
/** Core's native view of the selected Package V2/V3 closure. */
export interface NativePackageView {
  archive_id: string;
  archive_sha256: string;
  schema_version: 1;
  profile: 'native-methods-package';
  package_schema_version: 2 | 3;
  entrypoint: string;
  operation: string;
  root_artifact: string;
  package_member: string;
  receipt: Record<string, unknown>;
  manifest: Record<string, unknown>;
}
/**
 * A native Package V2/V3 container validated by Core. `package` is the exact root
 * package bytes and `members` only the selected verified physical closure;
 * `manifest` is the neutral Core V1 manifest (no physical replay map).
 * `training_outcome` is null for a standalone Package V3.
 */
export interface PortableArchiveV2Payloads {
  archive_id: string;
  archive_sha256: string;
  manifest: Record<string, unknown>;
  members: Readonly<Record<string, Uint8Array>>;
  package: Uint8Array;
  training_outcome: Uint8Array | null;
  view: Readonly<NativePackageView>;
}
export function read_portable_archive_v2(
  archive_bytes: ArrayBuffer | ArrayBufferView,
  options?: NativePackageReadOptions,
): Promise<PortableArchiveV2Payloads>;
/** Calibration by immutable-base carry through Core (`calibrate-external`); never a fresh writer. */
export function inspect_methods_archive_v2_predictors(
  archive_bytes: ArrayBuffer | ArrayBufferView,
  options?: NativePackageReadOptions,
): Promise<readonly NativePredictorDescriptorV1[]>;
export function replay_methods_archive_v2(
  archive_bytes: ArrayBuffer | ArrayBufferView,
  dataset: ArchiveV2ReplayDataset,
  options?: { methods?: unknown } & NativePackageReadOptions,
): Promise<ArchiveV2ReplayResult>;

/** Prefix of the language-neutral n4m role step token `n4m:<catalog method id>`. */
export { N4aContainer, inspect_n4a_bytes, open_n4a_container, predict_n4a_native, produce_n4a_native, retrain_n4a_native, write_n4a_container, write_n4a_stream } from './n4a.js';
export { inspect_n4a_container, N4aInspectionSession } from './n4a-inspection.js';
export { write_onnx_linear, inspect_onnx_linear, predict_onnx_linear } from './onnx-linear.js';
export type { OnnxLinearAxes, OnnxLinearInput, OnnxLinearInspection, OnnxLinearOrt, OnnxLinearPrediction } from './onnx-linear.js';
export { write_onnx_neural, inspect_onnx_neural, predict_onnx_neural } from './onnx-neural.js';
export type { OnnxNeuralAxes, OnnxNeuralInput, OnnxNeuralInspection, OnnxNeuralOrt, OnnxNeuralPrediction } from './onnx-neural.js';
export type { N4aInspectionDocument, N4aInspectionPort, N4aInspectionArtifact, N4aOwnerPreview } from './n4a-inspection.js';
export type { N4aBytes, N4aChunkStream, N4aContainerView, N4aMemberBytes, N4aMemoryOptions, N4aOpenOptions, N4aPrediction, N4aProduction, N4aRuntimeOptions, N4aRandomAccessSource, N4aSink, N4aSource, N4aTrainOptions, N4aView, N4aWriteOptions, N4aWriteReceipt, N4aWriteResult, PredictN4aOptions, ProduceN4aOptions } from './n4a.js';

/** Partition, sample ids, tags and metadata conditions. */
export type Selector = Record<string, unknown>;
export interface DatasetRows {
  position: number[]; sample: Names; partition: string[]; origin: Names; augmentation: (string | null)[];
}
export function rows(data: Dataset, selector?: Selector, include_augmented?: boolean): Promise<DatasetRows>;
export function dataset_summary(data: Dataset): Promise<Answer>;
export function bands(data: Dataset, unit?: 'nm' | 'cm-1', src?: number): Promise<number[]>;
export function x(data: Dataset, selector?: Selector, include_augmented?: boolean): Promise<(number | null)[][]>;
export function x_rows(data: Dataset, sample_ids: Names): Promise<(number | null)[][]>;
export function y(data: Dataset, selector?: Selector, include_augmented?: boolean): Promise<(number | string | null)[][]>;
export function metadata(data: Dataset, selector?: Selector, include_augmented?: boolean): Promise<Metadata>;
export function metadata_numeric(data: Dataset, column: string, selector?: Selector, method?: 'label' | 'onehot', include_augmented?: boolean): Promise<Answer>;
export function get_tag(data: Dataset, name: string, selector?: Selector): Promise<unknown[]>;
export function set_tag(data: Dataset, name: string, sample_ids: Names, values: unknown): Promise<Dataset>;
export function set_folds(data: Dataset, folds: Fold[]): Promise<Dataset>;
export function declare(data: Dataset, settings: Record<string, unknown>): Promise<Dataset>;
export function add_metadata(data: Dataset, metadata: Metadata): Promise<Dataset>;
export function add_metadata_column(data: Dataset, column: string, values: Metadata[string]): Promise<Dataset>;
export function update_metadata(data: Dataset, column: string, values: Metadata[string], selector?: Selector, include_augmented?: boolean): Promise<Dataset>;
export function add_targets(data: Dataset, values: Targets): Promise<Dataset>;
export function add_samples(data: Dataset, X: Matrix | Record<string, Matrix>, indexes?: { partition?: string | readonly string[]; sample?: Names }, bands?: Pick<DatasetOptions, 'wavelengths' | 'unit' | 'feature_names'>): Promise<Dataset>;
export function augment_samples(data: Dataset, X: Matrix | Record<string, Matrix>, augmentation: string, selector?: Selector, count?: number | Numbers): Promise<Dataset>;
export function signal_type(data: Dataset, src?: number, redetect?: boolean): Promise<string>;

/** Descriptive scores for truth and predicted arrays, or pooled and mean scores for folds. */
export function diagnostics(request: {
  task: 'regression' | 'classification' | 'binary_classification' | 'multiclass_classification';
  truth?: Targets; predicted?: Targets; metric?: string; folds?: readonly Answer[];
  prediction_kind?: 'labels' | 'probabilities' | 'binary_scores'; class_labels?: Names;
  multiclass?: boolean; decisions_only?: boolean;
}): Promise<Record<string, number | null>>;

export function generate(choices: Record<string, unknown[]>, options?: {
  strategy?: 'cartesian' | 'random' | 'zip'; constraints?: Answer; count?: number; random_state?: number; max_variants?: number;
}): Promise<Answer[]>;
